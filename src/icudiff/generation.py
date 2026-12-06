"""Fit generators and write versioned clinical sample candidates."""

import logging
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .baselines import ctgan_run, smotenc, tabddpm_run
from .data.preprocess import TableTransform
from .data.repair import OrderedTableTransform
from .downstream.xgb_train import classifier, validation_score
from .eval.fidelity import c2st
from .eval.gates import gate, round_trip
from .model.denoiser import NULL_LABEL
from .model.diffusion import make_denoiser, train
from .model.sample import sample
from .model.schedule import Schedule
from .utils.io import read_yaml, resolve_path, save_config, save_json
from .utils.seed import set_seed


def reduced_training(table, fraction, seed):
    if fraction == 100:
        return table.reset_index(drop=True)
    positives = table.loc[table["label"] == 1]
    subset = positives.sample(n=max(2, round(len(positives) * fraction / 100)), random_state=seed)
    return pd.concat([table.loc[table["label"] == 0], subset], ignore_index=True)


def amount_grid(training, ratios):
    positives = int(training["label"].sum())
    negative = len(training) - positives
    return {ratio: count for ratio in ratios
            if (count := int(np.ceil(ratio * negative / (1 - ratio))) - positives) > 0}


def preprocess(train_rows, spec, config, method="icudiff"):
    cls = OrderedTableTransform if method == "icudiff_reparam" else TableTransform
    return cls(train_rows, spec, config["experiment"]["split_seed"], config["data"]["max_quantiles"])


def cleaned(rows, pre):
    return pre.clean(rows).assign(label=rows["label"])


def checkpoint_labels(source, count, seed, conditional):
    if not conditional:
        return np.ones(count, dtype=np.int64)
    pos = min(count - 1, max(1, round(count * source["label"].mean())))
    return np.random.default_rng(seed).permutation(np.r_[np.ones(pos, dtype=int), np.zeros(count-pos, dtype=int)])


def discrimination(real, synthetic, features, seed, threads, config):
    parts = []
    for label in synthetic["label"].unique():
        reference = real.loc[real["label"] == label]
        generated = synthetic.loc[synthetic["label"] == label]
        count = min(len(reference), len(generated))
        if count < 3:
            continue
        parts.append((reference.sample(n=count, random_state=seed), generated.sample(n=count, random_state=seed)))
    return float(c2st(pd.concat([a for a, _ in parts]), pd.concat([b for _, b in parts]),
                      features, seed, threads, config)) if parts else None


def record_quality(real, fake, spec, tolerance, folder, name):
    report, missing, marginals = gate(real, fake, spec, tolerance)
    save_json(folder / f"{name}_gate.json", report)
    missing.to_csv(folder / f"{name}_missing.csv", index=False)
    marginals.to_csv(folder / f"{name}_marginals.csv", index=False)
    return report


def icu_candidates(args, train_rows, val, pre, folder, model_config, count):
    exp, device, seed = args.experiment, args.device, args.seed
    spec = args.spec
    settings = model_config
    conditional = settings["conditional"]
    schedule = Schedule(settings["T"], settings["schedule"], device, settings["schedule_parameters"])
    source = train_rows if conditional else train_rows.loc[train_rows["label"] == 1]
    labels = checkpoint_labels(source, settings["checkpoint_rows"], seed, conditional)
    labels_requested = labels if conditional else np.full_like(labels, NULL_LABEL)
    trials, best = [], None
    model_args = (len(spec.features), len(spec.binary))
    seed_offsets = exp["sampling_seed_offsets"]

    def decode(model, request, sampling_seed, guidance, outcomes):
        values = sample(schedule, model, request, *model_args, sampling_seed, guidance,
                        settings["sample_batch_size"], settings["normalized_clip"])
        return pre.decode(values).assign(label=outcomes)

    def checkpoint(step, weights, history, elapsed):
        nonlocal best
        frame = decode(weights, labels_requested, seed + seed_offsets["checkpoint"], 0, labels)
        reports = []
        for label in np.unique(labels):
            reference = train_rows.loc[train_rows["label"] == label]
            synthetic = frame.loc[frame["label"] == label]
            reports.append(record_quality(reference, synthetic, spec, exp["gate"]["missingness_tolerance"],
                                          folder, f"checkpoint_{step}_{label}"))
        eligible = all(item["pass"] for item in reports)
        c2st = discrimination(val, frame, spec.features, seed, exp["runtime"]["threads"], exp["c2st"])
        tstr = None
        if eligible and conditional:
            model = classifier(frame, spec.features, args.config["xgb"], exp["runtime"], device, exp["classifier_seed"])
            tstr = validation_score(model, val, spec.features)
        trial = dict(step=step, elapsed_s=elapsed, accepted=eligible, tstr_auprc=tstr, c2st=c2st)
        trials.append(trial)
        pd.DataFrame(history).to_csv(folder / "training_loss.csv", index=False)
        pd.DataFrame(trials).to_csv(folder / "checkpoint_metrics.csv", index=False)
        rank = (tstr or 0.0, -abs((c2st if c2st is not None else 1.0) - .5))
        if eligible and (best is None or rank > best):
            best = rank
            torch.save(weights.state_dict(), folder / "ema.pt")
            save_json(folder / "checkpoint_selected.json", trial)
            frame.to_parquet(folder / "two_class_samples.parquet", index=False)

    train(pre.encode(source), source["label"].to_numpy(), schedule=schedule, seed=seed, config=settings,
          on_checkpoint=checkpoint, deterministic=exp["runtime"]["deterministic"])
    if best is None:
        return
    model = make_denoiser(len(spec.features), settings).to(device)
    model.load_state_dict(torch.load(folder / "ema.pt", map_location=device, weights_only=True))
    request = np.full(count, 1 if conditional else NULL_LABEL, dtype=np.int64)
    for guidance in settings["guidance"] if conditional else [0]:
        yield guidance, decode(model, request, seed + seed_offsets["augmentation"], guidance, 1)


def generate(args, train_rows, val, folder, method):
    cfg, exp, spec, seed = args.config, args.experiment, args.spec, args.seed
    path = folder / "generation.json"
    model_config = cfg["model"] | exp["variant_definitions"].get(method, {})
    used = cfg | {"model": model_config, "task_seed": seed}
    if path.exists():
        if read_yaml(folder / "generator_config.yaml") != used:
            raise ValueError(f"Existing generator has different settings in {folder}. Use a new OUT_DIR.")
        return
    folder.mkdir(parents=True, exist_ok=True)
    save_config(folder / "generator_config.yaml", used)
    pre = preprocess(train_rows, spec, cfg, method)
    audit = round_trip(pre, train_rows)
    audit.to_csv(folder / "roundtrip.csv", index=False)
    if not audit["pass"].all():
        raise ValueError("Training data failed preprocessing round trip")
    val = cleaned(val, pre)
    training = cleaned(train_rows, pre)
    count_grid = amount_grid(training, exp["augmentation_ratios"])
    if not count_grid:
        save_json(path, {"method": method, "seed": seed, "samples": [], "elapsed_s": 0.0})
        return
    set_seed(seed, exp["runtime"]["deterministic"])
    count = max(count_grid.values())
    start = perf_counter()
    labels = training["label"].to_numpy()
    if method.startswith("icudiff"):
        candidates = icu_candidates(args, training, val, pre, folder, model_config, count)
    elif method == "smotenc":
        values = smotenc.generate(pre.encode(training), labels, count, seed, len(spec.continuous),
                                  cfg["baselines"][method]["k_neighbors"])
        candidates = [(0, pre.decode(values).assign(label=1))]
    elif method == "ctgan":
        draw = ctgan_run.fit_ctgan(pre.encode(training), labels, spec, seed, cfg["baselines"][method], args.device)
        candidates = [(0, pre.decode(draw(1, count)).assign(label=1))]
    elif method == "tabddpm":
        checkout = resolve_path(cfg["data"]["paths"]["tabddpm"])
        draw = tabddpm_run.clinical_generator(training, pre, cfg["baselines"][method], seed, args.device, checkout)
        candidates = [(0, draw(1, count))]
        real_fraction = training["label"].mean()
        nd = max(1, round(model_config["checkpoint_rows"] * real_fraction))
        na = max(1, model_config["checkpoint_rows"] - nd)
        mixed = pd.concat([draw(0, na), draw(1, nd)], ignore_index=True)
        mixed.to_parquet(folder / "two_class_samples.parquet", index=False)
    else:
        raise ValueError(f"Unknown generator {method}")
    keys = []
    for guidance, rows in candidates:
        filename = f"candidate_{guidance}.parquet"
        rows.to_parquet(folder / filename, index=False)
        keys.append({"guidance": guidance, "file": filename})
    gpu = torch.cuda.get_device_name(args.device) if args.device.type == "cuda" else None
    save_json(path, {"method": method, "seed": seed, "samples": keys,
                     "gpu": gpu, "elapsed_s": perf_counter() - start})
    logging.info("Generated %s at seed %d, %d candidate batches", method, seed, len(keys))
