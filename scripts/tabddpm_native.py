#!/usr/bin/env python3
"""Run the pinned upstream Cardio-transfer sanity check on development data."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tomli
import tomli_w

from icudiff.generation import amount_grid, preprocess, reduced_training
from icudiff.utils.io import CONFIG_ROOT, load_config, read_yaml, resolve_path, save_config, save_json
from icudiff.utils.logging import git_revision
from icudiff.workflow import Run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=CONFIG_ROOT)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = load_config(args.config_dir, args.overrides)
    native = read_yaml(args.config_dir / "baselines" / "tabddpm_native.yaml")
    run = Run.from_config(cfg, resolve_path(cfg["data"]["paths"]["output"]))
    checkout = resolve_path(cfg["data"]["paths"]["tabddpm"])
    expected = cfg["baselines"]["tabddpm"]["revision"]
    if git_revision(checkout) != expected:
        raise ValueError(f"TabDDPM revision must be {expected}")
    os.umask(0o077)
    root = run.output / "tabddpm_native"
    source, output = root / "inputs", root / "pilot"
    output.mkdir(parents=True, exist_ok=True)
    source.mkdir(exist_ok=True)
    seed, fraction = native["seed"], native["retained_deaths"]
    train = reduced_training(run.input("train"), fraction, run.experiment["split_seed"])
    validation = run.input("validation")
    # Both named native evaluation splits come from MIMIC validation.
    from sklearn.model_selection import train_test_split

    patient_labels = validation.groupby("subject_id")["label"].max()
    a, b = train_test_split(patient_labels.index, test_size=.5, stratify=patient_labels,
                            random_state=run.experiment["split_seed"])
    pre = preprocess(train, run.spec, cfg)
    sizes = {}
    for split, frame in (("train", train), ("val", validation.loc[validation["subject_id"].isin(a)]),
                         ("test", validation.loc[validation["subject_id"].isin(b)])):
        cleaned = pre.clean(frame)
        features = cleaned[list(run.spec.continuous)].fillna(pre.medians)
        categories = cleaned[list(run.spec.binary)]
        if not categories.isin([0, 1]).all().all():
            raise ValueError("Expected strictly binary clinical categories")
        np.save(source / f"X_num_{split}.npy", features.to_numpy(dtype=np.float64), allow_pickle=False)
        np.save(source / f"X_cat_{split}.npy", categories.to_numpy(dtype=int).astype(str), allow_pickle=False)
        np.save(source / f"y_{split}.npy", frame["label"].to_numpy(dtype=np.int64), allow_pickle=False)
        sizes[f"{split}_size"] = len(frame)
    save_json(source / "info.json", {
        "id": "icu-diff-native-development", "task_type": "binclass", "n_classes": 2,
        "n_num_features": len(run.spec.continuous), "n_cat_features": len(run.spec.binary), **sizes,
        "X_num_columns": list(run.spec.continuous), "X_cat_columns": list(run.spec.binary),
        "target": "label", "y_cond": True,
    })
    config = tomli.loads((checkout / native["cardio_config"]).read_text())
    config.update(parent_dir=str(output), real_data_path=str(source), seed=seed,
                  num_numerical_features=len(run.spec.continuous), device=run.device.type)
    config["train"]["main"].update(steps=native["steps"], lr=native["lr"], batch_size=native["batch_size"], seed=seed)
    config["train"]["T"]["seed"] = seed
    config["diffusion_params"]["num_timesteps"] = native["T"]
    n = max(amount_grid(train, run.experiment["augmentation_ratios"]).values())
    config["sample"].update(num_samples=2*(n+native["sample_margin"]), seed=seed,
                            batch_size=native["sample_batch_size"], disbalance="fix")
    config["eval"]["type"].update(eval_model="simple", eval_type="synthetic")
    requested = root / "requested_config.toml"
    requested.write_text(tomli_w.dumps(config))
    save_config(root / "effective_config.yaml", cfg | {"native": native})
    env = os.environ | {"PYTHONPATH": f"{checkout}:{os.environ.get('PYTHONPATH', '')}"}
    subprocess.run([sys.executable, "-u", "scripts/pipeline.py", "--config", str(requested),
                    "--train", "--sample", "--eval"], cwd=checkout, env=env, check=True)
    raw = np.load(output / "X_num_unnorm.npy")
    y = np.load(output / "y_train.npy")
    positive = raw[y == 1]
    save_json(root / "raw_scale.json", {
        "rows_generated": len(raw), "deaths_generated": len(positive),
        "feature_count": positive.shape[1], "fraction_outside": float((abs(positive) > native["raw_normalized_bound"]).mean()),
        "max_absolute_z": float(abs(positive).max()),
    })


if __name__ == "__main__":
    main()
