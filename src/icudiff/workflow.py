"""The five report reproduction stages."""

import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from xgboost import DMatrix

from .data.build_cohort import cohorts
from .data.features import FeatureSpec
from .data.repair import repair_summaries
from .downstream.calibrate import calibrators
from .downstream.xgb_train import classifier, load_model, validation_score
from .eval.fidelity import correlation_difference, tail_profile
from .eval.metrics import mean_precision_recall, reliability, score_probabilities, summarize
from .generation import (amount_grid, cleaned, discrimination, generate, preprocess, record_quality, reduced_training)
from .utils.io import read_yaml, save_config, save_json


@dataclass
class Run:
    config: dict
    output: Path
    spec: FeatureSpec
    device: torch.device
    seed: int | None = None

    @property
    def experiment(self):
        return self.config["experiment"]

    @classmethod
    def from_config(cls, config, output):
        target = config["experiment"]["runtime"]["device"]
        if target == "auto":
            target = "cuda" if torch.cuda.is_available() else "cpu"
        if target == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no GPU is available")
        device = torch.device(target)
        torch.set_num_threads(config["experiment"]["runtime"]["threads"])
        return cls(config, output, FeatureSpec.from_config(config["data"]), device)

    def input(self, name):
        return pd.read_parquet(self.output / "cohorts" / f"{name}.parquet")

    def fit_dir(self, fraction, method, seed):
        return self.output / "fits" / str(fraction) / method / str(seed)

    def matrix(self):
        exp = self.experiment
        methods = list(dict.fromkeys([*exp["methods"], *exp["variants"]]))
        if "icudiff_repair" in methods:
            if "icudiff" not in methods:
                raise ValueError("icudiff_repair requires the original icudiff method")
            methods.remove("icudiff_repair")
            methods.append("icudiff_repair")
        for fraction in exp["retained_deaths"]:
            for method in methods:
                seeds = [exp["classifier_seed"]] if method in ("real_only", "real_weighted") else exp["seeds"]
                for seed in seeds:
                    yield fraction, method, seed


def build(run):
    cohort_folder = run.output / "cohorts"
    cohort_folder.mkdir(exist_ok=True)
    stats = []
    tables = cohorts(run.config["data"], run.spec, run.experiment["split_seed"])
    for name, frame in tables.items():
        frame.to_parquet(cohort_folder / f"{name}.parquet", index=False)
        stats.append(dict(cohort=name, stays=len(frame), patients=frame["subject_id"].nunique(),
                          deaths=int(frame["label"].sum()), mortality_rate=frame["label"].mean()))
    pd.DataFrame(stats).to_csv(run.output / "cohort_summary.csv", index=False)
    logging.info("Built %d cohorts", len(tables))


def fit_generators(run, task=None):
    train, validation = run.input("train"), run.input("validation")
    jobs = [item for item in run.matrix() if item[1] not in ("real_only", "real_weighted", "icudiff_repair")]
    if task is not None:
        fraction, method, seed = task
        item = (int(fraction), method, int(seed))
        if item not in jobs:
            raise ValueError(f"Unknown generator task {item}")
        jobs = [item]
    reduced = {fraction: reduced_training(train, fraction, run.experiment["split_seed"])
               for fraction in {item[0] for item in jobs}}
    for fraction, method, seed in jobs:
        generate(replace(run, seed=seed), reduced[fraction], validation, run.fit_dir(fraction, method, seed), method)


def fit_downstream(run):
    train, val = run.input("train"), run.input("validation")
    exp, spec = run.experiment, run.spec
    all_results = []
    for fraction, method, seed in run.matrix():
        folder = run.fit_dir(fraction, method, seed)
        folder.mkdir(parents=True, exist_ok=True)
        task_config = run.config | {"model": run.config["model"] | exp["variant_definitions"].get(method, {}),
                                    "task_seed": seed, "task_method": method, "task_fraction": fraction}
        save_config(folder / "effective_config.yaml", task_config)
        table = reduced_training(train, fraction, exp["split_seed"])
        pre = preprocess(table, spec, run.config)
        real, validation = cleaned(table, pre), cleaned(val, pre)
        positives = real["label"].eq(1).sum()
        ref = real.loc[real["label"] == 1]
        params = run.config["xgb"].copy()

        def fit(rows):
            return classifier(rows, spec.features, params, exp["runtime"], run.device, exp["classifier_seed"])

        def score(model):
            return validation_score(model, validation, spec.features)

        metadata = dict(method=method, fraction=fraction, seed=seed, n_train=len(real), n_deaths=int(positives))
        if method in ("real_only", "real_weighted"):
            if method == "real_weighted":
                params["scale_pos_weight"] = (len(real) - positives) / positives
            model = fit(real)
            model.save_model(folder / "xgb.ubj")
            result = metadata | dict(eligible=True, chosen=None, validation_auprc=score(model),
                                     scale_pos_weight=params.get("scale_pos_weight", 1))
        else:
            sizes = amount_grid(real, exp["augmentation_ratios"])
            candidates = []
            if method == "icudiff_repair":
                base = run.fit_dir(fraction, "icudiff", seed)
                old = json.loads((base / "selection.json").read_text())
                if old["chosen"]:
                    sample = repair_summaries(pd.read_parquet(base / "selected_synthetic.parquet"), spec)
                    choice = old["chosen"]
                    candidates = [(choice["guidance"], choice["ratio"], sample)]
            else:
                expected = run.config | {"model": task_config["model"], "task_seed": seed}
                if read_yaml(folder / "generator_config.yaml") != expected:
                    raise ValueError(f"Generator settings differ from the current downstream run in {folder}")
                generated = json.loads((folder / "generation.json").read_text())
                for entry in generated["samples"]:
                    samples = pd.read_parquet(folder / entry["file"])
                    candidates.extend((entry["guidance"], ratio, samples.iloc[:size]) for ratio,size in sizes.items())
            best, grid = None, []
            for guidance, ratio, sample in candidates:
                name = f"w{guidance}_rate{int(ratio*100)}"
                gate = record_quality(ref, sample, spec, exp["gate"]["missingness_tolerance"], folder, name)
                row = gate | dict(guidance=guidance, ratio=ratio, synthetic_n=len(sample), validation_auprc=None)
                if method == "tabddpm":
                    per_feature = {}
                    for feature in spec.continuous:
                        values = sample[feature].dropna().to_numpy()
                        low, high = spec.limits[feature.split("_", 1)[0]]
                        per_feature[feature] = float((np.isclose(values, low, rtol=0, atol=1e-5) |
                                                      np.isclose(values, high, rtol=0, atol=1e-5)).mean()) if len(values) else 1.0
                    limit = exp["gate"]["tabddpm_clip_limit"]
                    row["features_below_clip_limit"] = sum(n < limit for n in per_feature.values())
                    row["scale_pass"] = row["features_below_clip_limit"] >= exp["gate"]["tabddpm_min_features"]
                    save_json(folder / f"{name}_boundary_mass.json", per_feature)
                if gate["pass"] or (method == "ctgan" and run.config["baselines"]["ctgan"]["ungated"]):
                    model = fit(pd.concat([real, sample], ignore_index=True))
                    row["validation_auprc"] = score(model)
                    if best is None or row["validation_auprc"] > best["validation_auprc"]:
                        best = dict(row)
                        model.save_model(folder / "xgb.ubj")
                        sample.to_parquet(folder / "selected_synthetic.parquet", index=False)
                        correlation_difference(ref, sample, spec.features).to_csv(folder / "correlation_difference.csv")
                grid.append(row)
            if grid:
                pd.DataFrame(grid).to_csv(folder / "validation_grid.csv", index=False)
            if best and (folder / "two_class_samples.parquet").exists():
                mixed = pd.read_parquet(folder / "two_class_samples.parquet")
                reports = [
                    record_quality(real.loc[real["label"] == label], mixed.loc[mixed["label"] == label],
                                   spec, exp["gate"]["missingness_tolerance"], folder, f"tstr_class_{label}")
                    for label in mixed["label"].unique()
                ]
                if len(reports) == 2 and all(report["pass"] for report in reports):
                    fit(mixed).save_model(folder / "tstr.ubj")
            if best:
                selected = pd.read_parquet(folder / "selected_synthetic.parquet")
                best["c2st_val_deaths"] = discrimination(validation, selected, spec.features, seed,
                                                         exp["runtime"]["threads"], exp["c2st"])
            result = metadata | dict(eligible=best is not None, chosen=best, scale_pos_weight=1)
        save_json(folder / "selection.json", result)
        all_results.append(result | (result["chosen"] or {}))
    pd.DataFrame(all_results).drop(columns="chosen").to_csv(run.output / "quality_and_selections.csv", index=False)


def evaluate(run):
    exp, spec = run.experiment, run.spec
    data = {name: run.input(name) for name in ("train", "validation", "test", "eicu")}
    xcols = list(spec.features)
    evaluation = exp["evaluation"]
    scores, contrasts, pr, calibrated, bins, attribution = [], [], [], [], [], []
    tstr, curve_checks, tails = [], [], []
    for fraction in exp["retained_deaths"]:
        training = reduced_training(data["train"], fraction, exp["split_seed"])
        pre = preprocess(training, spec, run.config)
        val = cleaned(data["validation"], pre)
        val_matrix = DMatrix(val[xcols])
        models, calibrate, states, utility = {}, {}, {}, {}
        for match, method, seed in run.matrix():
            if match != fraction:
                continue
            folder = run.fit_dir(fraction, method, seed)
            info = json.loads((folder / "selection.json").read_text())
            if not info["eligible"]:
                continue
            key = method, seed
            model = load_model(folder / "xgb.ubj", exp["runtime"]["threads"])
            models[key] = model
            states[key] = info
            if (folder / "tstr.ubj").exists():
                utility[key] = load_model(folder / "tstr.ubj", exp["runtime"]["threads"])
            synthetic = folder / "selected_synthetic.parquet"
            if info["chosen"] and synthetic.exists():
                comparison = tail_profile(cleaned(training, pre).query("label == 1"), pd.read_parquet(synthetic),
                                          [field for field in evaluation["fidelity_features"] if field in spec.features])
                tails.extend(dict(row, fraction=fraction, method=method, seed=seed) for row in comparison)
            original_rate = data["train"]["label"].mean()
            fitted_deaths = (info["n_deaths"] + (info["chosen"] or {}).get("synthetic_n", 0)) * info["scale_pos_weight"]
            fitted_rate = fitted_deaths / (info["n_train"] - info["n_deaths"] + fitted_deaths)
            calibrate[key] = calibrators(val["label"], model.predict(val_matrix), original_rate, fitted_rate, evaluation["platt_C"])
        for name in ("test", "eicu"):
            frame = cleaned(data[name], pre)
            labels = frame["label"].to_numpy()
            matrix = DMatrix(frame[xcols])
            predictions = {key: model.predict(matrix).astype(np.float64) for key, model in models.items()}
            if name == "test":
                for (method, seed), model in utility.items():
                    tstr.append(dict(fraction=fraction, method=method, seed=seed,
                                     **score_probabilities(labels, model.predict(matrix), evaluation["reliability_bins"])))
            table, compare = summarize(data[name], predictions, exp)
            for method in table["method"]:
                estimates = [value for (key, _), value in predictions.items() if key == method]
                recall, precision = mean_precision_recall(labels, estimates)
                average = table.loc[table["method"] == method, "auprc"].item()
                area = np.dot(np.diff(recall), precision[:-1])
                curve_checks.append(dict(cohort=name, fraction=fraction, method=method, plot_auprc=area,
                                         table_auprc=average, abs_error=abs(area-average)))
                if not np.isclose(area, average, atol=.005, rtol=0):
                    raise ValueError(f"PR curve does not integrate to AUPRC for {method}")
                pr.append(pd.DataFrame(dict(cohort=name, fraction=fraction, method=method,
                                            recall=recall, precision=precision)))
                eligible = [state for (m, _), state in states.items() if m == method and state["chosen"]]
                table.loc[table["method"] == method, "gate_passes"] = sum(s["chosen"]["pass"] for s in eligible) if eligible else np.nan
                if method == "tabddpm":
                    table.loc[table["method"] == method, "scale_passes"] = sum(s["chosen"]["scale_pass"] for s in eligible)
            for (method, seed), values in predictions.items():
                for calibration, probability in calibrate[method, seed](values).items():
                    info = dict(cohort=name, fraction=fraction, method=method, seed=seed, calibration=calibration)
                    calibrated.append(info | score_probabilities(labels, probability, evaluation["reliability_bins"]))
                    n, predicted, positive = reliability(labels, probability, evaluation["reliability_bins"])
                    bins.extend(info | dict(bin=i, n=int(n[i]), predicted_sum=predicted[i], positive_sum=positive[i])
                                for i in np.flatnonzero(n))
            scores.append(table.assign(cohort=name, fraction=fraction))
            if len(compare):
                contrasts.append(compare.assign(cohort=name, fraction=fraction))
            if fraction == evaluation["shap_fraction"] and evaluation["shap_rows"] > 0:
                from .eval.shap_run import explain

                for method in ("real_only", "icudiff"):
                    subset = [model for (key, _),model in models.items() if key == method]
                    if subset:
                        attribution.append(explain(frame[xcols], subset, run.output / f"shap_{name}_{method}.png",
                                                   exp["split_seed"], evaluation["shap_rows"], name, method))
    other = ("cohort", "fraction", "method")
    calibration_data = pd.DataFrame(calibrated)
    raw = (calibration_data.query("calibration == 'raw'").groupby(list(other), as_index=False)[["auroc","brier","ece"]].mean())
    pd.concat(scores).merge(raw, on=list(other)).to_csv(run.output / "test_metrics.csv", index=False)
    expected = ["method", "comparator", "paired_seeds", "delta", "low", "high", "cohort", "fraction"]
    (pd.concat(contrasts) if contrasts else pd.DataFrame(columns=expected)).to_csv(run.output / "paired_comparisons.csv", index=False)
    pd.concat(pr).to_csv(run.output / "precision_recall.csv", index=False)
    calibration_data.to_csv(run.output / "calibration_metrics.csv", index=False)
    pd.DataFrame(bins).to_csv(run.output / "reliability_bins.csv", index=False)
    pd.DataFrame(curve_checks).to_csv(run.output / "pr_curve_checks.csv", index=False)
    if tstr:
        pd.DataFrame(tstr).to_csv(run.output / "tstr.csv", index=False)
    if tails:
        pd.DataFrame(tails).to_csv(run.output / "synthetic_tail_coverage.csv", index=False)
    if attribution:
        ranking = pd.concat(attribution, ignore_index=True)
        ranking["rank"] = ranking.groupby(["cohort","method"]).cumcount() + 1
        ranking.to_csv(run.output / "shap_ranks.csv", index=False)
        ranked = ranking.pivot(index="feature", columns=["cohort", "method"], values="rank")
        ranked.columns = [f"{site} {model}" for site, model in ranked.columns]
        ranked.loc[sorted(ranking.loc[ranking["rank"] <= 10, "feature"].unique())].to_csv(
            run.output / "shap_top10_rank_comparison.csv"
        )
