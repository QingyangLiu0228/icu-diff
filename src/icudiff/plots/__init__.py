"""Render figures from the stage 04 output."""

import json

import pandas as pd

from . import calibration, fidelity, forest, gain, pr
from .style import color, plt, save


def training_plot(run, fractions):
    series, checkpoints = [], []
    for fraction in fractions:
        for seed in run.experiment["seeds"]:
            folder = run.fit_dir(fraction, "icudiff", seed)
            trace = folder / "training_loss.csv"
            if not trace.exists():
                continue
            rows = pd.read_csv(trace).assign(seed=seed, fraction=fraction)
            series.append(rows)
            checkpoint = folder / "checkpoint_selected.json"
            if checkpoint.exists():
                step = json.loads(checkpoint.read_text())["step"]
                checkpoints.append(rows.loc[rows["step"].eq(step)])
    if not series:
        return
    data = pd.concat(series, ignore_index=True)
    marks = pd.concat(checkpoints, ignore_index=True) if checkpoints else data.iloc[:0]
    fig, axes = plt.subplots(1, len(fractions), squeeze=False, figsize=(4*len(fractions),3.8), layout="constrained")
    for ax, fraction in zip(axes[0], fractions):
        group = data.loc[data["fraction"] == fraction].groupby("step")["loss"].agg(["mean","min","max"])
        ax.plot(group.index, group["mean"], color=color("icudiff"), label="Mean")
        ax.fill_between(group.index, group["min"], group["max"], color=color("icudiff"), alpha=.2, label="Seed range")
        selected = marks.loc[marks["fraction"] == fraction]
        ax.scatter(selected["step"], selected["loss"], s=15, marker="D", color="#704c22", label="Selected checkpoints")
        ax.set(title=f"{fraction}% retained", xlabel="Optimizer step", ylabel="Noise MSE")
    axes[0, 0].legend(fontsize=7)
    save(fig, run.output / "training_loss.png")



def report_tables(run, metrics, paired):
    timings = []
    for fraction, method, seed in run.matrix():
        folder = run.fit_dir(fraction, method, seed)
        record = folder / "generation.json"
        trace = folder / "training_loss.csv"
        if not record.exists():
            continue
        values = json.loads(record.read_text())
        row = dict(fraction=fraction, method=method, seed=seed, generator_total_minutes=values["elapsed_s"]/60, gpu=values.get("gpu"))
        if trace.exists():
            cfg = run.config["model"] | run.experiment["variant_definitions"].get(method, {})
            row |= {key: cfg[key] for key in ("T", "steps", "width", "depth", "batch_size", "lr", "dropout",
                                              "ema", "p_uncond", "schedule", "conditional")}
            row["to_final_update_minutes"] = pd.read_csv(trace)["elapsed_s"].iloc[-1] / 60
            checkpoint = folder / "checkpoint_selected.json"
            if checkpoint.exists():
                row["selected_update"] = json.loads(checkpoint.read_text())["step"]
        timings.append(row)
    if timings:
        pd.DataFrame(timings).to_csv(run.output / "generator_training.csv", index=False)
    requested = ["icudiff", "icudiff_t100", "icudiff_linear", "icudiff_unconditional"]
    if not set(run.experiment["variants"]).intersection(requested):
        return
    selections = pd.read_csv(run.output / "quality_and_selections.csv")
    selections = selections.loc[selections["method"].isin(requested)]
    fidelity = selections.groupby(["fraction", "method"], as_index=False).agg(
        gate2_passes=("eligible", "sum"), attempted_seeds=("seed", "size"),
        max_missingness_gap=("max_missingness_error", "mean"), c2st=("c2st_val_deaths", "mean"),
    )
    contrasts = paired.loc[paired["comparator"].isin(requested)].rename(columns={"comparator": "method_under_test"})
    contrasts = contrasts.rename(columns={"low": "old_low", "high": "old_high"})
    contrasts = contrasts.assign(delta=-contrasts["delta"], delta_low=-contrasts["old_high"],
                                  delta_high=-contrasts["old_low"])
    columns = ["fraction", "cohort", "method_under_test", "delta", "delta_low", "delta_high", "paired_seeds"]
    metrics.loc[metrics["method"].isin(requested)].merge(fidelity, on=["fraction","method"], how="left").merge(
        contrasts[columns].rename(columns={"method_under_test": "method"}),
        on=["fraction","cohort","method"], how="left",
    ).to_csv(run.output / "ablation_summary.csv", index=False)

def make_figures(run):
    fractions = run.experiment["retained_deaths"]
    methods = list(dict.fromkeys([*run.experiment["methods"], *run.experiment["variants"]]))
    metric = pd.read_csv(run.output / "test_metrics.csv")
    forest.plot(metric, run.output / "auprc_forest.png", fractions, methods)
    paired = pd.read_csv(run.output / "paired_comparisons.csv")
    gain.plot(paired, run.output / "auprc_gain.png", fractions)
    report_tables(run, metric, paired)
    pr.plot(pd.read_csv(run.output / "precision_recall.csv"), run.output, fractions, methods)
    calibration.plot(pd.read_csv(run.output / "reliability_bins.csv"), run.output, fractions, methods)
    fidelity.plot(run, fractions[0], methods)
    training_plot(run, fractions)
