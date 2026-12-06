"""Clinical-unit marginal distributions and a real-train-standardized embedding."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ..generation import cleaned, preprocess, reduced_training
from .style import color, label, plt, save


def plot(run, fraction, methods):
    exp = run.experiment
    table = run.input("train")
    train = reduced_training(table, fraction, exp["split_seed"])
    pre = preprocess(train, run.spec, run.config)
    reference = cleaned(train, pre)
    groups = {"real_only": reference.loc[reference["label"] == 1]}
    seeds = {}
    for method in methods:
        if method == "real_only":
            continue
        for seed in exp["seeds"]:
            folder = run.fit_dir(fraction, method, seed)
            path = folder / "selected_synthetic.parquet"
            if path.exists():
                groups[method] = pd.read_parquet(path)
                seeds[method] = seed
                break
    if len(groups) < 2:
        return
    fields = [field for field in exp["evaluation"]["fidelity_features"] if field in run.spec.continuous]
    if not fields:
        return
    fig, axes = plt.subplots(1, len(fields), squeeze=False, figsize=(3.5*len(fields), 3.5), layout="constrained")
    for axis, field in zip(axes[0], fields):
        for method, rows in groups.items():
            sorted_values = np.sort(rows[field].dropna().to_numpy())
            if len(sorted_values):
                axis.step(sorted_values, np.arange(1, len(sorted_values)+1)/len(sorted_values), where="post",
                          color=color(method), label=label(method))
        axis.set_title(field)
    axes[0, -1].legend(fontsize=7)
    save(fig, run.output / "fidelity_marginals.png")

    count = exp["evaluation"]["umap_rows"]
    if count <= 0:
        return
    from umap import UMAP

    features = list(run.spec.features)
    median = reference[features].median()
    scaler = StandardScaler().fit(reference[features].fillna(median))
    blocks = {"real_only": reference, **{m: t for m, t in groups.items() if m != "real_only"}}
    for method, seed in seeds.items():
        mixed = run.fit_dir(fraction, method, seed) / "two_class_samples.parquet"
        if mixed.exists():
            survivors = pd.read_parquet(mixed).query("label == 0")
            blocks[method] = pd.concat([blocks[method], survivors], ignore_index=True)
    parts = [
        rows.sample(n=min(count, len(rows)), random_state=exp["split_seed"]).assign(method=method)
        for method, group in blocks.items() for _, rows in group.groupby("label")
    ]
    sampled = pd.concat(parts, ignore_index=True)
    if len(sampled) < 5:
        return
    embedding = UMAP(n_neighbors=min(20, len(sampled)-1), random_state=exp["split_seed"], n_jobs=1).fit_transform(
        scaler.transform(sampled[features].fillna(median)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True, layout="constrained")
    for outcome, ax in enumerate(axes):
        for method in blocks:
            keep = sampled["method"].eq(method) & sampled["label"].eq(outcome)
            if not keep.any():
                continue
            seed = seeds.get(method)
            descriptor = f"{label(method)} (n={keep.sum()}" + (f", seed={seed})" if seed is not None else ")")
            ax.scatter(*embedding[keep].T, color=color(method), label=descriptor, s=8, alpha=.45)
        ax.set(title=("Discharged alive", "Died")[outcome], xlabel="UMAP 1", ylabel="UMAP 2")
        ax.legend(fontsize=8)
    fig.suptitle(f"{fraction}% retained · clinical units · real-train scaler · UMAP seed {exp['split_seed']}")
    save(fig, run.output / "fidelity_umap.png")
