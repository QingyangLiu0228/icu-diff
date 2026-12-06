"""Pairwise AUPRC gains across retention levels."""

import numpy as np

from .style import color, plt, save


def plot(table, path, fractions):
    if table.empty:
        return
    data = table.query("comparator == 'real_only'")
    if data.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for index, (name, group) in enumerate(data.groupby("cohort")):
        group = group.set_index("fraction").reindex(fractions)
        x = np.arange(len(fractions)) + (-.065 if index == 0 else .065)
        ax.vlines(x, group["low"], group["high"], color=color("icudiff"))
        ax.plot(x, group["delta"], linestyle="none", marker=("s","o")[index % 2], color=color("icudiff"), label=name)
    ax.axhline(0, color="grey", linewidth=1)
    ax.set(xticks=range(len(fractions)), xticklabels=[f"{n}%" for n in fractions],
           xlabel="Real deaths retained", ylabel="ICU-Diff minus real-only AUPRC")
    ax.legend()
    save(fig, path)
