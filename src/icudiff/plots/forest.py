"""AUPRC with patient-bootstrap intervals."""

from .style import color, label, plt, save


def plot(table, path, fractions, methods):
    sites = list(table["cohort"].unique())
    fig, axes = plt.subplots(len(fractions), len(sites), squeeze=False, figsize=(10, 3 * len(fractions)),
                             sharex=True, layout="constrained")
    for i, fraction in enumerate(fractions):
        for j, site in enumerate(sites):
            ax = axes[i, j]
            group = table.loc[(table["cohort"] == site) & (table["fraction"] == fraction)].set_index("method")
            for index, method in enumerate(methods):
                if method in group.index:
                    point = group.loc[method]
                    ax.hlines(index, point["low"], point["high"], color=color(method))
                    ax.plot(point["auprc"], index, "o", color=color(method),
                            markerfacecolor="white" if method == "ctgan" else color(method))
            ax.set(title=f"{site} · {fraction}% retained", xlabel="AUPRC",
                   yticks=range(len(methods)), yticklabels=[label(m) for m in methods])
            ax.tick_params(axis="x", labelbottom=True)
            ax.invert_yaxis()
    save(fig, path)
