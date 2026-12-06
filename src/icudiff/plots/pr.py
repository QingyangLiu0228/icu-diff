"""Mean precision–recall staircases."""

from .style import color, label, plt, save


def plot(table, folder, fractions, methods):
    for cohort, data in table.groupby("cohort"):
        fig, axes = plt.subplots(1, len(fractions), squeeze=False, figsize=(4 * len(fractions), 3.5),
                                sharey=True, layout="constrained")
        for ax, fraction in zip(axes[0], fractions):
            selected = data.loc[data["fraction"] == fraction]
            for method in methods:
                rows = selected.loc[selected["method"] == method]
                if len(rows):
                    ax.step(rows["recall"], rows["precision"], color=color(method), label=label(method),
                            where="post", linestyle="--" if method == "ctgan" else "-")
            ax.set(title=f"{fraction}% retained", xlabel="Recall", ylim=(0, 1))
        axes[0, 0].set_ylabel("Precision")
        handles = dict((name, handle) for ax in axes[0] for handle,name in zip(*ax.get_legend_handles_labels()))
        axes[0, -1].legend(handles.values(), handles.keys(), fontsize=7)
        save(fig, folder / f"{cohort}_pr.png")
