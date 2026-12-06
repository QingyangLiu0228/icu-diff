"""Reliability panels for the main and supplemental calibration methods."""

from .style import color, label, plt, save


def plot(table, folder, fractions, methods):
    group_columns = ["cohort", "fraction", "method", "calibration", "bin"]
    bins = table.groupby(group_columns, as_index=False)[["n", "predicted_sum", "positive_sum"]].sum()
    for cohort, data in bins.groupby("cohort"):
        for name, calibrations in (("reliability", ("raw", "prior_shift")), ("supplement", ("platt", "isotonic"))):
            fig, axes = plt.subplots(len(fractions), len(methods), squeeze=False, sharex=True, sharey=True,
                                     figsize=(2.8*len(methods), 2.2*len(fractions)), layout="constrained")
            for i, fraction in enumerate(fractions):
                for j, method in enumerate(methods):
                    ax = axes[i, j]
                    ax.plot([0,1], [0,1], color="grey", linestyle=":", lw=1)
                    selected = data.loc[(data["fraction"] == fraction) & (data["method"] == method)]
                    for calibration, style in zip(calibrations, ("-", "--")):
                        rows = selected.loc[selected["calibration"] == calibration].sort_values("bin")
                        ax.plot(rows["predicted_sum"]/rows["n"], rows["positive_sum"]/rows["n"],
                                marker=".", linestyle=style, color=color(method), label=calibration.replace("_"," "))
                    if i == 0:
                        ax.set_title(label(method))
                    if j == 0:
                        ax.set_ylabel(f"{fraction}%\nObserved rate")
                    if i == len(fractions)-1:
                        ax.set_xlabel("Predicted probability")
            axes[0, -1].legend(fontsize=7)
            save(fig, folder / f"{cohort}_{name}.png")
