"""Shared labels and rendering defaults."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

LABELS = {
    "real_only": "Real only", "smotenc": "SMOTENC", "ctgan": "CTGAN (ungated)",
    "tabddpm": "TabDDPM (diagnostic)", "icudiff": "ICU-Diff",
}
COLORS = {"real_only": "#485466", "smotenc": "#0f8877", "ctgan": "#a25421",
          "tabddpm": "#7754ae", "icudiff": "#1769ab"}


def label(method):
    return LABELS.get(method, method)


def color(method):
    return COLORS.get(method, "#6e7681")


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
