"""Figures for the notebook, report and slides."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from .paths import FIGURES

NEGATIVE, POSITIVE = "#C2410C", "#0F766E"
MODEL_COLOURS = {"TF-IDF + LR": "#B45309", "TF-IDF + LR, romanised copies": "#E0A458",
                 "Amharic BERT": "#1D4E89", "Amharic BERT, romanised copies": "#7FA6CF"}
GREY = "#9CA3AF"

_fonts = {f.name for f in font_manager.fontManager.ttflist}
_ethiopic = [f for f in ("Kefa III", "Kefa", "Noto Sans Ethiopic", "Nyala") if f in _fonts]
plt.rcParams.update({
    "font.family": ["DejaVu Sans", *_ethiopic], "font.size": 9, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(figure, name: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / f"{name}.png")
    return figure


def label_counts(core):
    """Reviews per sector and label."""
    counts = core.groupby(["sector", "label"]).size().unstack(fill_value=0)
    counts = counts.loc[counts.sum(axis=1).sort_values().index]
    figure, axis = plt.subplots(figsize=(5.2, 2.4))
    axis.barh(counts.index, counts["positive"], color=POSITIVE, label="positive")
    axis.barh(counts.index, counts["negative"], left=counts["positive"], color=NEGATIVE, label="negative")
    for row, (_, item) in enumerate(counts.iterrows()):
        axis.text(item.sum() + 12, row, f"{item['negative'] / item.sum():.0%} negative", va="center", fontsize=8)
    axis.set_xlabel("distinct reviews")
    axis.set_xlim(0, counts.sum(axis=1).max() * 1.22)
    axis.legend(frameon=False, loc="lower right")
    return save(figure, "label_counts")


def grouped_bars(table, low=None, high=None, ylabel="macro-F1", name="bars", size=(5.2, 2.6), baseline=None):
    """One cluster per row of `table`, one bar per column, with optional 95% intervals."""
    figure, axis = plt.subplots(figsize=size)
    width = 0.8 / table.shape[1]
    x = np.arange(len(table))
    for i, column in enumerate(table.columns):
        values = table[column].to_numpy(float)
        place = x + (i - (table.shape[1] - 1) / 2) * width
        errors = None
        if low is not None:
            errors = np.vstack([values - low[column].to_numpy(float), high[column].to_numpy(float) - values])
        axis.bar(place, values, width * 0.92, label=column, color=MODEL_COLOURS.get(column, GREY),
                 yerr=errors, error_kw={"elinewidth": 0.8, "ecolor": "#374151"}, capsize=2)
    if baseline is not None:
        axis.axhline(baseline, color=GREY, lw=0.9, ls="--")
    axis.set_xticks(x, table.index)
    axis.set_ylabel(ylabel)
    axis.set_ylim(0, 1)
    axis.legend(frameon=False, fontsize=7.5, ncols=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    return save(figure, name)


def confusion_pair(matrices: dict[str, np.ndarray]):
    figure, axes = plt.subplots(1, len(matrices), figsize=(2.6 * len(matrices), 2.4))
    for axis, (title, matrix) in zip(np.atleast_1d(axes), matrices.items()):
        share = matrix / matrix.sum(axis=1, keepdims=True)
        axis.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for (i, j), n in np.ndenumerate(matrix):
            axis.text(j, i, f"{n}\n{share[i, j]:.0%}", ha="center", va="center",
                      color="white" if share[i, j] > 0.55 else "black", fontsize=8)
        axis.set_xticks([0, 1], ["negative", "positive"])
        axis.set_yticks([0, 1], ["negative", "positive"], rotation=90, va="center")
        axis.set_xlabel("predicted")
        axis.set_title(title, fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("star label")
    figure.tight_layout()
    return save(figure, "confusion")
