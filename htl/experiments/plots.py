"""Figures (PNG). Sequential blue ramp for magnitudes, fixed categorical order for series."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, GRID, AXIS = "#1f1f1f", "#e7e7e7", "#c2c2c2"


def _style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=TEXT, length=0)


def heatmap(df: pd.DataFrame, value: str, path: Path, title: str, fmt: str = "{:.3f}") -> None:
    """Policy x teammate-type heatmap of one metric, every cell labelled (the table view)."""
    piv = df.pivot(index="policy", columns="type", values=value)
    piv = piv.loc[[p for p in df["policy"].drop_duplicates()]]
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    fig, ax = plt.subplots(figsize=(1.2 * piv.shape[1] + 2.2, 0.55 * piv.shape[0] + 1.4))
    vmin, vmax = piv.values.min(), piv.values.max()
    ax.imshow(piv.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            x = piv.values[i, j]
            frac = (x - vmin) / (vmax - vmin) if vmax > vmin else 0.0
            ax.text(j, i, fmt.format(x), ha="center", va="center", fontsize=9,
                    color="#ffffff" if frac > 0.55 else TEXT)
    ax.set_xticks(range(piv.shape[1]), piv.columns)
    ax.set_yticks(range(piv.shape[0]), piv.index)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def grouped_bars(df: pd.DataFrame, series: list[str], path: Path, title: str, ylabel: str) -> None:
    """Grouped bars: x = teammate type, one bar per series (fixed colour order), labelled."""
    types = list(df["type"])
    n = len(series)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(1.3 * len(types) + 2.5, 3.6))
    for k, s in enumerate(series):
        xs = [i + (k - (n - 1) / 2) * width for i in range(len(types))]
        ax.bar(xs, df[s], width=width - 0.02, color=SERIES[k], label=s, zorder=2)
        for x, y in zip(xs, df[s]):
            ax.text(x, y + 0.005, f"{y:.2f}", ha="center", va="bottom", fontsize=7, color=TEXT)
    ax.set_xticks(range(len(types)), types)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
