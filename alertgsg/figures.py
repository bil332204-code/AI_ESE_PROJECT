"""Result figures for the report, slides and dashboard (matplotlib).

Colour use follows one rule: ALERT-GSG is the accent (blue), every other
policy is neutral grey, so the eye goes to "ours vs the rest". Multi-line
charts use a validated categorical order (blue, orange, aqua, yellow) with a
legend and direct end labels, so identity never relies on colour alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OURS = "#257de0"
GREY = "#b9b9b9"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
# Colour follows the policy, never its rank: the same policy has the same colour in every chart.
POLICY_COLORS = {
    "ALERT-GSG": SERIES[0],
    "Recent alerts (4 wk)": SERIES[1],
    "Static Stackelberg": SERIES[2],
    "Hotspot (all history)": SERIES[3],
    "Recent loss (last 2 yrs)": SERIES[1],
    "Hotspot (all past loss)": SERIES[3],
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 12,
        "axes.edgecolor": "#c2c2c2",
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.titlesize": 14,
        "axes.titleweight": "semibold",
        "axes.titlecolor": INK,
        "figure.dpi": 100,
    }
)


def _clean(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def bar_compare(names, means, stds, title, xlabel, path, ours="ALERT-GSG", pct=True, subtitle=None):
    order = np.argsort(means)
    names = [names[i] for i in order]
    means = np.asarray(means)[order]
    stds = np.asarray(stds)[order]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(names) + 1.6))
    colors = [OURS if n == ours else GREY for n in names]
    y = np.arange(len(names))
    ax.barh(y, means, height=0.55, color=colors, xerr=stds, error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
    for yi, m, s in zip(y, means, stds):
        txt = f"{m:.0%}" if pct else f"{m:.1f}"
        ax.text(max(m, 0) + s + 0.01 * max(abs(means).max(), 1e-9), yi, txt, va="center", color=INK, fontsize=11)
    ax.set_yticks(y, names)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() == ours:
            lbl.set_fontweight("bold")
            lbl.set_color(INK)
    ax.set_xlabel(xlabel)
    if pct:
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.axvline(0, color="#c2c2c2", linewidth=1)
    ax.set_title(title, loc="left")
    if subtitle:
        fig.text(0.01, 0.005, subtitle, fontsize=9, color=INK2)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def budget_curve(budget: dict, path, title="Coverage of future alerts vs patrol budget"):
    """budget: {policy: {K: mean}}"""
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ends = {}
    for name, series in budget.items():
        ks = sorted(series, key=float)
        vals = [series[k] for k in ks]
        ks = [float(k) for k in ks]
        ax.plot(ks, vals, color=POLICY_COLORS.get(name, GREY), linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=2, label=name)
        ends[name] = (ks[-1], vals[-1])
    # Direct end labels only where they cannot collide; the legend always carries identity.
    span = max(v for _, v in ends.values()) - min(v for _, v in ends.values()) or 1
    for name, (k, v) in ends.items():
        if all(abs(v - v2) > 0.06 * span for n2, (_, v2) in ends.items() if n2 != name):
            ax.annotate(name, (k, v), xytext=(8, 0), textcoords="offset points", va="center", color=INK, fontsize=10)
    ax.set_xscale("log", base=2)
    kk = sorted(float(k) for k in next(iter(budget.values())))
    ax.set_xticks(kk, [str(int(k)) for k in kk])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Patrol budget K (1 km cells per week)")
    ax.set_ylabel("Future high-confidence alerts covered")
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, loc="upper left")
    _clean(ax, "y")
    ax.set_xlim(right=kk[-1] * 2.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def calibration_plot(cal: dict, path):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    mx = 0
    for name, rows in cal.items():
        color = POLICY_COLORS.get(name, GREY)
        p = [r["pred"] for r in rows]
        o = [r["obs"] for r in rows]
        mx = max(mx, max(p + o))
        ax.plot(p, o, color=color, linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=2, label=name)
    ax.plot([0, mx], [0, mx], color="#c2c2c2", linewidth=1, label="perfect calibration")
    ax.set_xlabel("Predicted P(high-confidence alert next week)")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration (reliability curve)", loc="left")
    ax.legend(frameon=False, fontsize=10)
    _clean(ax, "both")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p
