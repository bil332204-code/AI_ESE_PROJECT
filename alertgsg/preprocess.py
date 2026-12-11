"""Alerts -> per-cell weekly observation arrays.

Steps
  1. assign every alert pixel to a grid cell and a week index,
  2. keep only alerts that were *published* before the decision time
     (no look-ahead), see :func:`visible_at`,
  3. compute fuzzy reliability per pixel (alertgsg/fuzzy.py),
  4. sum reliability-weighted pixels per (cell, week), split by confidence:
        H = high + highest confidence mass,   L = low confidence mass.

Also provides the *completeness* curve used by the delay-aware HMM: the
probability that an alert from a week ``a`` weeks before the decision has
already been published.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import fuzzy
from .grid import Grid


@dataclass
class Observations:
    H: np.ndarray  # (N, T) reliability-weighted high/highest-confidence mass
    L: np.ndarray  # (N, T) reliability-weighted low-confidence mass
    raw_H: np.ndarray  # (N, T) unweighted high/highest pixel counts
    raw_all: np.ndarray  # (N, T) unweighted pixel counts, all confidences

    @property
    def total(self) -> np.ndarray:
        return self.H + self.L


def week_index(dates: pd.Series, start: pd.Timestamp) -> np.ndarray:
    return ((pd.to_datetime(dates) - start).dt.days // 7).to_numpy()


def assign(alerts: pd.DataFrame, grid: Grid, start: pd.Timestamp, n_weeks: int) -> pd.DataFrame:
    """Add ``cell`` and ``week`` columns; drop alerts outside grid or period."""
    df = alerts.copy()
    if "count" not in df.columns:
        df["count"] = 1.0
    df["cell"] = grid.cell_of(df["latitude"].to_numpy(), df["longitude"].to_numpy())
    df["week"] = week_index(df["alert_date"], start)
    keep = (df["cell"] >= 0) & (df["week"] >= 0) & (df["week"] < n_weeks)
    return df.loc[keep].reset_index(drop=True)


def visible_at(alerts: pd.DataFrame, decision_date: pd.Timestamp) -> pd.DataFrame:
    """Alerts a forest officer could actually see on ``decision_date``."""
    return alerts.loc[alerts["published_date"] < decision_date]


def add_reliability(
    df: pd.DataFrame,
    n_cells: int,
    n_weeks: int,
    forest_frac: np.ndarray | None = None,
    support_window: int = 4,
    use_fuzzy: bool = True,
) -> pd.DataFrame:
    df = df.copy()
    if not use_fuzzy or df.empty:
        df["reliability"] = 1.0
        return df
    # Pixel counts per (cell, week), then same-cell support over the window
    # [week - support_window, week] (past + current week only).
    counts = np.zeros((n_cells, n_weeks))
    np.add.at(counts, (df["cell"].to_numpy(), df["week"].to_numpy()), df["count"].to_numpy())
    csum = np.concatenate([np.zeros((n_cells, 1)), np.cumsum(counts, axis=1)], axis=1)
    w = df["week"].to_numpy()
    c = df["cell"].to_numpy()
    lo = np.maximum(w - support_window, 0)
    window_total = csum[c, w + 1] - csum[c, lo]
    support = np.maximum(window_total - df["count"].to_numpy(), 0)
    level = df["confidence"].map(fuzzy.CONF_LEVEL).fillna(0.0).to_numpy()
    if "tree_cover" in df.columns and df["tree_cover"].notna().any():
        # Pixel-level tree cover (%) from the GFW export: <=10% -> 0, >=50% -> 1.
        ff = np.clip((df["tree_cover"].fillna(50).to_numpy(dtype=float) - 10) / 40, 0, 1)
    else:
        ff = 1.0 if forest_frac is None else forest_frac[c]
    df["support"] = support
    df["reliability"] = fuzzy.reliability(level, support, ff)
    return df


def build_observations(df: pd.DataFrame, n_cells: int, n_weeks: int, use_confidence: bool = True) -> Observations:
    H = np.zeros((n_cells, n_weeks))
    L = np.zeros((n_cells, n_weeks))
    raw_H = np.zeros((n_cells, n_weeks))
    raw_all = np.zeros((n_cells, n_weeks))
    if df.empty:
        return Observations(H, L, raw_H, raw_all)
    cell = df["cell"].to_numpy()
    week = df["week"].to_numpy()
    cnt = df["count"].to_numpy(dtype=float)
    rel = df["reliability"].to_numpy(dtype=float) if "reliability" in df else np.ones(len(df))
    is_high = df["confidence"].isin(["high", "highest"]).to_numpy()
    np.add.at(raw_all, (cell, week), cnt)
    np.add.at(raw_H, (cell[is_high], week[is_high]), cnt[is_high])
    if use_confidence:
        np.add.at(H, (cell[is_high], week[is_high]), (cnt * rel)[is_high])
        np.add.at(L, (cell[~is_high], week[~is_high]), (cnt * rel)[~is_high])
    else:
        # Ablation: one stream, confidence ignored.
        np.add.at(H, (cell, week), cnt * rel)
    return Observations(H, L, raw_H, raw_all)


def observations_at(
    assigned: pd.DataFrame,
    decision_week: int,
    start: pd.Timestamp,
    n_cells: int,
    forest_frac: np.ndarray | None = None,
    support_window: int = 4,
    use_fuzzy: bool = True,
    use_confidence: bool = True,
) -> Observations:
    """Observation arrays for weeks [0, decision_week) as seen at the start of
    ``decision_week``."""
    decision_date = start + pd.Timedelta(days=7 * decision_week)
    vis = visible_at(assigned, decision_date)
    vis = vis.loc[vis["week"] < decision_week]
    vis = add_reliability(vis, n_cells, decision_week, forest_frac, support_window, use_fuzzy)
    return build_observations(vis, n_cells, decision_week, use_confidence)


def completeness(ages: np.ndarray, lag_days: tuple[int, int], n_mc: int = 20000, seed: int = 0) -> np.ndarray:
    """P(alert already published | its week is ``age`` weeks before decision).

    age 0 = the week just before the decision. Alert day within its week is
    uniform on [0, 7); publication lag uniform on [lag_lo, lag_hi] days.
    """
    rng = np.random.default_rng(seed)
    d = rng.uniform(0, 7, n_mc)
    lag = rng.integers(lag_days[0], lag_days[1] + 1, n_mc)
    ages = np.asarray(ages)
    return np.array([np.mean(d + lag < 7 * (a + 1)) for a in ages.ravel()]).reshape(ages.shape)


def completeness_vector(n_weeks: int, lag_days: tuple[int, int]) -> np.ndarray:
    """Per-week weights for a series ending just before the decision week."""
    ages = np.arange(n_weeks)[::-1]  # last week has age 0
    c = np.ones(n_weeks)
    tail = min(n_weeks, 6)
    c[-tail:] = completeness(ages[-tail:], lag_days)
    return np.clip(c, 0.02, 1.0)
