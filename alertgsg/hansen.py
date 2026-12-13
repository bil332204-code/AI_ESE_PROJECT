"""Real forest-loss data for Pakistan: Hansen / UMD Global Forest Change.

The CSVs in data/hansen/ (made by scripts/prepare_hansen.py) hold, for every
1 km cell of a study region, the number of forest pixels (canopy >= 30 % in
2000) and the number of those 30 m pixels lost in each year 2001-2024.

They are turned into the same Dataset the rest of ALERT-GSG uses, with one
time step = one YEAR instead of one week: each (cell, year) with loss becomes
one "alert" row whose ``count`` is the number of lost pixels. All Hansen loss is
mapped to confidence "high" (it is a validated annual product, not a noisy
near-real-time alert), so the confidence and delay components of the model
are not exercised here; they are evaluated in the simulator.

A decision for year y uses loss up to and including year y-1 (as if the year's
alerts were aggregated at year end) and is scored on the loss of year y.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ExperimentConfig, ModelConfig
from .grid import Grid
from .pipeline import Dataset
from .regions import get_region

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "hansen"
START = pd.Timestamp("2001-01-01")

# Per region: years used only for training, and the patrol budget K (cells / year).
REGION_SETTINGS = {
    "hazara": {"train_years": 8, "K": 50, "budgets": [10, 25, 50, 100]},  # train 2001-08, decide 2009-24
    "diamer": {"train_years": 5, "K": 10, "budgets": [5, 10, 20, 40]},  # train 2001-05, decide 2006-11 (no loss after)
    "galiyat": {"train_years": 8, "K": 5, "budgets": [2, 5, 10, 20]},
}


def csv_path(region: str) -> Path:
    return DATA / f"{region}_cells.csv"


def available(region: str) -> bool:
    return csv_path(region).exists()


def hansen_dataset(region: str) -> Dataset:
    reg = get_region(region)
    grid = Grid.from_bbox(*reg.bbox, cell_km=1.0)
    df = pd.read_csv(csv_path(region))
    if len(df) != grid.n_cells:
        raise ValueError(f"{csv_path(region)} has {len(df)} cells, grid expects {grid.n_cells}; re-run prepare_hansen.py")
    years = sorted(int(c[5:]) for c in df.columns if c.startswith("loss_"))
    loss = df[[f"loss_{y}" for y in years]].to_numpy()
    cells, ks = np.nonzero(loss)
    lat, lon = grid.centroid(cells)
    dates = START + pd.to_timedelta(7 * ks, unit="D")  # one pseudo-week per year
    alerts = pd.DataFrame(
        {
            "latitude": lat,
            "longitude": lon,
            "alert_date": dates,
            "confidence": "high",
            "published_date": dates + pd.Timedelta(days=1),  # visible from the next period on
            "count": loss[cells, ks].astype(float),
            "cell": cells,
            "week": ks,
        }
    )
    forest_frac = df["forest_frac"].to_numpy(dtype=float)
    info = df[["cell", "row", "col", "lat", "lon"]].copy()
    info["forest"] = df["forest_px"].to_numpy() > 0
    info["forest_frac"] = forest_frac
    return Dataset(
        name=f"hansen-{region}",
        grid=grid,
        alerts=alerts,
        start=START,
        n_weeks=len(years),
        forest_frac=forest_frac,
        truth=None,
        cell_info=info,
        extra={
            "period_unit": "year",
            "period_labels": [str(y) for y in years],
            "region": region,
            "years": years,
            "forest_px": df["forest_px"].to_numpy(),
        },
    )


def hansen_config(region: str, K: int | None = None) -> ExperimentConfig:
    s = REGION_SETTINGS.get(region, REGION_SETTINGS["hazara"])
    cfg = ExperimentConfig(scenario=f"hansen-{region}")
    # yearly steps: shorter memory windows, no publication delay
    cfg.model = ModelConfig(history_window=3, support_window=1, use_delay=False)
    cfg.planner = replace(cfg.planner, budget_k=K or s["K"])
    cfg.train_weeks = s["train_years"]
    cfg.recent_window = 2  # "recent" baseline: last 2 years
    return cfg


def summary(ds: Dataset, cfg: ExperimentConfig) -> dict:
    years = ds.extra["years"]
    loss = ds.full_observations().raw_H
    return {
        "dataset": "Hansen/UMD Global Forest Change GFC-2024-v1.12 (annual, 30 m)",
        "cells": int(ds.grid.n_cells),
        "forest_cells": int((ds.extra["forest_px"] > 0).sum()),
        "loss_pixels": int(loss.sum()),
        "loss_hectares": round(float(loss.sum()) * 0.09, 1),  # 30 m pixel ~ 0.09 ha
        "years": [years[0], years[-1]],
        "train_years": [years[0], years[cfg.train_weeks - 1]],
        "decision_years": [years[cfg.train_weeks], years[-1]],
        "loss_per_year": {str(y): int(v) for y, v in zip(years, loss.sum(0))},
        "cells_with_loss_per_year": {str(y): int(v) for y, v in zip(years, (loss > 0).sum(0))},
    }
