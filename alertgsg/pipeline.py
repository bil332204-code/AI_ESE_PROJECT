"""End-to-end ALERT-GSG pipeline for one study region.

    ds = dataset_from_sim(simulate_history())        # or dataset_from_gfw(...)
    model = AlertGSG(ds, ModelConfig(), PlannerConfig())
    model.fit(train_weeks=52)
    out = model.plan(week=60)                        # decision at start of week 60

Every decision uses only alerts *published* before that week starts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import ModelConfig, PlannerConfig
from .grid import Grid
from .hmm import AlertHMM, Prediction, neighbour_weights
from .preprocess import Observations, add_reliability, assign, build_observations, completeness_vector, observations_at
from .simulator import SimResult
from .stackelberg import CoverageResult, coverage_lp, sample_patrol


@dataclass
class Dataset:
    name: str
    grid: Grid
    alerts: pd.DataFrame  # assigned: has cell, week, count, published_date
    start: pd.Timestamp
    n_weeks: int
    forest_frac: np.ndarray | None = None  # (N,) in [0, 1]
    truth: np.ndarray | None = None  # (N, T) true loss events (simulation only)
    cell_info: pd.DataFrame | None = None
    extra: dict = field(default_factory=dict)

    def full_observations(self, use_confidence: bool = True) -> Observations:
        """All alerts eventually published (used for *scoring*, never for deciding)."""
        df = add_reliability(self.alerts, self.grid.n_cells, self.n_weeks, self.forest_frac)
        return build_observations(df, self.grid.n_cells, self.n_weeks, use_confidence)

    def week_dates(self) -> pd.DatetimeIndex:
        return pd.date_range(self.start, periods=self.n_weeks, freq="7D")


def dataset_from_sim(res: SimResult, name: str = "simulated-galiyat") -> Dataset:
    g = res.world.grid
    alerts = assign(res.alerts, g, res.start_date, res.n_weeks)
    return Dataset(
        name=name,
        grid=g,
        alerts=alerts,
        start=res.start_date,
        n_weeks=res.n_weeks,
        forest_frac=res.world.forest.astype(float),
        truth=res.true_events,
        cell_info=res.world.to_frame(),
        extra={"posts": res.world.posts.tolist(), "displacements": res.displacements},
    )


def dataset_from_gfw(
    alerts: pd.DataFrame,
    grid: Grid,
    start: str | pd.Timestamp | None = None,
    n_weeks: int | None = None,
    forest_frac: np.ndarray | None = None,
    name: str = "gfw",
) -> Dataset:
    start = pd.Timestamp(start) if start is not None else alerts["alert_date"].min().normalize()
    start = start - pd.Timedelta(days=start.day_of_week)  # align to Monday
    if n_weeks is None:
        n_weeks = int((alerts["alert_date"].max() - start).days // 7) + 1
    return Dataset(name=name, grid=grid, alerts=assign(alerts, grid, start, n_weeks), start=start, n_weeks=n_weeks, forest_frac=forest_frac)


@dataclass
class PlanOutput:
    week: int
    prediction: Prediction
    coverage: CoverageResult
    patrol: np.ndarray  # cell ids patrolled this week
    observations: Observations


class AlertGSG:
    def __init__(self, ds: Dataset, model_cfg: ModelConfig | None = None, planner_cfg: PlannerConfig | None = None):
        self.ds = ds
        self.mcfg = model_cfg or ModelConfig()
        self.pcfg = planner_cfg or PlannerConfig()
        self.hmm = AlertHMM(self.mcfg, neighbour_weights(ds.grid))
        self._obs_cache: dict[int, Observations] = {}

    def observations(self, week: int) -> Observations:
        """Observations for weeks [0, week) as visible at the start of ``week``."""
        if week not in self._obs_cache:
            self._obs_cache[week] = observations_at(
                self.ds.alerts,
                week,
                self.ds.start,
                self.ds.grid.n_cells,
                self.ds.forest_frac,
                self.mcfg.support_window,
                self.mcfg.use_fuzzy,
                self.mcfg.use_confidence,
            )
        return self._obs_cache[week]

    def completeness(self, n: int) -> np.ndarray:
        return completeness_vector(n, self.mcfg.pub_lag_days) if self.mcfg.use_delay else np.ones(n)

    def fit(self, train_weeks: int) -> "AlertGSG":
        obs = self.observations(train_weeks)
        self.hmm.fit(obs, self.completeness(train_weeks))
        self.train_weeks = train_weeks
        return self

    def predict(self, week: int) -> Prediction:
        obs = self.observations(week)
        return self.hmm.predict(obs, self.completeness(week))

    def plan(self, week: int, rng: np.random.Generator | None = None, allowed: np.ndarray | None = None) -> PlanOutput:
        rng = rng or np.random.default_rng(week)
        pred = self.predict(week)
        cov = coverage_lp(pred.risk, self.pcfg.budget_k, self.pcfg.penalty_ratio, self.pcfg.strategic_weight, allowed)
        patrol = sample_patrol(cov.x, rng)
        return PlanOutput(week, pred, cov, patrol, self.observations(week))
