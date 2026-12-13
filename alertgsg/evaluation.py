"""Evaluation protocol.

1. Rolling-origin backtest (replay)
   For every decision week w after the training period, each policy decides
   using only alerts published before week w, and is scored on the alerts of
   week w (held-out future). The world does not react to the plan, the same
   as with real historical data.

   Metrics (proposal section "Evaluation")
   * coverage@K      share of future high-confidence alert pixels in patrolled cells
   * precision@K     share of patrolled cells that get a future high-conf alert
   * new-cell coverage   coverage restricted to alerts in cells that had no
                     alerts in the previous 8 weeks (emerging / displaced activity)
   * shift-week coverage coverage in weeks where the alert pattern moved most
                     (displacement robustness)
   * timeliness      expected delay (days) from the start of a confirmed new
                     outbreak in a cell (repeated alerts, so not a lone false
                     alarm) until the cell is patrolled; and P(patrolled in
                     the outbreak week itself)
   * Brier score / calibration of P(cell has a high-confidence alert)
   * true-loss coverage (simulation only: share of real logging covered)
   Statistics: mean ± std over weeks; paired bootstrap CI of ALERT-GSG minus
   each baseline; repeated over several random worlds (seeds) and regions.

2. Closed-loop simulation (simulation only)
   Each policy actually patrols the simulated forest. Offenders observe the
   patrols, get caught or displace. We measure how much real logging happens
   and how much is intercepted. This is where deterrence and displacement
   effects become measurable.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .config import ExperimentConfig, ModelConfig
from .pipeline import AlertGSG, Dataset, dataset_from_sim
from .policies import BASELINES, NEEDS_HMM, POLICIES, POLICIES_ALL, Context
from .preprocess import assign
from .routing import RouteConfig, TravelModel, default_posts
from .simulator import ForestCrimeSim, alerts_frame, make_world, simulate_history
from .stackelberg import sample_patrol

ABLATIONS = {
    "ALERT-GSG": {},
    "- neighbour coupling": {"use_neighbors": False},
    "- history input": {"use_history": False},
    "- confidence modelling": {"use_confidence": False},
    "- fuzzy reliability": {"use_fuzzy": False},
    "- delay modelling": {"use_delay": False},
}


# ----------------------------------------------------------------------------- helpers
def travel_model(ds: Dataset, route_cfg: RouteConfig | None = None, n_posts: int = 8, train_weeks: int = 52) -> TravelModel:
    """Ranger posts + terrain for a dataset. Real regions without known post
    locations get assumed posts (weighted k-means over training-period alerts)."""
    route_cfg = route_cfg or RouteConfig()
    if ds.extra.get("posts"):
        posts = np.array(ds.extra["posts"], dtype=int)
    else:
        hist = ds.full_observations().raw_all[:, :train_weeks].sum(1)
        posts = default_posts(ds.grid, hist, n_posts)
        ds.extra["posts"] = posts.tolist()
        ds.extra["posts_assumed"] = True
    info = ds.cell_info
    slope = info["slope"].to_numpy() if info is not None and "slope" in info else None
    road = info["road_dist_km"].to_numpy() if info is not None and "road_dist_km" in info else None
    return TravelModel(ds.grid, posts, slope, route_cfg, road)


def reachable_mask(ds: Dataset, route_cfg: RouteConfig | None = None, n_posts: int = 8, train_weeks: int = 52) -> tuple[np.ndarray, np.ndarray]:
    tm = travel_model(ds, route_cfg, n_posts, train_weeks)
    return tm.reachable_mask(), tm.posts


def expected_delay(x_seq: np.ndarray, cap: int = 8) -> float:
    """Expected weeks until first patrol, given weekly coverage probabilities."""
    survive = 1.0
    e = 0.0
    for d, p in enumerate(x_seq[:cap]):
        e += d * survive * p
        survive *= 1 - p
    return e + cap * survive


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean_diff": float(d.mean()), "ci95": [float(lo), float(hi)], "p_le_0": float((boots <= 0).mean())}


def calibration_table(prob: np.ndarray, outcome: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.quantile(prob, np.linspace(0, 1, bins + 1))
    edges = np.unique(edges)
    idx = np.clip(np.searchsorted(edges, prob, side="right") - 1, 0, len(edges) - 2)
    out = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() == 0:
            continue
        out.append({"pred": float(prob[m].mean()), "obs": float(outcome[m].mean()), "n": int(m.sum())})
    return out


# ----------------------------------------------------------------------------- replay
@dataclass
class ReplayResult:
    dataset: str
    weeks: list[int]
    weekly: pd.DataFrame  # one row per (policy, week)
    summary: pd.DataFrame  # one row per policy
    bootstrap: dict
    calibration: dict
    coverage_x: dict = field(default_factory=dict)  # policy -> (N, W) coverage


def run_replay(
    ds: Dataset,
    cfg: ExperimentConfig,
    policies: list[str] | None = None,
    model_cfg: ModelConfig | None = None,
    allowed: np.ndarray | None = None,
    strategic_weight: float | None | str = "config",
    keep_x: bool = False,
    seed: int = 0,
) -> ReplayResult:
    policies = policies or list(POLICIES)
    mcfg = model_cfg or cfg.model
    K = cfg.planner.budget_k
    if strategic_weight == "config":
        strategic_weight = cfg.planner.strategic_weight
    T0 = cfg.train_weeks
    if allowed is None:
        allowed, _ = reachable_mask(ds, train_weeks=T0)
    model = AlertGSG(ds, mcfg, cfg.planner).fit(T0)
    full = ds.full_observations()
    y_all = full.raw_H
    truth = ds.truth
    rng = np.random.default_rng(seed)

    weeks = [w for w in range(T0, ds.n_weeks) if y_all[:, w].sum() > 0]
    xs = {p: np.zeros((ds.grid.n_cells, len(weeks))) for p in policies}
    probs = {p: [] for p in policies}
    outcomes = []
    rows = []

    for j, w in enumerate(weeks):
        obs = model.observations(w)
        pred = model.predict(w) if any(p in NEEDS_HMM for p in policies) else None
        y = y_all[:, w]
        prior = full.raw_all[:, max(0, w - 8) : w].sum(1)
        y_new = np.where(prior == 0, y, 0.0)
        hit = (y > 0).astype(float)
        outcomes.append(hit)
        for p in policies:
            ctx = Context(w, obs, pred, model.hmm, K, allowed, rng, cfg.planner.penalty_ratio, strategic_weight, recent_weeks=cfg.recent_window)
            x, prob = POLICIES_ALL[p](ctx)
            xs[p][:, j] = x
            probs[p].append(prob)
            row = {
                "policy": p,
                "week": w,
                "coverage": float((x * y).sum() / y.sum()),
                "precision": float((x * hit).sum() / K),
                "new_cell_coverage": float((x * y_new).sum() / y_new.sum()) if y_new.sum() > 0 else np.nan,
                "brier": float(((prob - hit) ** 2).mean()),
            }
            if truth is not None and truth[:, w].sum() > 0:
                row["true_loss_coverage"] = float((x * truth[:, w]).sum() / truth[:, w].sum())
            rows.append(row)

    weekly = pd.DataFrame(rows)

    # Displacement robustness: weeks where the active-cell set changed most.
    jac = []
    for w in weeks:
        a = set(np.flatnonzero(full.raw_H[:, max(0, w - 4) : w].sum(1) > 0))
        b = set(np.flatnonzero(full.raw_H[:, w : w + 4].sum(1) > 0))
        jac.append(len(a & b) / max(len(a | b), 1))
    jac = np.array(jac)
    shift_weeks = set(np.array(weeks)[jac <= np.quantile(jac, 0.25)])
    weekly["shift_week"] = weekly["week"].isin(shift_weeks)

    # Timeliness. A *confirmed* outbreak = first high-confidence alert in a cell
    # after >= 8 quiet weeks, followed by alerts in >= 2 of the 4 weeks from
    # its start (isolated false alarms do not count). In simulation we also use
    # the true start of logging in a previously quiet cell.
    wk_index = {w: j for j, w in enumerate(weeks)}
    outbreaks, true_outbreaks = [], []
    for w in weeks:
        quiet = full.raw_all[:, max(0, w - 8) : w].sum(1) == 0
        persist = (y_all[:, w : w + 4] > 0).sum(1) >= 2
        outbreaks += [(c, wk_index[w]) for c in np.flatnonzero((y_all[:, w] > 0) & quiet & persist)]
        if truth is not None:
            tq = truth[:, max(0, w - 8) : w].sum(1) == 0
            true_outbreaks += [(c, wk_index[w]) for c in np.flatnonzero((truth[:, w] > 0) & tq)]

    outcome_arr = np.concatenate(outcomes)
    summary_rows = []
    calibration = {}
    for p in policies:
        d = weekly[weekly.policy == p]
        prob_arr = np.concatenate(probs[p])
        clim = outcome_arr.mean()
        brier = float(((prob_arr - outcome_arr) ** 2).mean())
        brier_clim = float(((clim - outcome_arr) ** 2).mean())
        delays = [expected_delay(xs[p][c, j:]) for c, j in outbreaks] or [np.nan]
        anticip = [xs[p][c, j] for c, j in outbreaks] or [np.nan]
        r = {
            "policy": p,
            "coverage_mean": d.coverage.mean(),
            "coverage_std": d.coverage.std(),
            "precision_mean": d.precision.mean(),
            "precision_std": d.precision.std(),
            "new_cell_coverage": d.new_cell_coverage.mean(),
            "shift_week_coverage": d[d.shift_week].coverage.mean(),
            "brier": brier,
            "brier_skill": 1 - brier / brier_clim if brier_clim > 0 else np.nan,
            "outbreak_anticipation": float(np.mean(anticip)),
            "response_delay_days": float(7 * np.mean(delays)),
        }
        if "true_loss_coverage" in d:
            r["true_loss_coverage"] = d.true_loss_coverage.mean()
        if true_outbreaks:
            r["true_response_delay_days"] = float(7 * np.mean([expected_delay(xs[p][c, j:]) for c, j in true_outbreaks]))
        r["n_outbreaks"] = len(outbreaks)
        summary_rows.append(r)
        if p in ("ALERT-GSG", "Hotspot (all history)", "Recent alerts (4 wk)"):
            calibration[p] = calibration_table(prob_arr, outcome_arr)
    summary = pd.DataFrame(summary_rows).set_index("policy")

    boot = {}
    if "ALERT-GSG" in policies:
        ours = weekly[weekly.policy == "ALERT-GSG"].coverage.to_numpy()
        for b in policies:
            if b == "ALERT-GSG":
                continue
            boot[b] = paired_bootstrap(ours, weekly[weekly.policy == b].coverage.to_numpy())

    return ReplayResult(ds.name, weeks, weekly, summary, boot, calibration, xs if keep_x else {})


def run_ablations(ds: Dataset, cfg: ExperimentConfig, allowed: np.ndarray | None = None, strategic_weight: float | None | str = "config") -> pd.DataFrame:
    rows = []
    for name, changes in ABLATIONS.items():
        mcfg = replace(cfg.model, **changes)
        res = run_replay(ds, cfg, ["ALERT-GSG", "ALERT-GSG randomised"], mcfg, allowed, strategic_weight)
        s = res.summary
        rows.append(
            {
                "variant": name,
                "coverage": s.loc["ALERT-GSG", "coverage_mean"],
                "coverage_randomised": s.loc["ALERT-GSG randomised", "coverage_mean"],
                "new_cell_coverage": s.loc["ALERT-GSG", "new_cell_coverage"],
                "brier_skill": s.loc["ALERT-GSG", "brier_skill"],
                **({"true_loss_coverage": s.loc["ALERT-GSG", "true_loss_coverage"]} if "true_loss_coverage" in s else {}),
            }
        )
    return pd.DataFrame(rows).set_index("variant")


# ----------------------------------------------------------------------------- closed loop
def run_closed_loop(
    cfg: ExperimentConfig,
    policies: list[str] | None = None,
    strategic_weight: float | None | str = "config",
    seed: int | None = None,
    replicate: int = 0,
) -> pd.DataFrame:
    """Every policy patrols its own copy of the same simulated world.

    ``replicate`` changes only the random dynamics (same geography), to
    measure how much results vary from chance alone.

    Weeks [0, train) use the historical ranger policy (identical for all, so
    every policy starts from the same state); afterwards the policy decides.
    """
    policies = policies or list(POLICIES) + ["No patrol"]
    if strategic_weight == "config":
        strategic_weight = cfg.planner.strategic_weight
    sim_cfg = cfg.sim if seed is None else replace(cfg.sim, seed=seed)
    world = make_world(cfg.grid, sim_cfg)
    T0, T = cfg.train_weeks, sim_cfg.n_weeks
    K = cfg.planner.budget_k

    base = ForestCrimeSim(world, sim_cfg, seed=sim_cfg.seed + 1 + 7919 * replicate)
    for _ in range(T0):
        base.step(base.historical_patrol())

    # Train the HMM once on the shared history.
    hist_ds = _sim_dataset(base, T)
    model = AlertGSG(hist_ds, cfg.model, cfg.planner).fit(T0)
    allowed, _ = reachable_mask(hist_ds, train_weeks=T0)

    rows = []
    for p in policies:
        sim = copy.deepcopy(base)
        rng = np.random.default_rng(1000 + (seed or 0) + 7919 * replicate)
        t0 = time.time()
        for w in range(T0, T):
            if p == "No patrol":
                patrol = np.zeros(world.grid.n_cells, dtype=bool)
            else:
                ds_w = _sim_dataset(sim, T)
                m = AlertGSG(ds_w, cfg.model, cfg.planner)
                m.hmm = model.hmm  # trained parameters, new observations
                obs = m.observations(w)
                pred = m.predict(w) if p in NEEDS_HMM else None
                ctx = Context(w, obs, pred, model.hmm, K, allowed, rng, cfg.planner.penalty_ratio, strategic_weight)
                x, _ = POLICIES_ALL[p](ctx)
                patrol = np.zeros(world.grid.n_cells, dtype=bool)
                patrol[sample_patrol(x, rng)] = True
            sim.step(patrol)
        ev = np.array(sim.log.true_events[T0:T]).T  # (N, W)
        pat = np.array(sim.log.patrols[T0:T]).T
        rows.append(
            {
                "policy": p,
                "seed": sim_cfg.seed,
                "replicate": replicate,
                "true_loss_events": int(ev.sum()),
                "loss_in_patrolled_cells": int((ev * pat).sum()),
                "interception_rate": float((ev * pat).sum() / max(ev.sum(), 1)),
                "groups_caught": int(sum(sim.log.caught[T0:T])),
                "displacements": int(sum(1 for d in sim.log.displacements if d[0] >= T0)),
                "runtime_s": round(time.time() - t0, 1),
            }
        )
    df = pd.DataFrame(rows).set_index("policy")
    if "No patrol" in df.index:
        df["loss_reduction_vs_no_patrol"] = 1 - df["true_loss_events"] / df.loc["No patrol", "true_loss_events"]
    return df


def _sim_dataset(sim: ForestCrimeSim, n_weeks: int) -> Dataset:
    g = sim.world.grid
    alerts = assign(alerts_frame(sim.log.alerts), g, sim.start, n_weeks)
    truth = np.zeros((g.n_cells, n_weeks))
    if sim.log.true_events:
        te = np.array(sim.log.true_events).T
        truth[:, : te.shape[1]] = te
    return Dataset(
        name="closed-loop",
        grid=g,
        alerts=alerts,
        start=sim.start,
        n_weeks=n_weeks,
        forest_frac=sim.world.forest.astype(float),
        truth=truth,
        cell_info=sim.world.to_frame(),
        extra={"posts": sim.world.posts.tolist()},
    )


def sim_dataset(cfg: ExperimentConfig, seed: int) -> Dataset:
    return dataset_from_sim(simulate_history(cfg.grid, replace(cfg.sim, seed=seed)), name=f"sim-seed{seed}")


__all__ = [
    "BASELINES",
    "run_replay",
    "run_ablations",
    "run_closed_loop",
    "sim_dataset",
    "reachable_mask",
    "paired_bootstrap",
    "expected_delay",
]
