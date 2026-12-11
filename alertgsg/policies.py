"""Patrol policies: the three baselines from the proposal, a stronger
recent-alerts baseline, and the ALERT-GSG variants.

Every policy receives exactly the same information (alerts published before
the decision date), the same budget K and the same reachability constraint,
and returns
    x    (N,) coverage probabilities, sum(x) = K   (0/1 for greedy policies)
    prob (N,) predicted P(cell gets a high-confidence alert in the patrol
         week), used for calibration (Brier score).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hmm import AlertHMM, Prediction
from .preprocess import Observations
from .stackelberg import coverage_lp


@dataclass
class Context:
    week: int
    obs: Observations
    pred: Prediction | None
    hmm: AlertHMM | None
    K: int
    allowed: np.ndarray
    rng: np.random.Generator
    penalty_ratio: float = 0.5
    strategic_weight: float | None = 0.0
    recent_weeks: int = 4
    randomised_weight: float = 2.0


def _greedy(score: np.ndarray, ctx: Context) -> np.ndarray:
    s = np.where(ctx.allowed, score + 1e-9 * ctx.rng.random(len(score)), -np.inf)
    x = np.zeros(len(score))
    x[np.argsort(-s, kind="stable")[: ctx.K]] = 1.0
    return x


def hmm_alert_prob(ctx: Context) -> np.ndarray:
    """P(at least one reliable high-confidence alert next week) from the HMM."""
    p_any = 1.0 - ctx.hmm.EH[:, 0]
    return ctx.pred.p_next @ p_any


def random_policy(ctx: Context):
    n_ok = ctx.allowed.sum()
    x = np.where(ctx.allowed, ctx.K / n_ok, 0.0)
    base = (ctx.obs.raw_H > 0).mean() if ctx.obs.raw_H.size else 0.0
    return x, np.full(len(x), base)


def hotspot_policy(ctx: Context):
    """Baseline (b): cells with the most past high-confidence alerts."""
    hist = ctx.obs.raw_H
    return _greedy(hist.sum(1), ctx), (hist > 0).mean(1)


def recent_policy(ctx: Context):
    """Stronger baseline: most high-confidence alerts in the last few weeks."""
    rec = ctx.obs.raw_H[:, -ctx.recent_weeks :]
    return _greedy(rec.sum(1) + 1e-3 * ctx.obs.raw_H.sum(1), ctx), (rec > 0).mean(1)


def static_stackelberg_policy(ctx: Context):
    """Baseline (c): classical Stackelberg allocation on a static, non-temporal
    risk estimate (long-run mean alert rate)."""
    hist = ctx.obs.raw_H
    risk = hist.mean(1)
    cov = coverage_lp(risk, ctx.K, ctx.penalty_ratio, None, ctx.allowed)
    return cov.x, (hist > 0).mean(1)


def hmm_greedy_policy(ctx: Context):
    """Ablation 'no LP': HMM risk, pick top-K deterministically."""
    return _greedy(ctx.pred.risk, ctx), hmm_alert_prob(ctx)


def alert_gsg_policy(ctx: Context):
    """ALERT-GSG: HMM belief -> coverage LP. With the default strategic weight
    0 the LP returns the risk-ranked top-K (the evidence-based setting, see
    config.PlannerConfig); a positive weight gives randomised coverage."""
    cov = coverage_lp(ctx.pred.risk, ctx.K, ctx.penalty_ratio, ctx.strategic_weight, ctx.allowed)
    return cov.x, hmm_alert_prob(ctx)


def alert_gsg_randomised_policy(ctx: Context):
    """ALERT-GSG with randomised Stackelberg coverage (lambda = 2)."""
    cov = coverage_lp(ctx.pred.risk, ctx.K, ctx.penalty_ratio, ctx.randomised_weight, ctx.allowed)
    return cov.x, hmm_alert_prob(ctx)


def alert_gsg_minimax_policy(ctx: Context):
    """ALERT-GSG with a pure zero-sum (fully strategic offender) LP."""
    cov = coverage_lp(ctx.pred.risk, ctx.K, ctx.penalty_ratio, None, ctx.allowed)
    return cov.x, hmm_alert_prob(ctx)


POLICIES = {
    "Random": random_policy,
    "Hotspot (all history)": hotspot_policy,
    "Recent alerts (4 wk)": recent_policy,
    "Static Stackelberg": static_stackelberg_policy,
    "ALERT-GSG minimax": alert_gsg_minimax_policy,
    "ALERT-GSG randomised": alert_gsg_randomised_policy,
    "ALERT-GSG": alert_gsg_policy,
}
EXTRA_POLICIES = {"HMM greedy (no LP)": hmm_greedy_policy}

BASELINES = ["Random", "Hotspot (all history)", "Recent alerts (4 wk)", "Static Stackelberg"]
NEEDS_HMM = {"HMM greedy (no LP)", "ALERT-GSG minimax", "ALERT-GSG randomised", "ALERT-GSG"}
POLICIES_ALL = {**POLICIES, **EXTRA_POLICIES}
