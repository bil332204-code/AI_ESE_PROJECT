"""Stackelberg patrol allocation (Green Security Game) solved with linear
programming.

The defender (forest department) commits to a *randomised* coverage vector
x in [0, 1]^N with sum(x) <= K (K = patrol teams per week). Offenders observe
the coverage pattern (not the daily draw) and pick the cell with the best
expected payoff for them. Randomisation is what makes the plan
deterrence-aware: always patrolling the same top-K cells is predictable and
simply displaces offenders to cell K+1.

Payoffs come from the HMM belief:
    R_i  offender reward if cell i is unpatrolled = predicted activity risk
    P_i  offender penalty if caught               = penalty_ratio * R_i

Two solvers:
* ``minimax_coverage``: zero-sum game. The defender minimises the offender's
  best expected utility (one LP). In zero-sum games this equals the Strong
  Stackelberg Equilibrium.
* ``sse_multiple_lps``: general-sum game (defender values forest damage
  differently from offender gain), solved with the multiple-LPs method
  (Conitzer & Sandholm, 2006) over the top-M candidate cells.

``sample_patrol`` turns the coverage probabilities into a concrete set of K
cells for this week (systematic sampling, preserving each cell's marginal
probability exactly).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class CoverageResult:
    x: np.ndarray  # (N,) coverage probabilities
    attacker_value: float  # offender's best expected utility at equilibrium
    defender_value: float
    target: int | None = None  # SSE: the offender's best-response cell
    status: str = "optimal"


def minimax_coverage(reward: np.ndarray, budget: float, penalty_ratio: float = 0.5, max_targets: int = 300) -> CoverageResult:
    """Zero-sum Stackelberg/minimax coverage via one LP.

    min v  s.t.  (1 - x_i) R_i - x_i P_i <= v   for every candidate cell i
                 sum x <= K,  0 <= x_i <= 1

    Only the ``max_targets`` riskiest cells are given LP variables; the rest
    have such low reward that the offender's best response never lies there
    (checked after solving).
    """
    R = np.maximum(np.asarray(reward, dtype=float), 0.0)
    N = len(R)
    K = float(min(budget, N))
    order = np.argsort(-R, kind="stable")
    m = int(min(max(max_targets, int(np.ceil(K)) + 1), N))
    cand = order[:m]
    Rc = R[cand]
    Pc = penalty_ratio * Rc

    # variables: x_1..x_m, v
    c = np.zeros(m + 1)
    c[-1] = 1.0
    # -(R+P) x_i - v <= -R_i
    A_ub = np.zeros((m + 1, m + 1))
    A_ub[:m, :m] = -np.diag(Rc + Pc)
    A_ub[:m, -1] = -1.0
    b_ub = np.concatenate([-Rc, [K]])
    A_ub[m, :m] = 1.0  # sum x <= K
    bounds = [(0.0, 1.0)] * m + [(None, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Coverage LP failed: {res.message}")

    x = np.zeros(N)
    x[cand] = np.clip(res.x[:m], 0.0, 1.0)
    v = float(res.x[-1])
    # Any unused budget (all remaining cells have reward ~0) goes greedily.
    left = K - x.sum()
    if left > 1e-9:
        for i in order:
            add = min(1.0 - x[i], left)
            x[i] += add
            left -= add
            if left <= 1e-9:
                break
    outside = R[order[m:]].max() if m < N else 0.0
    attacker = max(v, float(outside))
    return CoverageResult(x=x, attacker_value=attacker, defender_value=-attacker)


def sse_multiple_lps(
    att_reward: np.ndarray,
    def_loss: np.ndarray,
    budget: float,
    penalty_ratio: float = 0.5,
    top_m: int = 60,
) -> CoverageResult:
    """General-sum Strong Stackelberg Equilibrium via multiple LPs.

    Offender:  U_a(i) = (1 - x_i) R_i - x_i P_i
    Defender:  U_d(i) = -(1 - x_i) D_i        (loss D_i when cell i is hit)

    For each candidate cell t: maximise U_d(t) subject to t being an offender
    best response. Return the best of these LPs. Cells outside the top-M by
    reward are left uncovered (their reward is below the equilibrium value).
    """
    R = np.maximum(np.asarray(att_reward, dtype=float), 0.0)
    D = np.maximum(np.asarray(def_loss, dtype=float), 0.0)
    N = len(R)
    K = float(min(budget, N))
    cand = np.argsort(-R, kind="stable")[: min(top_m, N)]
    m = len(cand)
    Rc, Pc, Dc = R[cand], penalty_ratio * R[cand], D[cand]

    best: CoverageResult | None = None
    for ti in range(m):
        # maximise -(1 - x_t) D_t  <=>  minimise -D_t x_t
        c = np.zeros(m)
        c[ti] = -Dc[ti]
        # U_a(i) <= U_a(t)  for all i != t:
        # (1-x_i)R_i - x_i P_i - (1-x_t)R_t + x_t P_t <= 0
        # -(R_i+P_i) x_i + (R_t+P_t) x_t <= R_t - R_i
        rows, rhs = [], []
        for i in range(m):
            if i == ti:
                continue
            row = np.zeros(m)
            row[i] = -(Rc[i] + Pc[i])
            row[ti] = Rc[ti] + Pc[ti]
            rows.append(row)
            rhs.append(Rc[ti] - Rc[i])
        rows.append(np.ones(m))
        rhs.append(K)
        res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=[(0, 1)] * m, method="highs")
        if not res.success:
            continue
        xt = res.x
        ud = -(1 - xt[ti]) * Dc[ti]
        if best is None or ud > best.defender_value + 1e-12:
            x = np.zeros(N)
            x[cand] = np.clip(xt, 0, 1)
            ua = (1 - xt[ti]) * Rc[ti] - xt[ti] * Pc[ti]
            best = CoverageResult(x=x, attacker_value=float(ua), defender_value=float(ud), target=int(cand[ti]))
    if best is None:
        raise RuntimeError("No feasible SSE LP")
    return best


def sample_patrol(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Systematic (Madow) sampling: exactly round(sum x) distinct cells with
    P(cell i chosen) = x_i. Returns sorted cell ids."""
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    k = int(round(x.sum()))
    if k == 0:
        return np.array([], dtype=int)
    perm = rng.permutation(len(x))  # random order avoids spatial artefacts
    cum = np.cumsum(x[perm])
    points = rng.random() + np.arange(k)
    idx = np.searchsorted(cum, points, side="right")
    idx = np.clip(idx, 0, len(x) - 1)
    return np.sort(np.unique(perm[idx]))


def greedy_top_k(score: np.ndarray, k: int) -> np.ndarray:
    return np.sort(np.argsort(-np.asarray(score), kind="stable")[:k])
