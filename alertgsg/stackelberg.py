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

Solvers:
* ``coverage_lp`` / ``minimax_coverage``: zero-sum game. The defender
  minimises the offender's best expected utility (one LP). In zero-sum games
  this equals the Strong Stackelberg Equilibrium. ``coverage_lp`` also has a
  mixed-population mode (some offenders stay, some adapt) and reachability.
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


def coverage_lp(
    reward: np.ndarray,
    budget: float,
    penalty_ratio: float = 0.5,
    strategic_weight: float | None = None,
    allowed: np.ndarray | None = None,
    max_targets: int = 400,
) -> CoverageResult:
    """Stackelberg coverage LP.

    Offender utility at cell i:  U_i(x) = (1 - x_i) R_i - x_i P_i,  P_i = rho R_i.
    v = the best utility any *adaptive* offender can still get (its best response).

    * strategic_weight = None  -> pure zero-sum Stackelberg (minimax):
          min  v
    * strategic_weight = lam   -> mixed population of offenders:
          max  sum_i R_i x_i  -  lam * v
      The first term is activity intercepted from offenders who stay where
      they are; the second penalises what adaptive offenders can still gain
      by displacing to the best unprotected cell. lam = 0 gives greedy top-K,
      lam -> infinity gives minimax. Still a single LP.

    subject to  v >= U_i(x) for all candidate cells,  v >= R_j for cells that
    cannot be covered,  sum x <= K,  0 <= x <= 1, and x_i = 0 where
    ``allowed`` is False (cells no ranger team can reach this week).
    """
    R = np.maximum(np.asarray(reward, dtype=float), 0.0)
    N = len(R)
    ok = np.ones(N, dtype=bool) if allowed is None else np.asarray(allowed, dtype=bool)
    K = float(min(budget, ok.sum()))
    order = np.argsort(-np.where(ok, R, -1.0), kind="stable")
    m = int(min(max(max_targets, int(np.ceil(K)) + 1), ok.sum()))
    cand = order[:m]
    others = np.setdiff1d(np.arange(N), cand)
    v_floor = float(R[others].max()) if len(others) else 0.0  # uncovered cells
    Rc = R[cand]
    Pc = penalty_ratio * Rc

    c = np.zeros(m + 1)
    if strategic_weight is None:
        c[-1] = 1.0
    else:
        c[:m] = -Rc
        c[-1] = float(strategic_weight)
    A_ub = np.zeros((m + 1, m + 1))
    A_ub[:m, :m] = -np.diag(Rc + Pc)
    A_ub[:m, -1] = -1.0
    A_ub[m, :m] = 1.0
    b_ub = np.concatenate([-Rc, [K]])
    bounds = [(0.0, 1.0)] * m + [(v_floor, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Coverage LP failed: {res.message}")

    x = np.zeros(N)
    x[cand] = np.clip(res.x[:m], 0.0, 1.0)
    # Unused budget (remaining rewards ~0) is spent greedily on allowed cells.
    left = K - x.sum()
    if left > 1e-9:
        for i in order:
            if not ok[i]:
                continue
            add = min(1.0 - x[i], left)
            x[i] += add
            left -= add
            if left <= 1e-9:
                break
    ua = (1 - x) * R - x * penalty_ratio * R
    attacker = float(ua.max()) if N else 0.0
    return CoverageResult(x=x, attacker_value=attacker, defender_value=float((x * R).sum()))


def minimax_coverage(reward: np.ndarray, budget: float, penalty_ratio: float = 0.5, allowed: np.ndarray | None = None) -> CoverageResult:
    """Zero-sum Stackelberg (minimax) coverage: equals the Strong Stackelberg
    Equilibrium in zero-sum security games."""
    return coverage_lp(reward, budget, penalty_ratio, None, allowed)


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
