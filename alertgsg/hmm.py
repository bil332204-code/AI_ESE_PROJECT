"""Latent offender-activity HMM learned only from satellite alerts.

Model (one chain per grid cell, parameters shared across cells)
-----------------------------------------------------------------
Hidden state s_t of a cell in week t:
    0 Dormant    no logging
    1 Displaced  low-intensity / newly arrived activity (typically pushed in
                 from a neighbouring cell or just starting)
    2 Active     established logging site

Observations o_t = (H_t, L_t): reliability-weighted alert mass in the cell,
split into high-confidence (high + highest) and low-confidence streams, each
discretised into ``n_bins`` categories. Each stream has its own categorical
emission distribution, so the model learns e.g. that low-confidence alerts
are weak evidence (they also appear in Dormant cells as false alarms).

Neighbour coupling and memory (input-output HMM)
    The transition matrix used for t-1 -> t depends on an observed input
    u_t = (neighbour alert level at t-1, cell had alerts in last W weeks).
    Neighbour level: none / some / high alert mass in the surrounding ring,
    so the model can learn that Dormant -> Displaced is much more likely next
    to an active area: the displacement effect. One transition matrix is
    learned per input value (shrunk towards the pooled matrix).

Reporting delay
    At decision time the latest weeks are incomplete because alerts are
    published with a lag. A publication-mixture emission handles this: with
    probability c_t (completeness, see preprocess.completeness) a week's
    alerts are already visible, otherwise the cell looks empty. A visible
    alert keeps its full weight; an empty, still-incomplete week becomes weak
    evidence. EM accounts for the hidden "published?" variable.

Learning: Baum-Welch (EM) with scaled forward-backward, vectorised over cells.
Inference: forward filtering, then a one-step prediction for the patrol week.
Everything is implemented here with numpy, no HMM library.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ModelConfig
from .grid import Grid
from .preprocess import Observations

EPS_MASS = 0.2  # mass below this counts as "no reliable alert"


@dataclass
class Prediction:
    belief_last: np.ndarray  # (N, S) filtered belief for the last observed week
    p_next: np.ndarray  # (N, S) predicted state distribution for the patrol week
    risk: np.ndarray  # (N,) expected high-confidence alert mass next week
    uncertainty: np.ndarray  # (N,) normalised entropy of p_next, 0..1
    u_next: np.ndarray  # (N,) transition input used for the prediction
    nbr_signal: np.ndarray  # (N,) neighbour alert mass in the last week
    recent_history: np.ndarray  # (N,) 1 if cell had alerts in the history window


def neighbour_weights(grid: Grid):
    """Sparse ring weights: 1.0 for the 8 neighbours, 0.5 for the next ring."""
    a1 = grid.neighbor_matrix(1)
    a2 = grid.neighbor_matrix(2)
    return (a1 + 0.5 * (a2 - a1)).tocsr()


class AlertHMM:
    def __init__(self, cfg: ModelConfig, neighbours: np.ndarray):
        self.cfg = cfg
        self.W = neighbours  # (N, N)
        self.S = cfg.n_states
        self.K = cfg.n_bins
        self.n_nbr = 3 if cfg.use_neighbors else 1
        self.n_hist = 2 if cfg.use_history else 1
        self.U = self.n_nbr * self.n_hist
        self.fitted = False
        self.loglik_trace: list[float] = []

    # ------------------------------------------------------------------ encoding
    @staticmethod
    def _edges(x: np.ndarray, k: int) -> np.ndarray:
        pos = x[x >= EPS_MASS]
        if len(pos) < 20:
            inner = np.array([1.0, 4.0, 10.0])[: k - 2]
        else:
            qs = np.linspace(0, 1, k)[1:-1]  # k=4 -> [1/3, 2/3]
            inner = np.quantile(pos, qs)
        edges = np.concatenate([[EPS_MASS], inner])
        return np.maximum.accumulate(edges + np.arange(len(edges)) * 1e-6)

    def _fit_encoding(self, obs: Observations) -> None:
        self.edges_H = self._edges(obs.H, self.K)
        self.edges_L = self._edges(obs.L, self.K)
        nbr = np.asarray(self.W @ obs.total)
        pos = nbr[nbr >= EPS_MASS]
        self.nbr_thr = float(np.median(pos)) if len(pos) else 1.0

    def _bins(self, obs: Observations) -> tuple[np.ndarray, np.ndarray]:
        Hb = np.searchsorted(self.edges_H, obs.H, side="right")
        Lb = np.searchsorted(self.edges_L, obs.L, side="right")
        return Hb, Lb

    def inputs(self, obs: Observations) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Transition inputs u (N, T+1): column t drives t-1 -> t, built from
        observations up to week t-1 only. Column T is for the patrol week."""
        total = obs.total
        N, T = total.shape
        nbr = np.asarray(self.W @ total)  # (N, T)
        nb = np.zeros((N, T + 1), dtype=int)
        if self.cfg.use_neighbors and T > 0:
            prev = nbr  # value at t-1 for column t
            nb[:, 1:] = np.where(prev < EPS_MASS, 0, np.where(prev < self.nbr_thr, 1, 2))
        hist = np.zeros((N, T + 1), dtype=int)
        if self.cfg.use_history and T > 0:
            hit = (total >= EPS_MASS).astype(float)
            cs = np.concatenate([np.zeros((N, 1)), np.cumsum(hit, axis=1)], axis=1)  # (N, T+1)
            t_idx = np.arange(T + 1)
            lo = np.maximum(t_idx - self.cfg.history_window, 0)
            hist = ((cs[:, t_idx] - cs[:, lo]) > 0).astype(int)
        u = nb * self.n_hist + hist
        nbr_last = nbr[:, -1] if T > 0 else np.zeros(N)
        return u, nbr_last, hist[:, -1]

    # ------------------------------------------------------------------ init
    def _init_params(self) -> None:
        S, K, U = self.S, self.K, self.U
        self.pi = np.array([0.90, 0.06, 0.04])[:S]
        self.pi /= self.pi.sum()
        A = np.array([[0.97, 0.02, 0.01], [0.15, 0.70, 0.15], [0.03, 0.07, 0.90]])[:S, :S]
        A /= A.sum(1, keepdims=True)
        self.A = np.repeat(A[None], U, axis=0)
        # Dormant mostly emits bin 0; Active the high bins.
        base = np.array(
            [
                [0.95, 0.03, 0.015, 0.005],
                [0.40, 0.35, 0.20, 0.05],
                [0.20, 0.15, 0.30, 0.35],
            ]
        )[:S]
        if K != 4:
            base = np.ones((S, K)) + np.outer(np.arange(S), np.arange(K)) * 0.5
            base[0, 0] += 3 * K
        self.EH = base / base.sum(1, keepdims=True)
        self.EL = self.EH.copy()
        self.mu = np.linspace(0.0, 5.0, S)

    # ------------------------------------------------------------------ core
    def _log_emissions(self, Hb: np.ndarray, Lb: np.ndarray, c: np.ndarray, return_resp: bool = False):
        """Delay-aware emission log-likelihood, (N, T, S).

        Publication mixture: with probability c_t the cell's alerts for week t
        are already published (then the usual emission applies), otherwise the
        cell simply looks empty. So for an incomplete recent week
            P(o | s) = c_t E(o | s)                  if any alert is visible
            P(o | s) = c_t E(0 | s) + (1 - c_t)      if nothing is visible
        A visible alert keeps its full evidential weight, an empty week becomes
        weak evidence. With c_t = 1 this is the standard emission.
        """
        ll = np.log(self.EH).T[Hb] + np.log(self.EL).T[Lb]  # (N, T, S)
        zero = ((Hb == 0) & (Lb == 0))[..., None]
        cc = np.broadcast_to(np.clip(c, 1e-6, 1.0)[None, :, None], ll.shape)
        pub = np.log(cc) + ll
        empty = np.logaddexp(pub, np.log1p(-np.minimum(cc, 1 - 1e-12)))
        out = np.where(zero, np.where(cc >= 1.0, ll, empty), pub)
        if not return_resp:
            return out
        # Responsibility that an empty week was genuinely published-and-empty.
        resp = np.where(zero, np.exp(pub - out), 1.0)
        return out, resp

    def _forward(self, logB: np.ndarray, u: np.ndarray):
        N, T, S = logB.shape
        m = logB.max(axis=2, keepdims=True)
        B = np.exp(logB - m)
        alpha = np.empty((N, T, S))
        scale = np.empty((N, T))
        a = self.pi[None] * B[:, 0]
        s = a.sum(1)
        alpha[:, 0] = a / s[:, None]
        scale[:, 0] = s
        for t in range(1, T):
            a = np.einsum("ns,nsk->nk", alpha[:, t - 1], self.A[u[:, t]]) * B[:, t]
            s = a.sum(1)
            alpha[:, t] = a / s[:, None]
            scale[:, t] = s
        loglik = float(np.log(scale).sum() + m.sum())
        return alpha, scale, B, loglik

    def _backward(self, B: np.ndarray, scale: np.ndarray, u: np.ndarray) -> np.ndarray:
        N, T, S = B.shape
        beta = np.empty((N, T, S))
        beta[:, -1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[:, t] = np.einsum("nsk,nk->ns", self.A[u[:, t + 1]], B[:, t + 1] * beta[:, t + 1]) / scale[:, t + 1][:, None]
        return beta

    def fit(self, obs: Observations, c: np.ndarray | None = None) -> "AlertHMM":
        """Baum-Welch on the training observations (all cells pooled)."""
        N, T = obs.H.shape
        if T < 2:
            raise ValueError("Need at least 2 weeks of observations to fit the HMM")
        c = np.ones(T) if (c is None or not self.cfg.use_delay) else c
        self._fit_encoding(obs)
        Hb, Lb = self._bins(obs)
        u = self.inputs(obs)[0][:, :T]
        self._init_params()
        S, K, U = self.S, self.K, self.U
        target = obs.H if self.cfg.use_confidence else obs.total

        prev = -np.inf
        self.loglik_trace = []
        for _ in range(self.cfg.em_iters):
            logB, resp = self._log_emissions(Hb, Lb, c, return_resp=True)
            alpha, scale, B, ll = self._forward(logB, u)
            beta = self._backward(B, scale, u)
            gamma = alpha * beta
            gamma /= gamma.sum(2, keepdims=True)
            self.loglik_trace.append(ll)

            # Expected transitions per input value.
            acc = np.zeros((U, S, S))
            for t in range(1, T):
                xi = (
                    alpha[:, t - 1, :, None]
                    * self.A[u[:, t]]
                    * (B[:, t] * beta[:, t])[:, None, :]
                    / scale[:, t][:, None, None]
                )
                np.add.at(acc, u[:, t], xi)

            # M-step
            self.pi = 0.98 * gamma[:, 0].mean(0) + 0.02 / S
            pooled = acc.sum(0) + 1e-3
            pooled /= pooled.sum(1, keepdims=True)
            prior = 5.0  # pseudo-counts of shrinkage towards pooled transitions
            A = acc + prior * pooled[None]
            self.A = A / A.sum(2, keepdims=True)

            wg = gamma * resp  # unpublished weeks carry no emission information
            EH = np.full((S, K), 0.05)
            EL = np.full((S, K), 0.05)
            for k in range(K):
                EH[:, k] += (wg * (Hb == k)[..., None]).sum((0, 1))
                EL[:, k] += (wg * (Lb == k)[..., None]).sum((0, 1))
            self.EH = EH / EH.sum(1, keepdims=True)
            self.EL = EL / EL.sum(1, keepdims=True)

            if np.isfinite(prev) and abs(ll - prev) < self.cfg.em_tol * abs(prev):
                break
            prev = ll

        gamma_w = gamma.sum((0, 1)) + 1e-9
        self.mu = (gamma * target[..., None]).sum((0, 1)) / gamma_w
        self.state_share = gamma_w / gamma_w.sum()
        self._order_states()
        self.fitted = True
        return self

    def _order_states(self) -> None:
        """Relabel so that 0 = Dormant (least alerts) ... S-1 = Active."""
        order = np.argsort(self.mu, kind="stable")
        self.pi = self.pi[order]
        self.A = self.A[:, order][:, :, order]
        self.EH = self.EH[order]
        self.EL = self.EL[order]
        self.mu = self.mu[order]
        self.state_share = self.state_share[order]

    # ------------------------------------------------------------------ inference
    def filter(self, obs: Observations, c: np.ndarray | None = None) -> np.ndarray:
        """Filtered beliefs P(s_t | o_1..t) for every cell and week, (N, T, S)."""
        T = obs.H.shape[1]
        c = np.ones(T) if (c is None or not self.cfg.use_delay) else c
        Hb, Lb = self._bins(obs)
        u = self.inputs(obs)[0][:, :T]
        alpha, *_ = self._forward(self._log_emissions(Hb, Lb, c), u)
        return alpha

    def predict(self, obs: Observations, c: np.ndarray | None = None) -> Prediction:
        """Belief for the week after the last observed week (the patrol week)."""
        T = obs.H.shape[1]
        c = np.ones(T) if (c is None or not self.cfg.use_delay) else c
        Hb, Lb = self._bins(obs)
        u_all, nbr_last, hist_last = self.inputs(obs)
        alpha, *_ = self._forward(self._log_emissions(Hb, Lb, c), u_all[:, :T])
        last = alpha[:, -1]
        u_next = u_all[:, T]
        p_next = np.einsum("ns,nsk->nk", last, self.A[u_next])
        risk = p_next @ self.mu
        ent = -(p_next * np.log(np.clip(p_next, 1e-12, 1))).sum(1) / np.log(self.S)
        return Prediction(last, p_next, risk, ent, u_next, nbr_last, hist_last)

    # ------------------------------------------------------------------ reporting
    def describe_input(self, u: int) -> str:
        nb, h = divmod(int(u), self.n_hist)
        parts = []
        if self.cfg.use_neighbors:
            parts.append(["no neighbour alerts", "some neighbour alerts", "high neighbour alerts"][nb])
        if self.cfg.use_history:
            parts.append("recent history of alerts" if h else "no recent history")
        return ", ".join(parts) or "single transition matrix"

    def summary(self) -> dict:
        from . import STATE_NAMES

        names = list(STATE_NAMES[: self.S])
        return {
            "states": names,
            "pi": self.pi.round(4).tolist(),
            "mu_high_mass": self.mu.round(3).tolist(),
            "state_share": self.state_share.round(4).tolist(),
            "edges_H": self.edges_H.round(3).tolist(),
            "edges_L": self.edges_L.round(3).tolist(),
            "emission_H": self.EH.round(3).tolist(),
            "emission_L": self.EL.round(3).tolist(),
            "transitions": {self.describe_input(k): self.A[k].round(3).tolist() for k in range(self.U)},
            "em_iterations": len(self.loglik_trace),
            "final_loglik": round(self.loglik_trace[-1], 2) if self.loglik_trace else None,
        }
