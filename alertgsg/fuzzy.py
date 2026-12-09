"""Fuzzy alert-reliability model (zero-order Sugeno inference).

Every alert pixel gets a reliability r in [0, 1]: how much we believe it marks
real human-caused forest loss rather than noise (cloud shadow, seasonal
leaf change, sensor artefacts).

Inputs
  1. confidence level      low / high / highest (GFW: highest = several
                           satellite systems agree)
  2. spatio-temporal support  how many other alert pixels the same cell had
                           this week and in the previous few weeks (real
                           logging clusters, false alarms are isolated).
                           Only past and same-week alerts are used, so there
                           is no look-ahead in backtesting.
  3. forest fraction        alerts outside forest are less trustworthy.

Rule base (AND = min, output = weighted average of rule constants):

    confidence \\ support   isolated   some   clustered
    low                       0.10     0.35     0.60
    high                      0.40     0.65     0.85
    highest                   0.60     0.85     1.00

The result is then scaled by a forest membership: r *= 0.3 + 0.7*forest.
"""

from __future__ import annotations

import numpy as np

CONF_LEVEL = {"low": 0.0, "high": 0.6, "highest": 1.0}

RULES = np.array(
    [
        [0.10, 0.35, 0.60],  # low confidence
        [0.40, 0.65, 0.85],  # high
        [0.60, 0.85, 1.00],  # highest
    ]
)


def trimf(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Triangular membership; a == b or b == c gives a shoulder."""
    x = np.asarray(x, dtype=float)
    left = np.ones_like(x) if b == a else np.clip((x - a) / (b - a), 0, 1)
    right = np.ones_like(x) if c == b else np.clip((c - x) / (c - b), 0, 1)
    return np.minimum(left, right)


def confidence_memberships(level: np.ndarray) -> np.ndarray:
    """(n, 3) memberships of low / high / highest for a 0..1 level."""
    return np.stack(
        [trimf(level, 0.0, 0.0, 0.6), trimf(level, 0.0, 0.6, 1.0), trimf(level, 0.6, 1.0, 1.0)], axis=1
    )


def support_memberships(support: np.ndarray) -> np.ndarray:
    """(n, 3) memberships isolated / some / clustered.

    ``support`` = number of *other* alert pixels in the same cell in the
    support window. Log scale: 0 -> isolated, ~3 -> some, >= 10 -> clustered.
    """
    s = np.log1p(np.asarray(support, dtype=float))
    return np.stack(
        [
            trimf(s, 0.0, 0.0, np.log1p(3)),
            trimf(s, 0.0, np.log1p(3), np.log1p(10)),
            trimf(s, np.log1p(3), np.log1p(10), np.log1p(10)),
        ],
        axis=1,
    )


def reliability(conf_level: np.ndarray, support: np.ndarray, forest_frac: np.ndarray | float = 1.0) -> np.ndarray:
    mc = confidence_memberships(conf_level)  # (n,3)
    ms = support_memberships(support)  # (n,3)
    w = np.minimum(mc[:, :, None], ms[:, None, :])  # (n,3,3) rule firing strengths
    num = (w * RULES[None]).sum(axis=(1, 2))
    den = w.sum(axis=(1, 2)) + 1e-12
    r = num / den
    forest_frac = np.broadcast_to(np.asarray(forest_frac, dtype=float), r.shape)
    return np.clip(r * (0.3 + 0.7 * np.clip(forest_frac, 0, 1)), 0.0, 1.0)


def explain_rules() -> list[dict]:
    names_c = ["low", "high", "highest"]
    names_s = ["isolated", "some support", "clustered"]
    return [
        {"confidence": names_c[i], "support": names_s[j], "reliability": float(RULES[i, j])}
        for i in range(3)
        for j in range(3)
    ]
