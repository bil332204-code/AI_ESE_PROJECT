"""Unit tests for the Day-1 core: grid, simulator, loader, fuzzy, HMM, LP."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alertgsg import fuzzy  # noqa: E402
from alertgsg.config import GridConfig, ModelConfig, SimConfig  # noqa: E402
from alertgsg.gfw_loader import load_gfw_csv, standardise_alerts  # noqa: E402
from alertgsg.grid import Grid  # noqa: E402
from alertgsg.hmm import AlertHMM, neighbour_weights  # noqa: E402
from alertgsg.pipeline import AlertGSG, dataset_from_sim  # noqa: E402
from alertgsg.preprocess import Observations, completeness, observations_at  # noqa: E402
from alertgsg.simulator import simulate_history  # noqa: E402
from alertgsg.stackelberg import minimax_coverage, sample_patrol, sse_multiple_lps  # noqa: E402

SMALL_GRID = GridConfig(n_rows=10, n_cols=10)
SMALL_SIM = SimConfig(n_weeks=60, n_groups=4, seed=3)


@pytest.fixture(scope="module")
def small_ds():
    return dataset_from_sim(simulate_history(SMALL_GRID, SMALL_SIM))


# ----------------------------------------------------------------- grid
def test_grid_roundtrip():
    g = Grid.from_config(GridConfig())
    cells = np.arange(g.n_cells)
    lat, lon = g.centroid(cells)
    assert np.array_equal(g.cell_of(lat, lon), cells)
    assert g.cell_of(np.array([0.0]), np.array([0.0]))[0] == -1


def test_neighbor_matrix():
    g = Grid.from_config(SMALL_GRID)
    a = g.neighbor_matrix(1)
    deg = np.asarray(a.sum(1)).ravel()
    assert deg[0] == 3  # corner
    assert deg[g.n_cols + 1] == 8  # interior
    assert (a != a.T).nnz == 0


# ----------------------------------------------------------------- simulator
def test_simulator_deterministic():
    a = simulate_history(SMALL_GRID, SMALL_SIM).alerts
    b = simulate_history(SMALL_GRID, SMALL_SIM).alerts
    pd.testing.assert_frame_equal(a, b)


def test_simulator_outputs(small_ds):
    assert small_ds.truth.shape == (100, 60)
    assert len(small_ds.alerts) > 0
    assert set(small_ds.alerts.confidence.unique()) <= {"low", "high", "highest"}
    assert (small_ds.alerts.published_date > small_ds.alerts.alert_date).all()


# ----------------------------------------------------------------- loader
def test_gfw_loader_api_columns(tmp_path):
    csv = (
        "latitude,longitude,gfw_integrated_alerts__date,gfw_integrated_alerts__confidence\n"
        "-3.1,-60.0,2024-01-03,nominal\n"
        "-3.2,-60.1,2024-01-10,high\n"
        "-3.3,-60.2,2024-01-17,highest\n"
    )
    p = tmp_path / "gfw.csv"
    p.write_text(csv)
    df = load_gfw_csv(p)
    assert list(df.confidence) == ["low", "high", "highest"]
    assert (df["count"] == 1).all()
    assert (df.published_date - df.alert_date).dt.days.eq(7).all()


def test_gfw_loader_generic_and_counts():
    raw = pd.read_csv(io.StringIO("lat,lon,date,conf,count\n34.0,73.4,2024-02-01,3,5\n34.1,73.5,bad,2,1\n"))
    df = standardise_alerts(raw)
    assert len(df) == 1 and df.confidence[0] == "high" and df["count"][0] == 5


def test_gfw_loader_missing_columns():
    with pytest.raises(ValueError):
        standardise_alerts(pd.DataFrame({"x": [1], "y": [2]}))


# ----------------------------------------------------------------- fuzzy
def test_fuzzy_range_and_monotone():
    levels = np.array([0.0, 0.6, 1.0])
    for sup in [0, 3, 30]:
        r = fuzzy.reliability(levels, np.full(3, sup))
        assert ((r >= 0) & (r <= 1)).all()
        assert np.all(np.diff(r) > 0)  # more confidence -> more reliable
    iso = fuzzy.reliability(np.array([0.6]), np.array([0]))
    clu = fuzzy.reliability(np.array([0.6]), np.array([30]))
    assert clu > iso
    assert fuzzy.reliability(np.array([1.0]), np.array([30]), 0.0) < clu  # outside forest


def test_fuzzy_corner_rules():
    assert fuzzy.reliability(np.array([1.0]), np.array([50]))[0] == pytest.approx(1.0)
    assert fuzzy.reliability(np.array([0.0]), np.array([0]))[0] == pytest.approx(0.10)


# ----------------------------------------------------------------- preprocess
def test_no_lookahead(small_ds):
    week = 30
    obs = observations_at(small_ds.alerts, week, small_ds.start, small_ds.grid.n_cells, small_ds.forest_frac)
    assert obs.H.shape[1] == week
    decision = small_ds.start + pd.Timedelta(days=7 * week)
    vis = small_ds.alerts[(small_ds.alerts.published_date < decision) & (small_ds.alerts.week < week)]
    assert obs.raw_all.sum() == pytest.approx(vis["count"].sum())


def test_completeness_curve():
    c = completeness(np.arange(4), (2, 14))
    assert np.all(np.diff(c) >= 0) and c[0] < 0.6 and c[-1] == pytest.approx(1.0)


# ----------------------------------------------------------------- HMM
def _synthetic_hmm_data(seed=0, N=150, T=80):
    rng = np.random.default_rng(seed)
    A = np.array([[0.95, 0.04, 0.01], [0.2, 0.6, 0.2], [0.05, 0.1, 0.85]])
    s = np.zeros((N, T), dtype=int)
    for t in range(1, T):
        u = rng.random(N)
        cum = A[s[:, t - 1]].cumsum(1)
        s[:, t] = (u[:, None] > cum).sum(1)
    rate = np.array([0.0, 1.5, 6.0])
    H = rng.poisson(rate[s]).astype(float)
    L = rng.poisson(rate[s] * 0.3 + 0.05).astype(float)
    return Observations(H, L, H, H + L), s


def test_hmm_em_monotone_and_recovers_states():
    obs, s = _synthetic_hmm_data()
    g = Grid.from_config(GridConfig(n_rows=10, n_cols=15))
    hmm = AlertHMM(ModelConfig(use_neighbors=False, use_history=False), neighbour_weights(g)).fit(obs)
    ll = np.array(hmm.loglik_trace)
    assert np.all(np.diff(ll) > -1e-6 * np.abs(ll[:-1]))
    post = hmm.filter(obs)
    acc = (post.argmax(2) == 0) == (s == 0)
    assert acc.mean() > 0.9  # dormant vs non-dormant
    assert hmm.mu[0] < hmm.mu[1] < hmm.mu[2]


def test_hmm_beliefs_are_distributions(small_ds):
    m = AlertGSG(small_ds).fit(40)
    p = m.predict(50)
    assert np.allclose(p.p_next.sum(1), 1.0)
    assert np.allclose(m.hmm.A.sum(2), 1.0)
    assert ((p.uncertainty >= 0) & (p.uncertainty <= 1 + 1e-9)).all()


# ----------------------------------------------------------------- planner
def test_minimax_lp_matches_closed_form():
    rng = np.random.default_rng(1)
    R = rng.gamma(1.0, 2.0, 80)
    rho, K = 0.5, 6
    res = minimax_coverage(R, K, rho)
    x, v = res.x, res.attacker_value
    assert x.sum() == pytest.approx(K, abs=1e-6)
    assert ((x >= -1e-9) & (x <= 1 + 1e-9)).all()
    # closed form for zero-sum with P = rho R: x_i = max(0, (1 - v/R_i)/(1+rho))
    expected = np.clip((1 - v / R) / (1 + rho), 0, 1)
    assert np.allclose(x, expected, atol=1e-5)
    ua = (1 - x) * R - x * rho * R
    assert ua.max() == pytest.approx(v, rel=1e-6)


def test_sse_multiple_lps_feasible():
    rng = np.random.default_rng(2)
    R = rng.gamma(1.0, 2.0, 30)
    D = R * rng.uniform(0.5, 2.0, 30)
    res = sse_multiple_lps(R, D, 4, 0.5, top_m=30)
    ua = (1 - res.x) * R - res.x * 0.5 * R
    assert ua[res.target] >= ua.max() - 1e-6  # target is a best response
    assert res.x.sum() <= 4 + 1e-6


def test_sample_patrol_marginals():
    x = np.array([1.0, 0.5, 0.5, 0.25, 0.75, 0.0, 1.0])
    rng = np.random.default_rng(0)
    counts = np.zeros_like(x)
    n = 4000
    for _ in range(n):
        cells = sample_patrol(x, rng)
        assert len(cells) == 4
        counts[cells] += 1
    assert np.allclose(counts / n, x, atol=0.03)
