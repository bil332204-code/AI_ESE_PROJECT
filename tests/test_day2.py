"""Tests for routing (CSP + GA), the mixed Stackelberg LP, the delay-aware
emission model, evaluation helpers, the GFW download script and the API."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from alertgsg.config import GridConfig, ModelConfig, SimConfig, scenario_config  # noqa: E402
from alertgsg.evaluation import expected_delay, paired_bootstrap, run_closed_loop, run_replay  # noqa: E402
from alertgsg.grid import Grid  # noqa: E402
from alertgsg.hmm import AlertHMM, neighbour_weights  # noqa: E402
from alertgsg.pipeline import dataset_from_sim  # noqa: E402
from alertgsg.routing import RouteConfig, TravelModel, ga_route, plan_routes, solve_assignment  # noqa: E402
from alertgsg.simulator import simulate_history  # noqa: E402
from alertgsg.stackelberg import coverage_lp  # noqa: E402


# ----------------------------------------------------------------- routing
@pytest.fixture
def travel():
    g = Grid.from_config(GridConfig(n_rows=20, n_cols=20))
    posts = np.array([g.n_cols * 2 + 2, g.n_cols * 17 + 17])
    return g, TravelModel(g, posts, None, RouteConfig(ga_gens=30))


def test_reachability_and_csp(travel):
    g, tm = travel
    near_a = g.n_cols * 3 + 3
    near_b = g.n_cols * 16 + 16
    assign, unreachable, _ = solve_assignment(tm, [near_a, near_b])
    assert unreachable == []
    assert assign[near_a] == 0 and assign[near_b] == 1  # each goes to its close post
    # A far corner (~12 km from both posts on foot) is unreachable in one shift.
    far = g.n_cols * 0 + 19
    _, unreachable, _ = solve_assignment(tm, [far])
    assert unreachable == [far]


def test_csp_respects_weekly_capacity(travel):
    g, tm = travel
    tm.cfg.days = 1
    cells = [g.n_cols * 2 + c for c in range(5, 9)] + [g.n_cols * 6 + 2, g.n_cols * 2 + 6 + g.n_cols * 4]
    assign, _, _ = solve_assignment(tm, cells)
    if assign is not None:
        for t in range(len(tm.posts)):
            mine = [c for c, tt in assign.items() if tt == t]
            assert tm.team_feasible(int(tm.posts[t]), mine)


def test_ga_not_worse_than_nearest_neighbour(travel):
    g, tm = travel
    rng = np.random.default_rng(0)
    cells = [int(c) for c in rng.choice(np.flatnonzero(tm.reachable_mask()), 8, replace=False)]
    post = int(tm.posts[0])
    nn = tm.split_days(post, tm.nearest_neighbour_order(post, cells))[1]
    order, h = ga_route(tm, post, cells, rng)
    assert sorted(order) == sorted(cells)
    assert h <= nn + 1e-9


def test_plan_routes_shape(travel):
    g, tm = travel
    plan = plan_routes(tm, [g.n_cols * 3 + 3, g.n_cols * 4 + 2, g.n_cols * 16 + 15])
    assert plan.feasible
    visited = sorted(c for t in plan.teams for d in t.days for c in d)
    assert visited == sorted([g.n_cols * 3 + 3, g.n_cols * 4 + 2, g.n_cols * 16 + 15])
    for t in plan.teams:
        assert len(t.days) <= tm.cfg.days


def test_roads_make_travel_faster():
    g = Grid.from_config(GridConfig(n_rows=10, n_cols=10))
    road = np.zeros(g.n_cells)
    walk = TravelModel(g, np.array([0]), None, RouteConfig())
    drive = TravelModel(g, np.array([0]), None, RouteConfig(), road_dist_km=road)
    assert drive.hours(0, 99) < walk.hours(0, 99)


# ----------------------------------------------------------------- LP
def test_mixed_lp_interpolates_greedy_and_minimax():
    rng = np.random.default_rng(3)
    R = rng.gamma(1.0, 2.0, 60)
    K = 5
    greedy = coverage_lp(R, K, 0.5, strategic_weight=0.0)
    top = np.argsort(-R)[:K]
    assert np.allclose(greedy.x[top], 1.0, atol=1e-6) and greedy.x.sum() == pytest.approx(K)
    mm = coverage_lp(R, K, 0.5, strategic_weight=None)
    mid = coverage_lp(R, K, 0.5, strategic_weight=3.0)
    # attacker's best response value: greedy >= mixed >= minimax
    assert greedy.attacker_value >= mid.attacker_value - 1e-9 >= mm.attacker_value - 2e-9


def test_lp_respects_reachability():
    R = np.array([10.0, 9.0, 1.0, 1.0, 0.5])
    allowed = np.array([False, True, True, True, True])
    res = coverage_lp(R, 2, 0.5, None, allowed)
    assert res.x[0] == 0.0
    assert res.attacker_value == pytest.approx(10.0)  # unreachable cell stays the best target


# ----------------------------------------------------------------- delay-aware emission
def test_publication_mixture_emission():
    g = Grid.from_config(GridConfig(n_rows=2, n_cols=2))
    hmm = AlertHMM(ModelConfig(), neighbour_weights(g))
    hmm._init_params()
    Hb = np.array([[0, 3]])
    Lb = np.array([[0, 0]])
    full = hmm._log_emissions(Hb, Lb, np.array([1.0, 1.0]))
    part = hmm._log_emissions(Hb, Lb, np.array([0.3, 0.3]))
    # visible alert: state likelihood ratios unchanged (constant shift log c)
    assert np.allclose(np.diff(part[0, 1]), np.diff(full[0, 1]))
    # empty week: evidence becomes weaker (ratios shrink towards 1)
    assert np.ptp(part[0, 0]) < np.ptp(full[0, 0])


# ----------------------------------------------------------------- evaluation helpers
def test_expected_delay():
    assert expected_delay(np.ones(8)) == 0
    assert expected_delay(np.zeros(8)) == 8
    assert expected_delay(np.array([0.0, 1.0] + [0] * 6)) == 1


def test_paired_bootstrap_sign():
    a = np.full(50, 0.6) + np.random.default_rng(0).normal(0, 0.01, 50)
    b = np.full(50, 0.5)
    r = paired_bootstrap(a, b)
    assert r["mean_diff"] > 0 and r["ci95"][0] > 0


@pytest.fixture(scope="module")
def tiny_cfg():
    cfg = scenario_config("realistic")
    cfg.grid = GridConfig(n_rows=12, n_cols=12)
    cfg.sim = SimConfig(**{**cfg.sim.__dict__, "n_weeks": 40, "n_groups": 4, "fa_hotspots": 5})
    cfg.train_weeks = 20
    cfg.planner.budget_k = 3
    return cfg


def test_replay_runs_and_no_policy_exceeds_budget(tiny_cfg):
    ds = dataset_from_sim(simulate_history(tiny_cfg.grid, tiny_cfg.sim))
    res = run_replay(ds, tiny_cfg, keep_x=True)
    for p, x in res.coverage_x.items():
        assert np.all(x.sum(0) <= tiny_cfg.planner.budget_k + 1e-6), p
    assert {"coverage_mean", "precision_mean", "brier_skill", "response_delay_days"} <= set(res.summary.columns)
    assert (res.summary["coverage_mean"].between(0, 1)).all()


def test_closed_loop_runs(tiny_cfg):
    df = run_closed_loop(tiny_cfg, ["Random", "ALERT-GSG", "No patrol"], seed=5)
    assert df.loc["No patrol", "loss_in_patrolled_cells"] == 0
    assert df.loc["No patrol", "loss_reduction_vs_no_patrol"] == 0


def test_realistic_scenario_is_noisier():
    easy = simulate_history(GridConfig(), scenario_config("easy").sim)
    real = simulate_history(GridConfig(), scenario_config("realistic").sim)
    assert real.alerts.is_true_loss.mean() < easy.alerts.is_true_loss.mean()
    assert len(real.displacements) > len(easy.displacements)


# ----------------------------------------------------------------- download script (fake GFW API)
def test_download_script_with_fake_api(tmp_path, monkeypatch):
    import download_gfw as dg

    calls = []

    def fake_request(method, path, **kw):
        calls.append((method, path, kw.get("json_body")))
        if path.endswith("/fields"):
            return json.dumps({"data": [{"pixel_meaning": "umd_glad_dist_alerts__date"}, {"pixel_meaning": "umd_glad_dist_alerts__confidence"}, {"pixel_meaning": "umd_tree_cover_density_2000__percent"}]}).encode()
        body = kw["json_body"]
        assert "geometry" in body and body["geometry"]["type"] == "Polygon"
        assert "umd_glad_dist_alerts__date >=" in body["sql"]
        rows = "latitude,longitude,umd_glad_dist_alerts__date,umd_glad_dist_alerts__confidence,umd_tree_cover_density_2000__percent\n"
        rows += "34.0501,73.4001,2023-02-01,high,80\n34.0502,73.4002,2023-02-01,high,80\n34.06,73.41,2023-02-08,low,20\n"
        return rows.encode()

    monkeypatch.setattr(dg, "_request", fake_request)
    monkeypatch.setenv("GFW_API_KEY", "dummy")
    out = tmp_path / "galiyat.csv"
    args = dg.argparse.Namespace(region="galiyat", dataset="dist", start="2023-01-01", end="2023-04-01", months=3, tree_cover=True, pause=0, out=str(out))
    dg.cmd_download(args)
    df = pd.read_csv(out)
    assert set(df.columns) == {"latitude", "longitude", "alert_date", "confidence", "tree_cover", "count"}
    data_posts = [c for c in calls if c[0] == "POST" and "SELECT latitude, longitude, umd_glad_dist_alerts__date, umd_glad_dist_alerts__confidence" in c[2]["sql"]]
    assert df["count"].sum() == 3 * len(data_posts)
    assert len([c for c in calls if c[0] == "POST"]) == len(data_posts) + 1  # one key probe first
    assert (df.groupby(["latitude", "longitude", "alert_date"])["count"].sum() >= 1).all()


def test_download_script_auth_error_does_not_split(tmp_path, monkeypatch):
    import download_gfw as dg

    posts = []

    def fake_request(method, path, **kw):
        if path.endswith("/fields"):
            return json.dumps({"data": [{"pixel_meaning": "umd_glad_dist_alerts__date"}]}).encode()
        posts.append(path)
        raise dg.AuthError("HTTP 403 missing valid API key")

    monkeypatch.setattr(dg, "_request", fake_request)
    monkeypatch.setenv("GFW_API_KEY", '  "dummy-key" ')
    assert dg._api_key(dg.argparse.Namespace()) == "dummy-key"
    args = dg.argparse.Namespace(region="galiyat", dataset="dist", start="2024-01-01", end="2024-04-01", months=3, tree_cover=False, pause=0, out=str(tmp_path / "x.csv"))
    with pytest.raises(SystemExit):
        dg.cmd_download(args)
    assert len(posts) == 1  # the key probe fails once; no pointless retries or splitting


# ----------------------------------------------------------------- API
def test_api_endpoints():
    from fastapi.testclient import TestClient

    from backend.app import app

    c = TestClient(app)
    assert c.get("/api/health").json()["status"] == "ok"
    ids = {s["id"]: s for s in c.get("/api/scenarios").json()}
    assert ids["sim-realistic"]["available"]
    meta = c.get("/api/scenario/sim-realistic").json()
    w = meta["decision_weeks"][0] + 10
    view = c.get(f"/api/scenario/sim-realistic/week/{w}").json()
    assert len(view["ours"]["cells"]) <= meta["K"]
    cell = view["ours"]["cells"][0]
    exp = c.get(f"/api/scenario/sim-realistic/cell/{cell}?week={w}").json()
    assert exp["selected"] and "text" in exp
    assert c.get(f"/api/scenario/sim-realistic/routes/{w}").status_code == 200
    assert c.post("/api/scenario/sim-realistic/whatif", json={"week": w}).status_code == 200
    assert c.get("/api/scenario/sim-realistic/week/3").status_code == 400
    assert c.get("/api/scenario/unknown").status_code == 404


def test_frontend_is_served():
    from fastapi.testclient import TestClient

    from backend.app import app

    c = TestClient(app)
    page = c.get("/")
    assert page.status_code == 200 and "ALERT-GSG" in page.text
    for path in ["/static/js/app.js", "/static/js/charts.js", "/static/css/style.css", "/static/vendor/leaflet/leaflet.js"]:
        assert c.get(path).status_code == 200, path
    m = c.get("/api/method").json()
    assert len(m["fuzzy_rules"]) == 9 and m["planner"]["budget_k"] == 6


# ----------------------------------------------------------------- real data (Hansen/UMD, annual)
def test_hansen_dataset_and_no_lookahead():
    from alertgsg.hansen import available, hansen_config, hansen_dataset
    from alertgsg.preprocess import observations_at

    if not available("galiyat"):
        pytest.skip("data/hansen/galiyat_cells.csv missing")
    ds = hansen_dataset("galiyat")
    cfg = hansen_config("galiyat")
    assert ds.extra["period_unit"] == "year" and ds.extra["years"][0] == 2001
    full = ds.full_observations().raw_H
    raw = pd.read_csv(ROOT / "data" / "hansen" / "galiyat_cells.csv")
    assert full.sum() == raw[[c for c in raw if c.startswith("loss_")]].to_numpy().sum()
    obs = observations_at(ds.alerts, 10, ds.start, ds.grid.n_cells, ds.forest_frac)
    assert obs.raw_H.shape[1] == 10 and obs.raw_H.sum() == full[:, :10].sum()  # only years before the decision
    res = run_replay(ds, cfg, ["ALERT-GSG", "Random"], allowed=np.ones(ds.grid.n_cells, dtype=bool))
    assert res.summary.loc["ALERT-GSG", "coverage_mean"] >= res.summary.loc["Random", "coverage_mean"]


def test_hansen_api_scenario():
    from fastapi.testclient import TestClient

    from alertgsg.hansen import available
    from backend.app import app

    if not available("diamer"):
        pytest.skip("data/hansen/diamer_cells.csv missing")
    c = TestClient(app)
    meta = c.get("/api/scenario/hansen-diamer").json()
    assert meta["period_unit"] == "year" and meta["dates"][0] == "2001" and not meta["routes_available"]
    w = meta["decision_weeks"][0]
    view = c.get(f"/api/scenario/hansen-diamer/week/{w}").json()
    assert view["date"] == meta["dates"][w] and len(view["ours"]["cells"]) <= meta["K"]
    assert c.get(f"/api/scenario/hansen-diamer/routes/{w}").status_code == 400


def test_download_http_sends_exact_header_and_follows_307(monkeypatch):
    """The key header is sent with its documented name 'x-api-key', and the 307
    that /latest/ returns is followed with the same POST body and key."""
    import download_gfw as dg

    sent = []

    class FakeResp:
        def __init__(self, status, body=b"", location=None):
            self.status, self._body, self._loc = status, body, location

        def read(self):
            return self._body

        def getheader(self, name):
            return self._loc if name.lower() == "location" else None

    class FakeConn:
        def __init__(self, *a, **k):
            pass

        def request(self, method, target, body=None, headers=None):
            sent.append((method, target, body, dict(headers)))

        def getresponse(self):
            if len(sent) == 1:
                return FakeResp(307, location="/dataset/umd_glad_dist_alerts/v20261205/query/csv")
            return FakeResp(200, b"latitude,longitude\n1,2\n")

        def close(self):
            pass

    monkeypatch.setattr(dg, "_connection", lambda host, port, timeout: FakeConn())
    out = dg._request("POST", "/dataset/umd_glad_dist_alerts/latest/query/csv", key="k-123", json_body={"sql": "x"})
    assert out.startswith(b"latitude")
    assert len(sent) == 2
    for method, _target, body, headers in sent:
        assert method == "POST" and json.loads(body) == {"sql": "x"}
        assert "x-api-key" in headers and headers["x-api-key"] == "k-123"  # exact lower-case name
    assert sent[1][1] == "/dataset/umd_glad_dist_alerts/v20261205/query/csv"
