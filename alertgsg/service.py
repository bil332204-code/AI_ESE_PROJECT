"""Scenario service behind the web API.

A *scenario* is one study region + alert stream: two simulated worlds (easy
and realistic) and, when the CSV is present, real GFW alerts for Hazara /
Diamer. For every decision week after the training period it precomputes the
HMM risk map, the ALERT-GSG coverage and sampled patrol, the baselines'
patrols and how many future alerts each would have covered. Results are
cached on disk (outputs/cache) so the dashboard is instant after the first
start.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import STATE_NAMES
from .config import ExperimentConfig, scenario_config
from .evaluation import reachable_mask, travel_model
from .gfw_loader import load_gfw_csv
from .grid import Grid
from .pipeline import AlertGSG, Dataset, dataset_from_gfw, dataset_from_sim
from .policies import POLICIES, Context
from .regions import get_region
from .routing import plan_routes
from .simulator import simulate_history
from .stackelberg import coverage_lp, sample_patrol

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "outputs" / "cache"
DATA_DIR = ROOT / "data" / "raw"
CACHE_VERSION = 4
BASELINE_NAMES = ["Recent alerts (4 wk)", "Hotspot (all history)", "Static Stackelberg", "Random"]


@dataclass
class ScenarioSpec:
    id: str
    name: str
    kind: str  # "simulated" | "real" (GFW alerts) | "hansen" (annual real forest loss)
    description: str
    scenario: str = "easy"
    seed: int = 7
    csv: Path | None = None
    region: str | None = None
    K: int = 6

    @property
    def available(self) -> bool:
        if self.kind == "hansen":
            from .hansen import available

            return available(self.region)
        return self.kind == "simulated" or (self.csv is not None and self.csv.exists())


def scenario_specs() -> dict[str, ScenarioSpec]:
    specs = [
        ScenarioSpec(
            "sim-realistic",
            "Galiyat (simulated): realistic",
            "simulated",
            "Synthetic forest placed on Galiyat. Hit-and-run offenders, recurring false alarms, 5-25 day publication lag. Ground truth known.",
            scenario="realistic",
        ),
        ScenarioSpec(
            "sim-easy",
            "Galiyat (simulated): easy",
            "simulated",
            "Synthetic forest placed on Galiyat. Settled offender groups and clean alerts. Ground truth known.",
            scenario="easy",
        ),
    ]
    from .hansen import REGION_SETTINGS

    for key in ("hazara", "diamer"):
        r = get_region(key)
        specs.append(
            ScenarioSpec(
                f"hansen-{key}",
                f"{r.name.split(',')[0].split(' (')[0]} (real forest loss, yearly)",
                "hansen",
                f"Real annual forest loss 2001-2024 from Hansen/UMD Global Forest Change (30 m, CC BY 4.0), {r.name}. "
                "Each year is planned using only earlier years.",
                region=key,
                K=REGION_SETTINGS[key]["K"],
            )
        )
    for key in ("hazara", "diamer", "galiyat"):
        r = get_region(key)
        specs.append(
            ScenarioSpec(
                f"gfw-{key}",
                f"{r.name} (real GFW alerts)",
                "real",
                f"Real DIST-ALERT satellite alerts from Global Forest Watch. {r.note}",
                csv=DATA_DIR / f"{key}_dist.csv",
                region=key,
                K=20,
            )
        )
    return {s.id: s for s in specs}


# --------------------------------------------------------------------------- scenario
@dataclass
class Scenario:
    spec: ScenarioSpec
    cfg: ExperimentConfig
    ds: Dataset
    model: AlertGSG
    allowed: np.ndarray
    posts: np.ndarray
    weeks: list[int]  # decision weeks
    risk: np.ndarray  # (N, W)
    p_state: np.ndarray  # (N, W, S)
    uncertainty: np.ndarray  # (N, W)
    coverage: np.ndarray  # (N, W) ours
    coverage_rand: np.ndarray  # (N, W) randomised Stackelberg variant
    patrols: dict[str, list[list[int]]]  # policy -> per-week cells
    future_H: np.ndarray  # (N, T) high-confidence pixels per week (scoring)
    extras: dict = field(default_factory=dict)

    @property
    def grid(self) -> Grid:
        return self.ds.grid

    def widx(self, week: int) -> int:
        if week not in self._wpos:
            raise KeyError(f"week {week} is not a decision week ({self.weeks[0]}-{self.weeks[-1]})")
        return self._wpos[week]

    def __post_init__(self):
        self._wpos = {w: i for i, w in enumerate(self.weeks)}


def _build_dataset(spec: ScenarioSpec, cfg: ExperimentConfig) -> Dataset:
    if spec.kind == "simulated":
        sim_cfg = cfg.sim.__class__(**{**cfg.sim.__dict__, "seed": spec.seed})
        return dataset_from_sim(simulate_history(cfg.grid, sim_cfg), name=spec.id)
    region = get_region(spec.region)
    grid = Grid.from_bbox(*region.bbox, cell_km=1.0)
    return dataset_from_gfw(load_gfw_csv(spec.csv), grid, name=spec.id)


def build_scenario(spec: ScenarioSpec, use_cache: bool = True) -> Scenario:
    if spec.kind == "hansen":
        from .hansen import hansen_config, hansen_dataset

        cfg = hansen_config(spec.region, spec.K)
        ds = hansen_dataset(spec.region)
    else:
        cfg = scenario_config(spec.scenario) if spec.kind == "simulated" else ExperimentConfig()
        cfg.planner.budget_k = spec.K
        ds = _build_dataset(spec, cfg)
    model = AlertGSG(ds, cfg.model, cfg.planner).fit(cfg.train_weeks)
    if spec.kind == "simulated":
        allowed, posts = reachable_mask(ds, train_weeks=cfg.train_weeks)
    else:
        tm = travel_model(ds, train_weeks=cfg.train_weeks)
        posts = tm.posts
        allowed = np.ones(ds.grid.n_cells, dtype=bool)
    future_H = ds.full_observations().raw_H
    weeks = list(range(cfg.train_weeks, ds.n_weeks))

    cache = CACHE_DIR / f"{spec.id}_v{CACHE_VERSION}.npz"
    src = spec.csv
    if spec.kind == "hansen":
        from .hansen import csv_path

        src = csv_path(spec.region)
    stamp = src.stat().st_mtime if src is not None and src.exists() else 0
    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=False)
        if float(z["stamp"]) == float(stamp):
            patrols = json.loads(str(z["patrols"]))
            return Scenario(spec, cfg, ds, model, allowed, posts, weeks, z["risk"], z["p_state"], z["unc"], z["cov"], z["cov_r"], patrols, future_H)

    N, W = ds.grid.n_cells, len(weeks)
    risk = np.zeros((N, W), dtype=np.float32)
    p_state = np.zeros((N, W, model.hmm.S), dtype=np.float32)
    unc = np.zeros((N, W), dtype=np.float32)
    cov = np.zeros((N, W), dtype=np.float32)
    cov_r = np.zeros((N, W), dtype=np.float32)
    patrols: dict[str, list[list[int]]] = {p: [] for p in ["ALERT-GSG", "ALERT-GSG randomised", *BASELINE_NAMES]}
    rng = np.random.default_rng(spec.seed)
    for j, w in enumerate(weeks):
        pred = model.predict(w)
        obs = model.observations(w)
        risk[:, j] = pred.risk
        p_state[:, j] = pred.p_next
        unc[:, j] = pred.uncertainty
        ctx = Context(w, obs, pred, model.hmm, spec.K, allowed, rng, cfg.planner.penalty_ratio, cfg.planner.strategic_weight, recent_weeks=cfg.recent_window)
        x, _ = POLICIES["ALERT-GSG"](ctx)
        cov[:, j] = x
        patrols["ALERT-GSG"].append(sample_patrol(x, rng).tolist())
        xr, _ = POLICIES["ALERT-GSG randomised"](ctx)
        cov_r[:, j] = xr
        patrols["ALERT-GSG randomised"].append(sample_patrol(xr, rng).tolist())
        for b in BASELINE_NAMES:
            xb, _ = POLICIES[b](ctx)
            patrols[b].append(sample_patrol(xb, rng).tolist())
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, risk=risk, p_state=p_state, unc=unc, cov=cov, cov_r=cov_r, patrols=json.dumps(patrols), stamp=stamp)
    return Scenario(spec, cfg, ds, model, allowed, posts, weeks, risk, p_state, unc, cov, cov_r, patrols, future_H)


@lru_cache(maxsize=8)
def get_scenario(sid: str) -> Scenario:
    specs = scenario_specs()
    if sid not in specs:
        raise KeyError(f"unknown scenario {sid}")
    if not specs[sid].available:
        raise FileNotFoundError(f"data for {sid} not found: {specs[sid].csv}")
    return build_scenario(specs[sid])


# --------------------------------------------------------------------------- views
def labels(sc: Scenario) -> list[str]:
    """Period labels: ISO dates for weekly data, years for annual data."""
    if sc.ds.extra.get("period_labels"):
        return list(sc.ds.extra["period_labels"])
    return [d.strftime("%Y-%m-%d") for d in sc.ds.week_dates()]


def unit(sc: Scenario) -> str:
    return sc.ds.extra.get("period_unit", "week")


def _r(x, n=4):
    return float(round(float(x), n))


def scenario_meta(sc: Scenario) -> dict:
    g = sc.grid
    s, w, n, e = g.bounds
    lat, lon = g.centroid(np.arange(g.n_cells))
    dates = labels(sc)
    info = sc.ds.cell_info
    meta = {
        "id": sc.spec.id,
        "name": sc.spec.name,
        "kind": sc.spec.kind,
        "description": sc.spec.description,
        "grid": {"lat0": g.lat0, "lon0": g.lon0, "dlat": g.dlat, "dlon": g.dlon, "n_rows": g.n_rows, "n_cols": g.n_cols, "cell_km": g.cell_km},
        "bounds": [[s, w], [n, e]],
        "center": [float((s + n) / 2), float((w + e) / 2)],
        "dates": dates,
        "train_weeks": sc.cfg.train_weeks,
        "decision_weeks": [sc.weeks[0], sc.weeks[-1]],
        "K": sc.spec.K,
        "posts": [{"cell": int(p), "lat": float(lat[p]), "lon": float(lon[p])} for p in sc.posts],
        "posts_assumed": bool(sc.ds.extra.get("posts_assumed", False)),
        "baselines": BASELINE_NAMES,
        "period_unit": unit(sc),
        "display_names": {"Recent alerts (4 wk)": "Recent loss (last 2 yrs)", "Hotspot (all history)": "Hotspot (all past loss)"} if sc.spec.kind == "hansen" else {},
        "routes_available": sc.spec.kind != "hansen",
        "states": list(STATE_NAMES),
        "has_truth": sc.ds.truth is not None,
        "model": sc.model.hmm.summary(),
        "n_alert_rows": int(len(sc.ds.alerts)),
    }
    if info is not None:
        meta["forest_cells"] = np.flatnonzero(info["forest"].to_numpy()).tolist()
        meta["road_cells"] = np.flatnonzero(info["road"].to_numpy()).tolist() if "road" in info else []
    return meta


def _alert_points(df: pd.DataFrame, week: int, cell_of_interest: int | None = None) -> list[dict]:
    out = []
    for r in df.itertuples(index=False):
        out.append(
            {
                "lat": _r(r.latitude, 5),
                "lon": _r(r.longitude, 5),
                "conf": r.confidence,
                "age": int(week - 1 - r.week),
                "n": float(getattr(r, "count", 1.0)),
            }
        )
    return out


PLANS = {"topk": "ALERT-GSG", "randomised": "ALERT-GSG randomised"}


def week_view(sc: Scenario, week: int, baseline: str = "Recent alerts (4 wk)", window: int = 4, plan: str = "topk") -> dict:
    j = sc.widx(week)
    ours_name = PLANS[plan]
    covm = sc.coverage if plan == "topk" else sc.coverage_rand
    a = sc.ds.alerts
    decision = sc.ds.start + pd.Timedelta(days=7 * week)
    vis = a[(a["published_date"] < decision) & (a["week"] < week) & (a["week"] >= week - window)]
    fut = a[a["week"] == week]
    fut_hi = fut[fut["confidence"].isin(["high", "highest"])]
    y = sc.future_H[:, week]

    def score(policy: str) -> dict:
        cells = sc.patrols[policy][j]
        caught = float(y[cells].sum())
        cum_c = float(sum(sc.future_H[sc.patrols[policy][i], w].sum() for i, w in enumerate(sc.weeks[: j + 1])))
        return {"name": policy, "cells": cells, "caught": caught, "cum_caught": cum_c}

    cum_total = float(sum(sc.future_H[:, w].sum() for w in sc.weeks[: j + 1]))
    risk = sc.risk[:, j]
    keep = np.flatnonzero((risk > max(1e-3, 0.01 * float(risk.max()))) | (covm[:, j] > 0))
    view = {
        "week": week,
        "date": labels(sc)[week],
        "alerts": _alert_points(vis, week),
        "future_alerts": [{"lat": _r(r.latitude, 5), "lon": _r(r.longitude, 5)} for r in fut_hi.itertuples(index=False)],
        "future_total": float(y.sum()),
        "cum_total": cum_total,
        "cells": [
            [int(c), _r(risk[c], 3), _r(sc.uncertainty[c, j], 3), _r(sc.p_state[c, j, 1:].sum(), 3), _r(covm[c, j], 3)]
            for c in keep
        ],
        "cells_fields": ["cell", "risk", "uncertainty", "p_activity", "coverage"],
        "max_risk": _r(sc.risk.max(), 3),
        "plan": plan,
        "ours": score(ours_name),
        "baseline": score(baseline),
    }
    if sc.ds.truth is not None:
        t = sc.ds.truth[:, week]
        view["truth"] = [[int(c), int(t[c])] for c in np.flatnonzero(t)]
    return view


def explain_cell(sc: Scenario, cell: int, week: int, plan: str = "topk") -> dict:
    """Plain-language reason why a cell is (or is not) in this week's plan."""
    j = sc.widx(week)
    ours_name = PLANS[plan]
    covm = sc.coverage if plan == "topk" else sc.coverage_rand
    g = sc.grid
    obs = sc.model.observations(week)
    pred = sc.model.predict(week)
    p = sc.p_state[cell, j]
    x = float(covm[cell, j])
    risk = float(sc.risk[cell, j])
    rank = int((sc.risk[:, j] > risk).sum()) + 1
    selected = cell in sc.patrols[ours_name][j]
    lat, lon = g.centroid(cell)
    r, c = g.rc(cell)
    hist = []
    for w in range(max(0, week - 8), week):
        hist.append({"week": w, "date": labels(sc)[w], "high": float(obs.raw_H[cell, w]), "all": float(obs.raw_all[cell, w]), "reliable_mass": _r(obs.H[cell, w] + obs.L[cell, w], 2)})
    recent_hi = float(obs.raw_H[cell, -2:].sum())
    recent_all = float(obs.raw_all[cell, -4:].sum())
    rel = (obs.H[cell, -4:].sum() + obs.L[cell, -4:].sum()) / recent_all if recent_all else None
    nbr = float(pred.nbr_signal[cell])
    nb_level = ["none", "some", "high"][min(2, int(pred.u_next[cell]) // sc.model.hmm.n_hist)] if sc.model.hmm.cfg.use_neighbors else "n/a"
    state = STATE_NAMES[int(np.argmax(p))]
    unc = float(sc.uncertainty[cell, j])
    unc_word = "low" if unc < 0.35 else ("moderate" if unc < 0.7 else "high")

    reasons = []
    u = unit(sc)
    what = "forest-loss pixel(s)" if sc.spec.kind == "hansen" else "high-confidence alert pixel(s)"
    if recent_hi > 0:
        reasons.append(f"{recent_hi:.0f} {what} in the last 2 {u}s")
    elif recent_all > 0 and sc.spec.kind == "hansen":
        reasons.append(f"{recent_all:.0f} forest-loss pixel(s) in the last 4 years")
    elif recent_all > 0:
        reasons.append(f"{recent_all:.0f} alert pixel(s) in the last 4 {u}s, mostly low confidence")
    else:
        reasons.append(f"no {'recorded loss' if sc.spec.kind == 'hansen' else 'alerts'} in this cell in the last 4 {u}s")
    if rel is not None:
        reasons.append(f"average alert reliability {rel:.2f} (fuzzy model)")
    if nb_level in ("some", "high"):
        reasons.append(f"{nb_level} alert activity in neighbouring cells, so offenders displaced from nearby may move here")
    if pred.recent_history[cell]:
        reasons.append(f"this cell had {'loss' if sc.spec.kind == 'hansen' else 'alerts'} earlier in the last {sc.cfg.model.history_window} {u}s")

    if selected and plan == "topk":
        head = f"Selected for patrol this {u}: one of the {sc.spec.K} highest-risk reachable cells."
    elif selected:
        head = f"Selected for patrol this {u} (coverage probability {x:.0%})."
    elif x > 0:
        head = f"In the randomised plan with probability {x:.0%}, but not drawn this {u}."
    else:
        head = f"Not in this {u}'s patrol plan."
    why_random = (
        "Coverage is randomised on purpose (Stackelberg strategy): offenders who watch the rangers cannot predict which cells are patrolled."
        if 0 < x < 1
        else None
    )
    text = (
        f"{head} The model believes this cell is most likely {state} ({p.max():.0%}); risk rank {rank} of {g.n_cells}. "
        + "Evidence: " + "; ".join(reasons) + f". Uncertainty is {unc_word}."
    )
    out = {
        "cell": cell,
        "row": int(r),
        "col": int(c),
        "lat": float(lat),
        "lon": float(lon),
        "week": week,
        "selected": selected,
        "coverage": x,
        "risk": risk,
        "rank": rank,
        "state_probs": {STATE_NAMES[i]: float(p[i]) for i in range(len(p))},
        "most_likely_state": state,
        "uncertainty": unc,
        "neighbour_level": nb_level,
        "neighbour_mass": nbr,
        "history": hist,
        "reasons": reasons,
        "why_random": why_random,
        "text": text,
    }
    if sc.ds.truth is not None:
        out["true_logging_this_week"] = int(sc.ds.truth[cell, week])
    return out


def routes_view(sc: Scenario, week: int, plan_mode: str = "topk") -> dict:
    j = sc.widx(week)
    tm = travel_model(sc.ds, train_weeks=sc.cfg.train_weeks)
    plan = plan_routes(tm, sc.patrols[PLANS[plan_mode]][j])
    lat, lon = sc.grid.centroid(np.arange(sc.grid.n_cells))
    pt = lambda c: {"cell": int(c), "lat": float(lat[c]), "lon": float(lon[c])}  # noqa: E731
    return {
        "week": week,
        "feasible": plan.feasible,
        "csp_nodes": plan.csp_nodes,
        "dropped": [pt(c) for c in plan.dropped],
        "total_hours": round(plan.total_hours, 2),
        "baseline_hours": round(plan.baseline_hours, 2),
        "teams": [
            {"post": pt(t.post), "days": [[pt(c) for c in d] for d in t.days], "hours": round(t.hours, 2), "baseline_hours": round(t.baseline_hours, 2)}
            for t in plan.teams
        ],
        "constraints": {"shift_hours": tm.cfg.shift_h, "days": tm.cfg.days, "walk_kmh": tm.cfg.speed_kmh, "drive_kmh": tm.cfg.drive_kmh, "dwell_hours": tm.cfg.dwell_h},
    }


def what_if_displacement(sc: Scenario, week: int, horizon: int = 4, n_sources: int = 5, radius: int = 3, seed: int = 0) -> dict:
    """'What if offenders move?': alerts that would appear in the currently
    most active cells over the next weeks are moved to nearby cells, as if
    those groups displaced. ALERT-GSG and the recent-alerts baseline then
    re-plan week by week on the perturbed stream."""
    rng = np.random.default_rng(seed + week)
    g = sc.grid
    j = sc.widx(week)
    obs = sc.model.observations(week)
    recent = obs.raw_H[:, -2:].sum(1)
    sources = [int(c) for c in np.argsort(-recent)[:n_sources] if recent[c] > 0]
    if not sources:
        return {"week": week, "moves": [], "weeks": [], "message": f"No active cells to displace this {unit(sc)}."}
    forest = sc.ds.forest_frac if sc.ds.forest_frac is not None else np.ones(g.n_cells)
    moves = {}
    for s in sources:
        ring = [c for c in g.cells_within(s, radius) if g.distance_km(s, c) >= 2 and forest[c] > 0 and c not in sources]
        moves[s] = int(rng.choice(ring)) if ring else s

    a = sc.ds.alerts.copy()
    lat, lon = g.centroid(np.arange(g.n_cells))
    m = a["cell"].isin(list(moves)) & (a["week"] >= week) & (a["week"] < week + horizon)
    for s, d in moves.items():
        rows = m & (a["cell"] == s)
        a.loc[rows, "latitude"] += float(lat[d] - lat[s])
        a.loc[rows, "longitude"] += float(lon[d] - lon[s])
        a.loc[rows, "cell"] = d
    ds2 = Dataset(sc.ds.name + "-whatif", g, a, sc.ds.start, sc.ds.n_weeks, sc.ds.forest_frac, None, sc.ds.cell_info, dict(sc.ds.extra))
    model2 = AlertGSG(ds2, sc.cfg.model, sc.cfg.planner)
    model2.hmm = sc.model.hmm
    y2 = ds2.full_observations().raw_H
    dest = np.zeros(g.n_cells, dtype=bool)
    dest[list(moves.values())] = True

    out_weeks = []
    tot = {"ours": 0.0, "baseline": 0.0, "displaced": 0.0}
    for w in range(week + 1, min(week + 1 + horizon, sc.ds.n_weeks)):
        o2 = model2.observations(w)
        p2 = model2.predict(w)
        ctx = Context(w, o2, p2, sc.model.hmm, sc.spec.K, sc.allowed, rng, sc.cfg.planner.penalty_ratio, sc.cfg.planner.strategic_weight, recent_weeks=sc.cfg.recent_window)
        x, _ = POLICIES["ALERT-GSG"](ctx)
        xb, _ = POLICIES["Recent alerts (4 wk)"](ctx)
        ours = sample_patrol(x, rng)
        base = np.flatnonzero(xb > 0.5)
        yd = np.where(dest, y2[:, w], 0.0)
        tot["ours"] += float(yd[ours].sum())
        tot["baseline"] += float(yd[base].sum())
        tot["displaced"] += float(yd.sum())
        out_weeks.append(
            {
                "week": w,
                "date": labels(sc)[w],
                "ours": ours.tolist(),
                "baseline": base.tolist(),
                "displaced_alerts": float(yd.sum()),
                "ours_caught": float(yd[ours].sum()),
                "baseline_caught": float(yd[base].sum()),
                "risk_top": [[int(c), _r(p2.risk[c], 3)] for c in np.argsort(-p2.risk)[:40]],
            }
        )
    return {
        "week": week,
        "unit": unit(sc),
        "moves": [{"from": int(s), "to": int(d), "from_ll": [float(lat[s]), float(lon[s])], "to_ll": [float(lat[d]), float(lon[d])]} for s, d in moves.items()],
        "weeks": out_weeks,
        "totals": tot,
    }


def method_payload() -> dict:
    from dataclasses import asdict

    from . import fuzzy
    from .routing import RouteConfig

    easy, real = scenario_config("easy"), scenario_config("realistic")
    return {
        "fuzzy_rules": fuzzy.explain_rules(),
        "planner": asdict(real.planner),
        "model": {k: v for k, v in asdict(real.model).items() if k != "seed"},
        "routing": asdict(RouteConfig()),
        "scenarios": {
            "easy": {k: asdict(easy.sim)[k] for k in ("n_groups", "mobile_frac", "fa_hotspots", "false_alarm_rate", "pub_lag_days")},
            "realistic": {k: asdict(real.sim)[k] for k in ("n_groups", "mobile_frac", "fa_hotspots", "false_alarm_rate", "pub_lag_days")},
        },
        "train_weeks": real.train_weeks,
    }


def results_payload() -> dict:
    res_dir = ROOT / "outputs" / "results"
    out = {}
    for p in sorted(res_dir.glob("*.json")):
        out[p.stem] = json.loads(p.read_text())
    figs = sorted(p.name for p in (ROOT / "outputs" / "figures").glob("*.png")) if (ROOT / "outputs" / "figures").exists() else []
    out["figures"] = figs
    return out
