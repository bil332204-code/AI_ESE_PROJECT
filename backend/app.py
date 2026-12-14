"""ALERT-GSG web API (FastAPI) + static frontend.

Run from the repository root:
    python -m uvicorn backend.app:app --port 8000
then open http://localhost:8000

API (JSON)
    GET  /api/health
    GET  /api/scenarios
    GET  /api/scenario/{sid}                      grid, dates, posts, model parameters
    GET  /api/scenario/{sid}/week/{week}          alerts, risk map, plans, scores
    GET  /api/scenario/{sid}/cell/{cell}?week=    plain-language explanation
    GET  /api/scenario/{sid}/routes/{week}        CSP-feasible, GA-optimised routes
    POST /api/scenario/{sid}/whatif               "what if offenders move?"
    GET  /api/method                              fuzzy rules and configuration
    GET  /api/results                             evaluation results + figure list
"""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alertgsg import __version__  # noqa: E402
from alertgsg import service  # noqa: E402

app = FastAPI(title="ALERT-GSG API", version=__version__, description="Satellite-alert-driven green security game patrol planner")
app.add_middleware(GZipMiddleware, minimum_size=1000)

FRONTEND = ROOT / "frontend"
FIGURES = ROOT / "outputs" / "figures"


def _scenario(sid: str) -> service.Scenario:
    try:
        return service.get_scenario(sid)
    except KeyError as e:
        raise HTTPException(404, str(e)) from None
    except FileNotFoundError as e:
        raise HTTPException(409, str(e)) from None


def _week_guard(sc: service.Scenario, week: int) -> None:
    if week not in sc._wpos:
        raise HTTPException(400, f"week must be a decision week between {sc.weeks[0]} and {sc.weeks[-1]}")


@app.get("/api/health")
def health():
    return {"status": "ok", "version": __version__}


@app.get("/api/scenarios")
def scenarios():
    return [
        {"id": s.id, "name": s.name, "kind": s.kind, "description": s.description, "available": s.available}
        for s in service.scenario_specs().values()
    ]


@app.get("/api/scenario/{sid}")
def scenario(sid: str):
    return service.scenario_meta(_scenario(sid))


@app.get("/api/scenario/{sid}/week/{week}")
def week(sid: str, week: int, baseline: str = Query("Recent alerts (4 wk)"), plan: str = Query("topk")):
    sc = _scenario(sid)
    _week_guard(sc, week)
    if baseline not in service.BASELINE_NAMES:
        raise HTTPException(400, f"baseline must be one of {service.BASELINE_NAMES}")
    if plan not in service.PLANS:
        raise HTTPException(400, f"plan must be one of {list(service.PLANS)}")
    return service.week_view(sc, week, baseline, plan=plan)


@app.get("/api/scenario/{sid}/cell/{cell}")
def cell(sid: str, cell: int, week: int, plan: str = Query("topk")):
    sc = _scenario(sid)
    _week_guard(sc, week)
    if not 0 <= cell < sc.grid.n_cells:
        raise HTTPException(400, "cell out of range")
    if plan not in service.PLANS:
        raise HTTPException(400, f"plan must be one of {list(service.PLANS)}")
    return service.explain_cell(sc, cell, week, plan)


@app.get("/api/scenario/{sid}/routes/{week}")
def routes(sid: str, week: int, plan: str = Query("topk")):
    sc = _scenario(sid)
    _week_guard(sc, week)
    if sc.spec.kind == "hansen":
        raise HTTPException(400, "Weekly ranger routes are not defined for annual forest-loss data")
    if plan not in service.PLANS:
        raise HTTPException(400, f"plan must be one of {list(service.PLANS)}")
    return service.routes_view(sc, week, plan)


class WhatIf(BaseModel):
    week: int
    horizon: int = Field(4, ge=1, le=8)
    sources: int = Field(5, ge=1, le=15)
    radius: int = Field(3, ge=2, le=6)


@app.post("/api/scenario/{sid}/whatif")
def whatif(sid: str, req: WhatIf):
    sc = _scenario(sid)
    _week_guard(sc, req.week)
    return service.what_if_displacement(sc, req.week, req.horizon, req.sources, req.radius)


@app.get("/api/method")
def method():
    return service.method_payload()


@app.get("/api/results")
def results():
    return service.results_payload()


FIGURES.mkdir(parents=True, exist_ok=True)
app.mount("/figures", StaticFiles(directory=FIGURES), name="figures")
if FRONTEND.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    page = FRONTEND / "index.html"
    if page.exists():
        return FileResponse(page)
    return HTMLResponse("<h1>ALERT-GSG API</h1><p>Frontend not built yet. See <a href='/docs'>/docs</a>.</p>")
