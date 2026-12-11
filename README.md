# ALERT-GSG

**Patrolling Without Patrol Data: Satellite-Alert-Driven Green Security Games with Adversary Displacement Modeling for Forest Crime in Data-Poor Regions**

> Work in progress. The full README (results, demo, team contributions, references) is completed at the end of the build.

ALERT-GSG turns free satellite deforestation alerts (Global Forest Watch integrated alerts: GLAD-L / Landsat, GLAD-S2 / Sentinel-2, RADD / Sentinel-1 radar, DIST-ALERT / HLS) into a weekly, deterrence-aware forest patrol plan, **without any historical ranger patrol records**.

## Pipeline

```
GFW alerts (date, location, confidence)
  -> 1 km grid + weekly bins              alertgsg/preprocess.py
  -> fuzzy alert reliability              alertgsg/fuzzy.py
  -> per-cell HMM (Dormant/Displaced/Active),
     neighbour-coupled, delay-aware       alertgsg/hmm.py
  -> Stackelberg LP coverage              alertgsg/stackelberg.py
  -> CSP feasibility + GA routes          alertgsg/routing.py
  -> sampled weekly patrol plan           alertgsg/pipeline.py
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                      # unit tests
python scripts/day1_demo.py              # simulate, train HMM, quick comparison, saves outputs/day1_risk_map.png
python scripts/run_evaluation.py         # full evaluation (~6 min): outputs/results/RESULTS.md + outputs/figures/
uvicorn backend.app:app --port 8000      # web API (+ dashboard), API docs at http://localhost:8000/docs
```

Real Global Forest Watch data (run on your own computer, needs a free GFW API key):

```bash
python scripts/download_gfw.py key
python scripts/download_gfw.py download --region hazara --dataset dist --start 2023-01-01
python scripts/run_evaluation.py --no-sim --real data/raw/hazara_dist.csv --region hazara --K 20
```

## Project layout

| Path | Purpose |
|---|---|
| `alertgsg/config.py` | All parameters in one place |
| `alertgsg/grid.py` | Lat/lon grid of 1 km cells |
| `alertgsg/simulator.py` | Forest-crime simulator: adaptive, displacing offenders and a satellite observation process (clouds, delay, confidence, false alarms) |
| `alertgsg/gfw_loader.py` | Loader for real Global Forest Watch CSV exports |
| `alertgsg/preprocess.py` | Cell/week assignment, no-look-ahead visibility, publication-delay completeness |
| `alertgsg/fuzzy.py` | Sugeno fuzzy model for alert reliability |
| `alertgsg/hmm.py` | Input-output HMM, own Baum-Welch and forward filtering (numpy) |
| `alertgsg/stackelberg.py` | Zero-sum minimax LP, general-sum SSE (multiple LPs), patrol sampling |
| `alertgsg/pipeline.py` | End-to-end pipeline for one region |
| `alertgsg/routing.py` | CSP (team assignment under shift/terrain limits) and GA route optimisation |
| `alertgsg/policies.py` | Baselines and ALERT-GSG variants with identical information and budget |
| `alertgsg/evaluation.py` | Rolling-origin backtest, closed-loop simulation, metrics, ablations, bootstrap |
| `alertgsg/regions.py` | Study regions (Hazara, Galiyat, Diamer) |
| `alertgsg/service.py` | Scenario precomputation and explanations for the API |
| `backend/app.py` | FastAPI web API |
| `scripts/run_evaluation.py` | Full evaluation, report and figures |
| `scripts/validate_lambda.py` | Chooses the LP weight on validation worlds only |
| `scripts/download_gfw.py` | Downloads real alerts from the GFW Data API |
| `tests/` | Unit tests |

## Data

* **Real:** Global Forest Watch integrated deforestation alerts, World Resources Institute, https://www.globalforestwatch.org/ (CC BY 4.0).
* **Simulated:** `alertgsg/simulator.py` (self-developed environment) provides ground truth for offender locations, which real alerts cannot.

## License

MIT (see `LICENSE`).
