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
  -> sampled weekly patrol plan           alertgsg/pipeline.py
```

## Quick start

```bash
pip install -r requirements.txt
python scripts/day1_demo.py      # simulate, train HMM, quick baseline comparison, saves outputs/day1_risk_map.png
python -m pytest -q              # unit tests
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
| `tests/` | Unit tests |

## Data

* **Real:** Global Forest Watch integrated deforestation alerts, World Resources Institute, https://www.globalforestwatch.org/ (CC BY 4.0).
* **Simulated:** `alertgsg/simulator.py` (self-developed environment) provides ground truth for offender locations, which real alerts cannot.

## License

MIT (see `LICENSE`).
