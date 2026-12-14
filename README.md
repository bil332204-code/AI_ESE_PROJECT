# ALERT-GSG

**Patrolling Without Patrol Data: Satellite-Alert-Driven Green Security Games with Adversary Displacement Modelling for Forest Crime in Data-Poor Regions**

**Team:** Bilal Ahmed (573512) · Hamza Irfan (553587) · Riyan Khalid (559090)
**Course:** Artificial Intelligence · **Instructor:** Dr. Sohail Iqbal · December 2026
**Live demo:** https://alert-gsg.onrender.com (free hosting: the first visit after a quiet period takes about a minute to wake up)
**Video:** _YouTube link: add after upload_ · **Repository:** https://github.com/bil332204-code/AI_ESE_PROJECT

ALERT-GSG turns free satellite deforestation alerts into a weekly forest-patrol plan, **without any historical ranger patrol records**. It treats alerts as noisy, delayed observations of hidden offender activity (a hidden Markov model), plans patrols with a Stackelberg security-game LP, checks the plan is walkable with a constraint-satisfaction solver, optimises routes with a genetic algorithm, and explains every decision in a web dashboard.

![Command map](docs/screenshots/command_map.png)

---

## 1. Problem

Illegal logging is strategic: offenders watch rangers and move. The standard AI framework, **Green Security Games**, learns offender behaviour from years of ranger patrol and detection logs. Most forest departments in Pakistan (e.g. Galiyat, Ayubia, Hazara) do not have such records in usable form, and existing records are biased towards where rangers already go.

Satellite deforestation alerts (Global Forest Watch) are free and updated weekly, but they only say where loss already happened, not where to send scarce patrols next.

**Users:** forest departments and protected-area managers with satellite access but no patrol data.
**Question:** with K patrol teams per week and only alerts, which 1 km cells should be patrolled?

## 2. AI techniques and why

| Stage | Technique (course topic) | Why this technique |
|---|---|---|
| Alert reliability | **Fuzzy logic** (zero-order Sugeno, 9 rules) | Alert trust depends on vague, linguistic factors: confidence level, nearby supporting alerts, tree cover |
| Offender activity | **Hidden Markov model**, own Baum-Welch + forward algorithm (probability, Bayesian inference) | Activity is hidden; alerts are noisy, delayed observations. HMMs learn without labels |
| Displacement | **Input-output HMM**: transitions depend on neighbour alerts (Bayesian-network style coupling) | Captures offenders moving to nearby cells when disturbed |
| Reporting delay | **Publication-mixture emission** in the HMM | A recent week that is only partly published must not look like "no activity" |
| Patrol allocation | **Stackelberg security game, linear programming** (HiGHS), zero-sum minimax and general-sum SSE (multiple LPs) | Standard model of a defender committing to a strategy that offenders observe |
| Route feasibility | **Constraint satisfaction** (backtracking, MRV, forward checking) | Hard limits: shift length, days per week, posts, terrain |
| Route optimisation | **Genetic algorithm** (OX crossover, swap/inversion mutation, tournament, elitism) | Ordering visits is a TSP-like combinatorial problem |
| Evaluation | Rolling-origin backtest, ablations, bootstrap CIs, validation vs test worlds | Fair, leak-free comparison |
| Ethics | Plain-language explanations, uncertainty, honest limits | Enforcement decisions affect people |

## 3. Data and environment

### Real data 1 (used): Hansen / UMD Global Forest Change, Pakistan
* **Source:** Hansen, M. C. et al. (2013), *Science* 342: 850–853; Global Forest Change **GFC-2024-v1.12**, University of Maryland / Google, Landsat-based, 30 m, loss years 2001–2024. **Licence:** CC BY 4.0. Public download, no account needed.
* **Preprocessing** (`scripts/prepare_hansen.py`): crop tile 40N_070E to each region, keep pixels with ≥ 30 % canopy in 2000 (GFW convention), count lost pixels per **1 km cell per year**. Output: `data/hansen/{hazara,diamer,galiyat}_cells.csv` (committed, ~1.6 MB).
* **Size:** Hazara 11,704 cells (10,030 forested), 22,419 lost pixels ≈ 2,018 ha; Diamer 5,096 cells (2,740 forested), 1,275 lost pixels ≈ 115 ha.
* **Use:** one time step = one year; each year is planned from earlier years only and scored on that year's real loss. Annual loss has no confidence levels or publication delay, so those two components are only tested in simulation.

### Real data 2 (pipeline ready): Global Forest Watch weekly alerts
* **Source:** Global Forest Watch, World Resources Institute, Data API (`umd_glad_dist_alerts` = DIST-ALERT; `gfw_integrated_alerts` = GLAD-L + GLAD-S2 + RADD). **Licence:** CC BY 4.0.
* **Satellites:** DIST-ALERT uses Landsat 8/9 + Sentinel-2 (NASA HLS, 30 m, global). GLAD-L (Landsat), GLAD-S2 (Sentinel-2) and RADD (Sentinel-1 radar) only cover roughly 30° N to 30° S, so **only DIST-ALERT covers northern Pakistan (~34° N)**.
* **Features per alert:** latitude, longitude, date, confidence (low / high / highest), tree-cover density.
* **Regions:** Hazara forests (Galiyat + Siran + Kaghan, ~12,000 km²) and Diamer (Gilgit-Baltistan), see `alertgsg/regions.py`.
* **Download:** `scripts/download_gfw.py` (needs a free GFW API key, see section 5). Status: the script reaches the API and reads the DIST-ALERT schema, but GFW rejected our newly created key, so this weekly real-data path is built and tested but not yet run.

### Simulated environment (self-developed)
Real alerts never reveal where offenders actually were, so true displacement and deterrence cannot be measured on them. `alertgsg/simulator.py` simulates a 24 × 24 km forest placed on Galiyat:
* geography: elevation, forest mask, two roads, three ranger posts;
* 9 logging groups choosing sites by attractiveness and perceived patrol pressure; caught or displaced when patrolled;
* satellite observation: monsoon clouds, detection delay, multi-pixel alerts with confidence, publication lag, false alarms.

Two regimes: **easy** (settled groups, clean data) and **realistic** (half the groups hit-and-run, 25 recurring false-alarm cells, 5–25 day publication lag).

### Preprocessing
1 km grid cells × weekly bins; only alerts **published before the decision date** are used (no look-ahead); fuzzy reliability weights per pixel; mass split into high-confidence and low-confidence streams; 4 emission bins per stream (quantiles of the training period).

Size of a simulated world: 576 cells × 156 weeks (3 years), ~6,000–9,000 alert pixels. The first 52 weeks train the HMM; weeks 52–155 are decision weeks.

## 4. Implementation

```
GFW alerts (date, location, confidence)
  -> 1 km grid + weekly bins, publication-aware  alertgsg/preprocess.py
  -> fuzzy alert reliability                     alertgsg/fuzzy.py
  -> alert HMM: Dormant / Displaced / Active,
     neighbour-coupled, delay-aware              alertgsg/hmm.py
  -> Stackelberg coverage LP                     alertgsg/stackelberg.py
  -> CSP team assignment + GA routes             alertgsg/routing.py
  -> weekly plan + explanation                   alertgsg/service.py, backend/app.py, frontend/
```

| Path | Purpose |
|---|---|
| `alertgsg/config.py` | All parameters and the two simulation scenarios |
| `alertgsg/grid.py`, `regions.py` | 1 km lat/lon grid (sparse neighbours), study regions |
| `alertgsg/simulator.py` | Forest-crime simulator |
| `alertgsg/gfw_loader.py` | Loader for real GFW CSV exports |
| `alertgsg/preprocess.py` | Cell/week assignment, visibility, completeness curve |
| `alertgsg/fuzzy.py` | Sugeno fuzzy reliability |
| `alertgsg/hmm.py` | Input-output HMM, Baum-Welch, forward filtering (numpy only) |
| `alertgsg/stackelberg.py` | Coverage LP (minimax / mixed), SSE multiple LPs, patrol sampling |
| `alertgsg/routing.py` | CSP and GA |
| `alertgsg/policies.py` | Baselines and ALERT-GSG variants (same information, budget, constraints) |
| `alertgsg/evaluation.py` | Backtest, closed loop, metrics, ablations, bootstrap |
| `alertgsg/service.py`, `backend/app.py` | Scenario cache + FastAPI web API |
| `frontend/` | Dashboard (HTML/CSS/JS, Leaflet bundled, no build step) |
| `scripts/` | Evaluation, validation, randomisation study, GFW download, Day-1 demo |
| `alertgsg/hansen.py`, `scripts/prepare_hansen.py` | Real annual forest loss for Pakistan (Hansen/UMD) |
| `tests/` | 35 unit and integration tests |

**Design choices**
* HMM parameters are shared across cells (data-poor cells borrow strength); one transition matrix per input (neighbour level × recent history), shrunk towards the pooled matrix.
* The default planner is the LP with strategic weight λ = 0 (risk-ranked top-K); randomised Stackelberg coverage (λ = 2) and pure minimax are available. Section 6 explains why.
* Ranger travel: walking 3 km/h with slope penalty, driving 20 km/h on roads, 8 h shifts, 5 days/week, 1.5 h patrol per cell.

## 5. How to run

Requirements: Python 3.10+ (tested with 3.13), no GPU.

```bash
git clone https://github.com/bil332204-code/AI_ESE_PROJECT.git
cd AI_ESE_PROJECT
pip install -r requirements.txt
python -m pytest -q
```

**Dashboard:**
```bash
python -m uvicorn backend.app:app --port 8000
```
Open http://localhost:8000 (API docs at http://localhost:8000/docs). The first start computes every week of a scenario (~10 s), later starts use the cache in `outputs/cache/`.

**Full evaluation** (~10 min on 4 cores; writes `outputs/results/RESULTS.md` and `outputs/figures/`):
```bash
python scripts/run_evaluation.py
python scripts/validate_lambda.py --scenario realistic
python scripts/randomisation_study.py --scenario realistic --seeds 21 30 --tag _final
```

**Real forest loss for Pakistan** (results are already in the repo; to re-create the data from the source rasters):
```bash
pip install -r requirements-data.txt          # rasterio, only needed for this step
python scripts/prepare_hansen.py --download   # ~126 MB of Hansen tiles, no account needed
python scripts/run_evaluation.py --no-sim --hansen hazara diamer
```

**Real weekly GFW alerts** (needs your own GFW API key):
```bash
python scripts/download_gfw.py key           # create a free API key (needs a GFW e-mail/password account)
set GFW_API_KEY=your-key                       # Windows cmd (macOS/Linux: export GFW_API_KEY=...)
python scripts/download_gfw.py checkkey      # tests the key with a tiny real query
python scripts/download_gfw.py download --region hazara --dataset dist --start 2023-01-01
python scripts/run_evaluation.py --no-sim --real data/raw/hazara_dist.csv --region hazara --K 20
```
The key is only read from the environment and is never written to disk.

## 6. Evaluation and results

**Protocol.** Every policy gets the same alerts (published before the decision date), the same budget K = 6 cells of 576 per week and the same reachability constraint. Seeds 1–10 chose the LP weight λ (`validate_lambda.py`); seeds 11–20 ran a paired randomisation study; **seeds 21–30 are the final test worlds** reported here (mean ± SD between worlds).

**Baselines:** random patrol; hotspot (most past alerts); recent alerts (most alerts in the last 4 weeks, a strong baseline we added); classical static Stackelberg (LP on a non-temporal risk estimate).

**Metrics:** coverage@K (share of next week's high-confidence alert pixels in patrolled cells), precision@K, true-loss coverage (simulation only), shift-week coverage (displacement robustness), response delay to confirmed new outbreaks, Brier skill (calibration), and in the closed loop the reduction of real logging versus no patrol.

### Realistic world: replay (rolling-origin backtest)

| Policy | Coverage@K | Precision@K | True-loss coverage | Response delay (days) | Brier skill |
|---|---|---|---|---|---|
| Random | 1.4% ± 0.1% | 1.4% | 1.4% | 52.7 | 0.000 |
| Static Stackelberg | 15.9% ± 3.9% | 13.5% | 18.4% | 46.9 | 0.053 |
| Hotspot (all history) | 18.0% ± 8.2% | 15.1% | 20.8% | 51.1 | 0.053 |
| Recent alerts (4 wk) | 36.4% ± 5.4% | 30.5% | 41.4% | 26.9 | 0.074 |
| ALERT-GSG randomised (λ=2) | 39.2% ± 5.3% | 32.3% | 45.1% | 28.2 | 0.136 |
| **ALERT-GSG** | **40.2% ± 5.4%** | **33.0%** | **46.1%** | 28.2 | **0.136** |

ALERT-GSG covers more future alerts than **every** baseline in **10 of 10** test worlds (easy world: 73.1% vs 69.4% for recent alerts, also 10/10).

![Replay coverage](outputs/figures/replay_coverage_realistic.png)

### Closed loop: offenders react to patrols

| Policy | Realistic: logging prevented | Easy: logging prevented |
|---|---|---|
| Hotspot / Random / Static Stackelberg | 1–4% | 8–12% |
| ALERT-GSG randomised (λ=2) | 30.8% ± 11.5% | 57.0% ± 6.0% |
| **ALERT-GSG** | **33.4% ± 6.2%** | **59.0% ± 7.0%** |
| Recent alerts (4 wk) | 34.1% ± 8.3% | 59.2% ± 3.1% |

### Ablations (realistic world, coverage@K / Brier skill)

| Variant | Coverage@K | Brier skill |
|---|---|---|
| ALERT-GSG (full) | 40.2% | 0.133 |
| without neighbour coupling | 39.5% | 0.129 |
| without history input | 39.5% | 0.132 |
| without confidence modelling | 39.2% | **0.086** |
| without fuzzy reliability | 40.7% | 0.134 |
| without delay modelling | 38.6% | **0.088** |

### Does randomised (Stackelberg) patrolling pay off?

| Worlds | Paired runs | λ = 0 | λ = 2 | Difference (95% CI) |
|---|---|---|---|---|
| Second validation (11–20) | 30 | 39.8% | 35.0% | −4.8 pts (−8.2 to −1.3) |
| Final test (21–30) | 30 | 37.0% | 33.7% | −3.3 pts (−7.4 to +0.5) |

All tables and figures: [`outputs/results/RESULTS.md`](outputs/results/RESULTS.md), [`outputs/figures/`](outputs/figures/).

### Real data: forest loss in Pakistan (Hansen/UMD, 2001–2024)

Each year is planned using only earlier years and scored on that year's real loss (rolling origin). Hazara: trained 2001–2008, decisions 2009–2024, K = 50 of 11,704 cells. Diamer: trained 2001–2005, decisions 2006–2011 (no recorded loss later), K = 10 of 5,096 cells.

| Policy | **Hazara**: next year's loss covered | Brier skill | **Diamer**: next year's loss covered | Brier skill |
|---|---|---|---|---|
| Random | 0.4% | −0.022 | 0.2% | 0.001 |
| Static Stackelberg | 13.5% | −0.331 | 12.8% | 0.091 |
| Hotspot (all past loss) | 18.0% | −0.331 | **15.5%** | 0.091 |
| Recent loss (last 2 years) | 27.7% | −0.426 | 9.0% | −0.162 |
| **ALERT-GSG** | **29.2%** | **0.003** | 7.6% | 0.065 |

* **Hazara (success, with a caveat):** ALERT-GSG covers the most real future loss and is by far the best calibrated. It clearly beats hotspot (+11.2 pts, 95% CI +3.5 to +21.3), static Stackelberg (+15.7) and random; its margin over recent loss (+1.5 pts, CI −1.0 to +4.3) is not statistically clear. Removing neighbour coupling lowers coverage to 27.5% and worsens calibration, which is real-data evidence for the displacement model.
* **Diamer (failure case):** loss is tiny (≈ 115 ha in 24 years) and recurs in the same few cells, so the long-memory hotspot rule wins (ALERT-GSG −7.9 pts, CI −14.0 to −1.8). The HMM's 3-year memory forgets these persistent hotspots.

![Real Hazara results](outputs/figures/real_hansen_hazara_coverage.png)

## 7. Analysis

**Successes**
* The alert-only HMM is the best predictor of future alerts in both worlds and in every test world, with clearly better calibration than alert-count heuristics.
* On **real forest loss in Hazara (2009–2024)** it covers the most future loss and is the best-calibrated policy; neighbour coupling helps on real data too.
* It ignores isolated false alarms that the recent-alerts heuristic chases (visible in the dashboard: cells with lone alerts stay "Dormant").
* Confidence modelling and delay modelling measurably improve calibration (Brier skill 0.133 vs 0.086 / 0.088 without them).
* The CSP found a feasible team assignment for all 416 weekly plans (2 worlds × 104 weeks × 2 plan modes); the GA shortened the nearest-neighbour route in 253 of them and was never longer.

**Failures**
* **Randomised Stackelberg coverage did not help.** Against our simulated offenders it prevented 3–5 points *less* logging than risk-ranked patrols. Game theory predicts gains against offenders who know and exploit the patrol *strategy*; ours react to patrols they actually see, and hit-and-run groups exploit any week the hottest cells are skipped. We therefore default to λ = 0 and report this as a finding.
* When offenders adapt (closed loop), ALERT-GSG **ties** the best heuristic instead of beating it.
* Brand-new outbreaks in quiet areas are still noticed late (≈ 4 weeks), and the fuzzy component had no measurable benefit in simulation.
* On **real Diamer data** a simple hotspot rule beats ALERT-GSG: sparse, persistent loss needs a longer memory than our 3-year history input.

**Limitations**
* Covering future alerts is a proxy; we make no claim of real-world deterrence.
* Offender behaviour is simulated; ranger post locations for real regions are assumed (k-means over alert history).
* Real data for Pakistan is annual (Hansen); weekly DIST-ALERT (the only alert product covering ~34° N) could not be downloaded because our API key was rejected. Hansen loss also includes fire, landslides and development, not only illegal logging, and its processing was updated during the 24-year record, so its authors advise caution when comparing trends across years.
* Ethics: enforcement can harm forest-dependent communities; the system supports, not replaces, human judgement, and keeps no personal data.

**Possible improvements:** weekly DIST-ALERT evaluation once API access works; a longer or learned memory for persistent hotspots (Diamer); real-data validation with forest-department feedback; learning offender adaptation from data; per-cell covariates (roads, slope) in the HMM; quantal-response offenders; budget-aware exploration for unseen areas.

## 8. Team contributions

All three members understand the complete pipeline and contributed to testing, evaluation and the presentation.

| Member | Main responsibility |
|---|---|
| Bilal Ahmed (573512) | Patrol planner (Stackelberg LP, CSP, GA), FastAPI backend and dashboard, integration |
| Hamza Irfan (553587) | Data pipeline: Hansen and GFW data, preprocessing, fuzzy reliability, forest-crime simulator |
| Riyan Khalid (559090) | Alert HMM (Baum-Welch, filtering, delay model), evaluation protocol, ablations and statistics |

## 9. Academic integrity and acknowledgements

**Our own work:** the simulator, fuzzy system, HMM (Baum-Welch, forward filtering, publication-mixture emission), coverage LP formulations, CSP solver, genetic algorithm, evaluation protocol, backend and dashboard.

**Libraries used:** NumPy, pandas, SciPy (`linprog` with the HiGHS solver), Matplotlib, FastAPI, Uvicorn, httpx, pytest, Leaflet 1.9.4 (BSD-2, bundled in `frontend/vendor/leaflet`). Map tiles: Esri World Imagery, OpenTopoMap, OpenStreetMap / CARTO.

**Data:** Hansen/UMD Global Forest Change GFC-2024-v1.12 (CC BY 4.0); Global Forest Watch / World Resources Institute (CC BY 4.0). Optional data-preparation library: rasterio.

**AI assistance:** parts of the code and text were drafted with an AI coding assistant and reviewed, tested and adapted by the team.

**References**
1. *Stay Ahead of Poachers: Illegal Wildlife Poaching Prediction and Patrol Planning Under Uncertainty with Field Test Evaluations.* arXiv:1903.06669.
2. *Dual-Mandate Patrols: Multi-Armed Bandits for Green Security.* arXiv:2009.06560.
3. *Robust Reinforcement Learning Under Minimax Regret for Green Security.* arXiv:2106.08413.
4. *Improving Community-Participated Patrol for Anti-Poaching.* arXiv:2412.10799.
5. Reiche et al. (2024). Integrated satellite forest-disturbance alerts (GLAD-L, GLAD-S2, RADD).
6. Conitzer, V. & Sandholm, T. (2006). Computing the optimal strategy to commit to. ACM EC.
7. Fang, F., Stone, P. & Tambe, M. (2015). When security games go green. IJCAI.
8. Rabiner, L. R. (1989). A tutorial on hidden Markov models. Proceedings of the IEEE.
9. Hansen, M. C. et al. (2013). High-resolution global maps of 21st-century forest cover change. Science 342, 850–853.

## License

MIT, see [LICENSE](LICENSE). Data remains under its original licence (GFW: CC BY 4.0).
