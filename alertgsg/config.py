"""Central configuration objects.

All tunable numbers live here so experiments are reproducible and every
choice is visible in one place.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GridConfig:
    """Study-region grid.

    Default centre is Ayubia National Park / Galiyat (Khyber Pakhtunkhwa,
    Pakistan). In simulation the geography is synthetic, the coordinates only
    place the map.
    """

    center_lat: float = 34.06
    center_lon: float = 73.40
    n_rows: int = 24
    n_cols: int = 24
    cell_km: float = 1.0


@dataclass
class SimConfig:
    """Forest-crime simulator parameters (see alertgsg/simulator.py)."""

    seed: int = 7
    n_weeks: int = 156  # 3 years
    start_date: str = "2023-01-02"  # a Monday
    forest_fraction: float = 0.65

    # Offender groups
    n_groups: int = 9
    start_prob: float = 0.10  # weekly chance an idle group starts logging
    stop_prob: float = 0.025  # weekly chance an active group stops by itself
    wander_prob: float = 0.06  # weekly chance of a spontaneous short move
    events_per_week: float = 1.8  # mean loss events per active group-week
    site_choice_beta: float = 2.0  # sharpness of attractiveness preference
    deterrence_gamma: float = 3.0  # how strongly perceived patrol pressure repels
    pressure_decay: float = 0.85  # memory of observed patrols
    catch_prob: float = 0.30  # chance a patrolled group is caught
    cooldown_weeks: tuple[int, int] = (6, 14)
    displace_radius: int = 3  # cells; where a disturbed group moves to

    # Hit-and-run ("mobile") groups: relocate nearby every few weeks.
    mobile_frac: float = 0.0
    mobile_dwell: tuple[int, int] = (1, 3)  # weeks at a site before moving
    mobile_radius: int = 2

    # Historical (pre-system) ranger behaviour: biased to posts
    hist_patrol_k: int = 12
    n_posts: int = 3

    # Satellite observation process
    detect_prob_dry: float = 0.85
    detect_prob_monsoon: float = 0.55
    delay_mean_dry: float = 0.3  # extra weeks before cloud-free detection
    delay_mean_monsoon: float = 1.2
    pixels_per_event: float = 3.0  # mean extra pixels per loss event
    false_alarm_rate: float = 0.010  # per forest cell-week
    false_alarm_high_frac: float = 0.10
    # Recurring false-alarm cells (crop edges, landslide slopes, seasonal
    # phenology): alerts that look like activity but are not logging.
    fa_hotspots: int = 0
    fa_hotspot_rate: float = 0.25  # weekly chance of an alert burst in season
    fa_hotspot_high_frac: float = 0.35
    pub_lag_days: tuple[int, int] = (2, 14)


@dataclass
class ModelConfig:
    """HMM + observation-model settings."""

    n_states: int = 3  # Dormant / Displaced / Active
    n_bins: int = 4  # categorical emission bins per confidence stream
    em_iters: int = 60
    em_tol: float = 1e-4
    seed: int = 0

    # Ablation switches
    use_neighbors: bool = True
    use_history: bool = True
    use_confidence: bool = True
    use_fuzzy: bool = True
    use_delay: bool = True

    history_window: int = 26  # weeks used for the "cell was recently active" input
    support_window: int = 4  # weeks of same-cell support for the fuzzy model
    pub_lag_days: tuple[int, int] = (2, 14)  # assumed alert publication lag


@dataclass
class PlannerConfig:
    budget_k: int = 6  # cells (1 km2) patrolled per week: scarce on purpose
    penalty_ratio: float = 0.5  # offender's loss when caught, relative to reward
    # Weight of adaptive offenders in the mixed Stackelberg LP (0 = pure
    # risk-ranked top-K, >0 = randomised Stackelberg coverage).
    # Seeds 1-10 chose lambda=2 (small, noisy gain); seeds 11-20 (paired study,
    # scripts/randomisation_study.py) showed randomisation significantly hurts
    # against hit-and-run offenders, so the default is 0. Final test: seeds 21-30.
    strategic_weight: float | None = 0.0
    randomised_weight: float = 2.0  # used by the "ALERT-GSG randomised" variant
    horizon_weeks: int = 1


@dataclass
class ExperimentConfig:
    grid: GridConfig = field(default_factory=GridConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    train_weeks: int = 52
    scenario: str = "easy"
    recent_window: int = 4  # periods used by the "recent alerts" baseline


def scenario_config(name: str = "realistic") -> ExperimentConfig:
    """Two simulation regimes.

    easy       settled offender groups (~11 weeks per site), few false alarms,
               short publication lag: persistence alone predicts well.
    realistic  the conditions the proposal describes: half the groups do
               hit-and-run logging and move every 1-3 weeks, recurring false
               alarm cells, and 5-25 day publication lag (cloudy mountains).
    """
    cfg = ExperimentConfig(scenario=name)
    if name == "easy":
        return cfg
    if name != "realistic":
        raise ValueError(f"unknown scenario {name}")
    lag = (5, 25)
    cfg.sim = SimConfig(mobile_frac=0.5, fa_hotspots=25, false_alarm_rate=0.02, pub_lag_days=lag)
    cfg.model = ModelConfig(pub_lag_days=lag)
    return cfg
