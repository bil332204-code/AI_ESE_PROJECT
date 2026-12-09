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
    budget_k: int = 12  # cells patrolled per week
    penalty_ratio: float = 0.5  # offender's loss when caught, relative to reward
    horizon_weeks: int = 1


@dataclass
class ExperimentConfig:
    grid: GridConfig = field(default_factory=GridConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    train_weeks: int = 52
