"""Forest-crime simulator with strategic, displacing offenders and a
realistic satellite-alert observation process.

Why a simulator? Real alert data never reveals where offenders *actually*
were, so it cannot measure true displacement or deterrence. The simulator
gives a ground truth to evaluate against, while the real-data path
(alertgsg/gfw_loader.py) uses the identical downstream pipeline.

What is simulated
-----------------
* Geography: smooth elevation, a forest mask, two roads, ranger posts.
  Attractiveness to loggers is high in forest close to roads on gentle slopes.
* Offenders: ``n_groups`` logging groups. An idle group starts at a site chosen
  by attractiveness and *perceived patrol pressure* (offenders watch rangers).
  An active group produces loss events each week. If its site is patrolled it
  is caught (then idle for a cool-down) or displaced to a nearby unpatrolled
  cell: this is the displacement effect the HMM must capture.
* Satellites: each loss event is detected with a season-dependent probability
  (monsoon clouds), after a random detection delay, as several alert pixels
  with a confidence level (low / high / highest = multi-sensor agreement), and
  published after a lag. Random isolated false alarms are added, mostly
  low-confidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import ndimage

from .config import GridConfig, SimConfig
from .grid import Grid


# --------------------------------------------------------------------------
# Static world
# --------------------------------------------------------------------------
@dataclass
class ForestWorld:
    grid: Grid
    elevation: np.ndarray  # (N,) 0..1
    slope: np.ndarray  # (N,) 0..1
    forest: np.ndarray  # (N,) bool
    road: np.ndarray  # (N,) bool
    road_dist_km: np.ndarray  # (N,)
    attractiveness: np.ndarray  # (N,) 0..1, 0 outside forest
    posts: np.ndarray  # (P,) cell ids of ranger posts
    post_dist_km: np.ndarray  # (N,) distance to nearest post

    def to_frame(self) -> pd.DataFrame:
        lat, lon = self.grid.centroid(np.arange(self.grid.n_cells))
        r, c = self.grid.rc(np.arange(self.grid.n_cells))
        return pd.DataFrame(
            {
                "cell": np.arange(self.grid.n_cells),
                "row": r,
                "col": c,
                "lat": lat,
                "lon": lon,
                "elevation": self.elevation,
                "slope": self.slope,
                "forest": self.forest,
                "road": self.road,
                "road_dist_km": self.road_dist_km,
                "post_dist_km": self.post_dist_km,
                "attractiveness": self.attractiveness,
            }
        )


def _norm01(a: np.ndarray) -> np.ndarray:
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo + 1e-12)


def _random_road(rng: np.random.Generator, n_rows: int, n_cols: int, horizontal: bool) -> np.ndarray:
    mask = np.zeros((n_rows, n_cols), dtype=bool)
    if horizontal:
        r = int(rng.integers(n_rows // 4, 3 * n_rows // 4))
        drift = 0
        for c in range(n_cols):
            mask[r, c] = True
            drift = int(np.clip(drift + rng.integers(-1, 2), -1, 1))
            nr = int(np.clip(r + drift, 1, n_rows - 2))
            if nr != r:
                mask[nr, c] = True  # keep road 4-connected
            r = nr
    else:
        c = int(rng.integers(n_cols // 4, 3 * n_cols // 4))
        drift = 0
        for r in range(n_rows):
            mask[r, c] = True
            drift = int(np.clip(drift + rng.integers(-1, 2), -1, 1))
            nc = int(np.clip(c + drift, 1, n_cols - 2))
            if nc != c:
                mask[r, nc] = True
            c = nc
    return mask


def make_world(grid_cfg: GridConfig, sim_cfg: SimConfig) -> ForestWorld:
    rng = np.random.default_rng(sim_cfg.seed)
    grid = Grid.from_config(grid_cfg)
    R, C = grid.n_rows, grid.n_cols

    # Elevation: smooth noise plus a north-east ridge.
    rr, cc = np.mgrid[0:R, 0:C]
    ridge = (rr / R + cc / C) / 2
    elev = _norm01(ndimage.gaussian_filter(rng.normal(size=(R, C)), sigma=3.0) + 1.2 * ridge)
    gy, gx = np.gradient(elev)
    slope = _norm01(np.hypot(gx, gy))

    # Forest where a smooth field (favouring altitude) is high.
    forest_field = ndimage.gaussian_filter(rng.normal(size=(R, C)), sigma=2.0) + 0.8 * elev
    thr = np.quantile(forest_field, 1 - sim_cfg.forest_fraction)
    forest = forest_field >= thr

    road = _random_road(rng, R, C, horizontal=True) | _random_road(rng, R, C, horizontal=False)
    road_dist = ndimage.distance_transform_edt(~road) * grid.cell_km

    noise = _norm01(ndimage.gaussian_filter(rng.normal(size=(R, C)), sigma=1.0))
    attract = forest * np.exp(-road_dist / 2.5) * (1 - 0.5 * slope) * (0.6 + 0.8 * noise)
    attract = attract / attract.max()

    # Ranger posts: spread along road cells.
    road_cells = np.flatnonzero(road.ravel())
    idx = np.linspace(0, len(road_cells) - 1, sim_cfg.n_posts + 2)[1:-1].astype(int)
    posts = road_cells[idx]
    post_mask = np.zeros(R * C, dtype=bool)
    post_mask[posts] = True
    post_dist = ndimage.distance_transform_edt(~post_mask.reshape(R, C)) * grid.cell_km

    return ForestWorld(
        grid=grid,
        elevation=elev.ravel(),
        slope=slope.ravel(),
        forest=forest.ravel(),
        road=road.ravel(),
        road_dist_km=road_dist.ravel(),
        attractiveness=attract.ravel(),
        posts=posts,
        post_dist_km=post_dist.ravel(),
    )


# --------------------------------------------------------------------------
# Dynamic simulation
# --------------------------------------------------------------------------
def is_monsoon(week_start: pd.Timestamp) -> bool:
    """Pakistan monsoon (heavy cloud): roughly July to mid-September."""
    doy = week_start.day_of_year
    return 182 <= doy <= 258


@dataclass
class SimState:
    site: np.ndarray  # (G,) cell id or -1 when idle
    cooldown: np.ndarray  # (G,) weeks until an idle group may restart
    pressure: np.ndarray  # (N,) offenders' perceived patrol pressure
    mobile: np.ndarray | None = None  # (G,) bool: hit-and-run group
    dwell: np.ndarray | None = None  # (G,) weeks left at the current site (mobile groups)
    week: int = 0


@dataclass
class SimLog:
    true_events: list = field(default_factory=list)  # per week (N,) loss events
    group_sites: list = field(default_factory=list)  # per week (G,) sites
    patrols: list = field(default_factory=list)  # per week (N,) bool
    caught: list = field(default_factory=list)  # per week: groups caught
    displacements: list = field(default_factory=list)  # (week, from, to)
    alerts: list = field(default_factory=list)  # alert dict rows


class ForestCrimeSim:
    """Step-able simulator. ``step(patrol_mask)`` advances one week."""

    def __init__(self, world: ForestWorld, cfg: SimConfig, seed: int | None = None):
        self.world = world
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed + 1 if seed is None else seed)
        self.start = pd.Timestamp(cfg.start_date)
        n = world.grid.n_cells
        self.adj1 = world.grid.neighbor_matrix(1)
        self._forest_idx = np.flatnonzero(world.forest)
        r, c = world.grid.rc(np.arange(n))
        self._rows, self._cols = r, c
        n_mobile = int(round(cfg.mobile_frac * cfg.n_groups))
        self.state = SimState(
            site=np.full(cfg.n_groups, -1, dtype=int),
            cooldown=self.rng.integers(0, 8, size=cfg.n_groups),
            pressure=np.zeros(n),
            mobile=np.arange(cfg.n_groups) < n_mobile,
            dwell=np.zeros(cfg.n_groups, dtype=int),
        )
        # Recurring false-alarm cells: forest edges near non-forest.
        if cfg.fa_hotspots > 0:
            edge = world.forest & (self.adj1 @ (~world.forest).astype(float) > 0)
            pool = np.flatnonzero(edge) if edge.sum() >= cfg.fa_hotspots else np.flatnonzero(world.forest)
            self.fa_cells = self.rng.choice(pool, size=min(cfg.fa_hotspots, len(pool)), replace=False)
        else:
            self.fa_cells = np.array([], dtype=int)
        self.log = SimLog()

    # ---- offender decisions ------------------------------------------------
    def _site_weights(self, candidates: np.ndarray) -> np.ndarray:
        a = self.world.attractiveness[candidates]
        w = (a ** self.cfg.site_choice_beta) * np.exp(-self.cfg.deterrence_gamma * self.state.pressure[candidates])
        return w

    def _choose(self, candidates: np.ndarray, exclude: np.ndarray | None = None) -> int:
        if exclude is not None:
            candidates = candidates[~exclude[candidates]]
        if len(candidates) == 0:
            return -1
        w = self._site_weights(candidates)
        if w.sum() <= 0:
            return int(self.rng.choice(candidates))
        return int(self.rng.choice(candidates, p=w / w.sum()))

    def _nearby_forest(self, cell: int, radius: int) -> np.ndarray:
        r, c = self._rows[cell], self._cols[cell]
        near = (np.abs(self._rows - r) <= radius) & (np.abs(self._cols - c) <= radius)
        near[cell] = False
        return np.flatnonzero(near & self.world.forest)

    # ---- historical (pre-system) ranger policy ------------------------------
    def historical_patrol(self) -> np.ndarray:
        """Rangers mostly stay near their posts (biased records)."""
        n = self.world.grid.n_cells
        w = np.exp(-self.world.post_dist_km / 2.0) * (0.3 + 0.7 * self.world.forest)
        pick = self.rng.choice(n, size=self.cfg.hist_patrol_k, replace=False, p=w / w.sum())
        mask = np.zeros(n, dtype=bool)
        mask[pick] = True
        return mask

    # ---- one week ------------------------------------------------------------
    def step(self, patrol: np.ndarray) -> list[dict]:
        cfg, st, rng = self.cfg, self.state, self.rng
        n = self.world.grid.n_cells
        patrol = np.asarray(patrol, dtype=bool)
        week_start = self.start + pd.Timedelta(days=7 * st.week)
        events = np.zeros(n, dtype=int)
        caught = 0

        for g in range(cfg.n_groups):
            s = st.site[g]
            if s < 0:
                if st.cooldown[g] > 0:
                    st.cooldown[g] -= 1
                elif rng.random() < cfg.start_prob:
                    st.site[g] = self._choose(self._forest_idx)
                    st.dwell[g] = rng.integers(cfg.mobile_dwell[0], cfg.mobile_dwell[1] + 1)
                continue

            if patrol[s]:
                if rng.random() < cfg.catch_prob:
                    caught += 1
                    st.site[g] = -1
                    st.cooldown[g] = rng.integers(*cfg.cooldown_weeks)
                    continue
                # Disturbed but not caught: log a little, then displace.
                events[s] += rng.poisson(cfg.events_per_week * 0.4)
                new = self._choose(self._nearby_forest(s, cfg.displace_radius), exclude=patrol)
                if new >= 0:
                    self.log.displacements.append((st.week, int(s), int(new)))
                    st.site[g] = new
                continue

            events[s] += rng.poisson(cfg.events_per_week)
            if st.mobile[g]:
                st.dwell[g] -= 1
                if st.dwell[g] <= 0:  # hit-and-run: move on before rangers react
                    new = self._choose(self._nearby_forest(s, cfg.mobile_radius))
                    if new >= 0:
                        self.log.displacements.append((st.week, int(s), int(new)))
                        st.site[g] = new
                    st.dwell[g] = rng.integers(cfg.mobile_dwell[0], cfg.mobile_dwell[1] + 1)
                if rng.random() < cfg.stop_prob:
                    st.site[g] = -1
                    st.cooldown[g] = rng.integers(2, 7)
                continue
            u = rng.random()
            if u < cfg.stop_prob:
                st.site[g] = -1
                st.cooldown[g] = rng.integers(2, 7)
            elif u < cfg.stop_prob + cfg.wander_prob:
                new = self._choose(self._nearby_forest(s, 1))
                if new >= 0:
                    st.site[g] = new

        # Offenders observe patrols (cell and its neighbours).
        seen = patrol.astype(float) + 0.5 * (self.adj1 @ patrol.astype(float))
        st.pressure = cfg.pressure_decay * st.pressure + np.minimum(seen, 1.0)

        new_alerts = self._observe(events, week_start)

        self.log.true_events.append(events)
        self.log.group_sites.append(st.site.copy())
        self.log.patrols.append(patrol.copy())
        self.log.caught.append(caught)
        self.log.alerts.extend(new_alerts)
        st.week += 1
        return new_alerts

    # ---- satellite observation process ------------------------------------
    def _random_point(self, cell: int) -> tuple[float, float]:
        g = self.world.grid
        r, c = self._rows[cell], self._cols[cell]
        return (
            g.lat0 + (r + self.rng.random()) * g.dlat,
            g.lon0 + (c + self.rng.random()) * g.dlon,
        )

    def _emit(self, rows: list, cell: int, date: pd.Timestamp, conf: str, n_pix: int, true: bool) -> None:
        g = self.world.grid
        lat, lon = self._random_point(cell)
        for _ in range(n_pix):
            plat = float(np.clip(lat + self.rng.normal(0, g.dlat * 0.06), g.lat0 + 1e-9, g.bounds[2] - 1e-9))
            plon = float(np.clip(lon + self.rng.normal(0, g.dlon * 0.06), g.lon0 + 1e-9, g.bounds[3] - 1e-9))
            # keep the pixel inside its event's cell
            if g.cell_of(plat, plon) != cell:
                plat, plon = lat, lon
            pc = conf if self.rng.random() > 0.1 else "low"
            lag = int(self.rng.integers(self.cfg.pub_lag_days[0], self.cfg.pub_lag_days[1] + 1))
            rows.append(
                {
                    "latitude": plat,
                    "longitude": plon,
                    "alert_date": date,
                    "confidence": pc,
                    "published_date": date + pd.Timedelta(days=lag),
                    "is_true_loss": true,
                }
            )

    def _observe(self, events: np.ndarray, week_start: pd.Timestamp) -> list[dict]:
        cfg, rng = self.cfg, self.rng
        monsoon = is_monsoon(week_start)
        p_det = cfg.detect_prob_monsoon if monsoon else cfg.detect_prob_dry
        d_mean = cfg.delay_mean_monsoon if monsoon else cfg.delay_mean_dry
        rows: list[dict] = []

        for cell in np.flatnonzero(events):
            for _ in range(events[cell]):
                if rng.random() > p_det:
                    continue
                delay_days = 7 * rng.poisson(d_mean) + int(rng.integers(0, 7))
                date = week_start + pd.Timedelta(days=delay_days)
                u = rng.random()
                conf = "highest" if u < 0.35 else ("high" if u < 0.70 else "low")
                self._emit(rows, int(cell), date, conf, 1 + rng.poisson(cfg.pixels_per_event), True)

        # Isolated false alarms (cloud shadow, phenology, farmland edges).
        rate = np.where(self.world.forest, cfg.false_alarm_rate, cfg.false_alarm_rate * 0.3)
        for cell in np.flatnonzero(rng.random(len(rate)) < rate):
            date = week_start + pd.Timedelta(days=int(rng.integers(0, 7)))
            conf = "high" if rng.random() < cfg.false_alarm_high_frac else "low"
            self._emit(rows, int(cell), date, conf, 1 + rng.poisson(0.5), False)

        # Recurring false-alarm cells: seasonal bursts (spring green-up and
        # post-monsoon), several pixels, sometimes high confidence.
        if len(self.fa_cells):
            season = 1.0 if (60 <= week_start.day_of_year <= 150 or 250 <= week_start.day_of_year <= 320) else 0.25
            for cell in self.fa_cells[rng.random(len(self.fa_cells)) < cfg.fa_hotspot_rate * season]:
                date = week_start + pd.Timedelta(days=int(rng.integers(0, 7)))
                conf = "high" if rng.random() < cfg.fa_hotspot_high_frac else "low"
                self._emit(rows, int(cell), date, conf, 1 + rng.poisson(2.0), False)
        return rows


# --------------------------------------------------------------------------
# Convenience: full historical run
# --------------------------------------------------------------------------
@dataclass
class SimResult:
    world: ForestWorld
    alerts: pd.DataFrame
    true_events: np.ndarray  # (N, T)
    group_sites: np.ndarray  # (T, G)
    patrols: np.ndarray  # (N, T) bool
    displacements: pd.DataFrame
    start_date: pd.Timestamp
    n_weeks: int


def alerts_frame(rows: list[dict]) -> pd.DataFrame:
    cols = ["latitude", "longitude", "alert_date", "confidence", "published_date", "is_true_loss"]
    df = pd.DataFrame(rows, columns=cols)
    if len(df):
        df["alert_date"] = pd.to_datetime(df["alert_date"])
        df["published_date"] = pd.to_datetime(df["published_date"])
    return df


def collect(sim: ForestCrimeSim) -> SimResult:
    log = sim.log
    return SimResult(
        world=sim.world,
        alerts=alerts_frame(log.alerts),
        true_events=np.array(log.true_events).T,
        group_sites=np.array(log.group_sites),
        patrols=np.array(log.patrols).T,
        displacements=pd.DataFrame(log.displacements, columns=["week", "from_cell", "to_cell"]),
        start_date=sim.start,
        n_weeks=sim.state.week,
    )


def simulate_history(grid_cfg: GridConfig | None = None, sim_cfg: SimConfig | None = None) -> SimResult:
    """Run the simulator for ``n_weeks`` with the biased historical patrol policy."""
    grid_cfg = grid_cfg or GridConfig()
    sim_cfg = sim_cfg or SimConfig()
    world = make_world(grid_cfg, sim_cfg)
    sim = ForestCrimeSim(world, sim_cfg)
    for _ in range(sim_cfg.n_weeks):
        sim.step(sim.historical_patrol())
    return collect(sim)
