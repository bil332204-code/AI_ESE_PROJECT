"""Patrol feasibility (CSP) and route optimisation (genetic algorithm).

The Stackelberg LP says *which* cells to patrol this week. Rangers still have
to walk there. This module answers two questions:

1. CSP: can the chosen cells be split between the ranger teams so that every
   team can visit its cells within its week? (posts, shift length, terrain)
2. GA: for each team, in which order and on which days should the cells be
   visited to minimise walking time?

Travel model
    Teams start and end every day at their post. Walking time between two
    cells = straight-line km / speed * terrain factor, where the terrain factor
    grows with slope (steep Himalayan valleys are slow). If a road layer is
    available, a trip may instead walk to the nearest road, drive, and walk in
    again; the faster option is used. Each visited cell costs ``dwell_h``
    hours of patrolling.

CSP formulation
    variables   the selected cells
    domains     ranger teams that can reach the cell and return within one
                shift (unary reachability constraint)
    constraints each team's assigned cells must fit into ``days`` daily tours,
                each no longer than ``shift_h`` hours (checked with a fast
                nearest-neighbour day schedule, a sufficient condition)
    search      backtracking with MRV variable ordering, least-added-time value
                ordering and forward checking.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .grid import Grid


@dataclass
class RouteConfig:
    speed_kmh: float = 3.0  # walking off-road
    drive_kmh: float = 20.0  # along mountain roads (when a road layer exists)
    shift_h: float = 8.0
    dwell_h: float = 1.5
    days: int = 5
    slope_factor: float = 1.5  # time multiplier added at maximum slope
    ga_pop: int = 40
    ga_gens: int = 60
    ga_mut: float = 0.3
    seed: int = 0


@dataclass
class TeamRoute:
    post: int
    cells: list[int]
    days: list[list[int]]  # cells visited per day, in order
    hours: float
    baseline_hours: float  # nearest-neighbour schedule, for comparison


@dataclass
class RoutePlan:
    feasible: bool
    assignment: dict[int, int]  # cell -> team index
    teams: list[TeamRoute]
    dropped: list[int] = field(default_factory=list)  # cells no team can reach
    csp_nodes: int = 0

    @property
    def total_hours(self) -> float:
        return float(sum(t.hours for t in self.teams))

    @property
    def baseline_hours(self) -> float:
        return float(sum(t.baseline_hours for t in self.teams))


class TravelModel:
    def __init__(
        self,
        grid: Grid,
        posts: np.ndarray,
        slope: np.ndarray | None,
        cfg: RouteConfig,
        road_dist_km: np.ndarray | None = None,
    ):
        self.grid = grid
        self.posts = np.asarray(posts, dtype=int)
        self.slope = np.zeros(grid.n_cells) if slope is None else np.asarray(slope, dtype=float)
        self.road = None if road_dist_km is None else np.asarray(road_dist_km, dtype=float)
        self.cfg = cfg

    def _walk(self, km, slope_a, slope_b):
        return km / self.cfg.speed_kmh * (1.0 + self.cfg.slope_factor * 0.5 * (slope_a + slope_b))

    def hours(self, a: int, b: int) -> float:
        km = self.grid.distance_km(a, b)
        t = self._walk(km, self.slope[a], self.slope[b])
        if self.road is not None:
            via = (
                self._walk(self.road[a], self.slope[a], self.slope[a])
                + km / self.cfg.drive_kmh
                + self._walk(self.road[b], self.slope[b], self.slope[b])
            )
            t = min(t, via)
        return float(t)

    def round_trip(self, post: int, cell: int) -> float:
        return 2 * self.hours(post, cell) + self.cfg.dwell_h

    def reachable_teams(self, cell: int) -> list[int]:
        return [t for t, p in enumerate(self.posts) if self.round_trip(p, cell) <= self.cfg.shift_h]

    def reachable_mask(self) -> np.ndarray:
        """Cells that at least one team can patrol in a single shift."""
        n = self.grid.n_cells
        r, c = np.divmod(np.arange(n), self.grid.n_cols)
        ok = np.zeros(n, dtype=bool)
        for p in self.posts:
            pr, pc = divmod(int(p), self.grid.n_cols)
            km = np.hypot(r - pr, c - pc) * self.grid.cell_km
            t = self._walk(km, self.slope, self.slope[p])
            if self.road is not None:
                via = (
                    self._walk(self.road[p], self.slope[p], self.slope[p])
                    + km / self.cfg.drive_kmh
                    + self._walk(self.road, self.slope, self.slope)
                )
                t = np.minimum(t, via)
            ok |= 2 * t + self.cfg.dwell_h <= self.cfg.shift_h
        return ok

    # ---- schedule decoding ---------------------------------------------------
    def split_days(self, post: int, order: list[int]) -> tuple[list[list[int]], float]:
        """Greedy decoder: walk the order, start a new day when the next cell
        would not allow returning to the post within the shift."""
        days: list[list[int]] = []
        total = 0.0
        cur: list[int] = []
        t = 0.0
        pos = post
        for cell in order:
            go = self.hours(pos, cell) + self.cfg.dwell_h
            back = self.hours(cell, post)
            if cur and t + go + back > self.cfg.shift_h:
                total += t + self.hours(pos, post)
                days.append(cur)
                cur, t, pos = [], 0.0, post
                go = self.hours(pos, cell) + self.cfg.dwell_h
            cur.append(cell)
            t += go
            pos = cell
        if cur:
            total += t + self.hours(pos, post)
            days.append(cur)
        return days, total

    def nearest_neighbour_order(self, post: int, cells: list[int]) -> list[int]:
        left = list(cells)
        order = []
        pos = post
        while left:
            nxt = min(left, key=lambda c: self.hours(pos, c))
            order.append(nxt)
            left.remove(nxt)
            pos = nxt
        return order

    def team_feasible(self, post: int, cells: list[int]) -> bool:
        if not cells:
            return True
        days, _ = self.split_days(post, self.nearest_neighbour_order(post, cells))
        return len(days) <= self.cfg.days


# ----------------------------------------------------------------------------- CSP
def solve_assignment(tm: TravelModel, cells: list[int], max_nodes: int = 20000) -> tuple[dict[int, int] | None, list[int], int]:
    """Backtracking CSP. Returns (assignment or None, unreachable cells, nodes)."""
    domains = {c: tm.reachable_teams(c) for c in cells}
    unreachable = [c for c, d in domains.items() if not d]
    vars_ = [c for c in cells if domains[c]]
    assign: dict[int, int] = {}
    loads: dict[int, list[int]] = {t: [] for t in range(len(tm.posts))}
    nodes = 0

    def consistent(team: int, cell: int) -> bool:
        return tm.team_feasible(int(tm.posts[team]), loads[team] + [cell])

    def backtrack(remaining: list[int]) -> bool:
        nonlocal nodes
        if not remaining:
            return True
        nodes += 1
        if nodes > max_nodes:
            return False
        # MRV: variable with fewest currently consistent values
        options = {c: [t for t in domains[c] if consistent(t, c)] for c in remaining}
        var = min(remaining, key=lambda c: len(options[c]))
        if not options[var]:
            return False  # forward check failed
        # least-added-time value ordering
        vals = sorted(options[var], key=lambda t: tm.round_trip(int(tm.posts[t]), var))
        rest = [c for c in remaining if c != var]
        for t in vals:
            assign[var] = t
            loads[t].append(var)
            if backtrack(rest):
                return True
            loads[t].remove(var)
            del assign[var]
        return False

    ok = backtrack(vars_)
    return (dict(assign) if ok else None), unreachable, nodes


# ----------------------------------------------------------------------------- GA
def _ox(a: list[int], b: list[int], rng: np.random.Generator) -> list[int]:
    """Order crossover (OX1) for permutations."""
    n = len(a)
    i, j = sorted(rng.choice(n, 2, replace=False))
    child = [None] * n
    child[i : j + 1] = a[i : j + 1]
    fill = [g for g in b if g not in child[i : j + 1]]
    k = 0
    for p in range(n):
        if child[p] is None:
            child[p] = fill[k]
            k += 1
    return child  # type: ignore[return-value]


def _mutate(p: list[int], rng: np.random.Generator) -> list[int]:
    p = list(p)
    i, j = sorted(rng.choice(len(p), 2, replace=False))
    if rng.random() < 0.5:
        p[i], p[j] = p[j], p[i]  # swap
    else:
        p[i : j + 1] = p[i : j + 1][::-1]  # inversion (2-opt move)
    return p


def ga_route(tm: TravelModel, post: int, cells: list[int], rng: np.random.Generator) -> tuple[list[int], float]:
    """Genetic algorithm over visiting orders; fitness = total walking hours
    (+ heavy penalty if more days are needed than available)."""
    if len(cells) <= 1:
        days, h = tm.split_days(post, cells)
        return list(cells), h
    cfg = tm.cfg

    def fitness(order: list[int]) -> float:
        days, h = tm.split_days(post, order)
        return h + 100.0 * max(0, len(days) - cfg.days)

    nn = tm.nearest_neighbour_order(post, cells)
    pop = [nn] + [list(rng.permutation(cells)) for _ in range(cfg.ga_pop - 1)]
    fit = [fitness(p) for p in pop]
    for _ in range(cfg.ga_gens):
        new = [pop[int(np.argmin(fit))]]  # elitism
        while len(new) < cfg.ga_pop:
            a, b = (pop[min(rng.choice(len(pop), 3, replace=False), key=lambda i: fit[i])] for _ in range(2))
            child = _ox(a, b, rng) if len(cells) > 2 else list(a)
            if rng.random() < cfg.ga_mut:
                child = _mutate(child, rng)
            new.append([int(c) for c in child])
        pop = new
        fit = [fitness(p) for p in pop]
    best = pop[int(np.argmin(fit))]
    return best, tm.split_days(post, best)[1]


# ----------------------------------------------------------------------------- facade
def plan_routes(tm: TravelModel, cells: list[int] | np.ndarray) -> RoutePlan:
    cells = [int(c) for c in cells]
    assignment, unreachable, nodes = solve_assignment(tm, cells)
    if assignment is None:
        return RoutePlan(False, {}, [], unreachable, nodes)
    rng = np.random.default_rng(tm.cfg.seed)
    teams = []
    for t, post in enumerate(tm.posts):
        mine = [c for c, tt in assignment.items() if tt == t]
        if not mine:
            continue
        _, base_h = tm.split_days(int(post), tm.nearest_neighbour_order(int(post), mine))
        order, h = ga_route(tm, int(post), mine, rng)
        days, _ = tm.split_days(int(post), order)
        teams.append(TeamRoute(int(post), mine, days, float(h), float(base_h)))
    return RoutePlan(True, assignment, teams, unreachable, nodes)


def default_posts(grid: Grid, weights: np.ndarray, n_posts: int, seed: int = 0, iters: int = 25) -> np.ndarray:
    """When real post locations are unknown: weighted k-means over cells with
    historical alerts, snapped to the nearest cell. Clearly an assumption."""
    rng = np.random.default_rng(seed)
    r, c = np.divmod(np.arange(grid.n_cells), grid.n_cols)
    pts = np.stack([r, c], 1).astype(float)
    w = np.asarray(weights, dtype=float) + 1e-9
    centers = pts[rng.choice(len(pts), n_posts, replace=False, p=w / w.sum())]
    for _ in range(iters):
        d = ((pts[:, None, :] - centers[None]) ** 2).sum(2)
        lab = d.argmin(1)
        for k in range(n_posts):
            m = lab == k
            if (w[m]).sum() > 0:
                centers[k] = (pts[m] * w[m, None]).sum(0) / w[m].sum()
    snapped = np.round(centers).astype(int)
    snapped[:, 0] = np.clip(snapped[:, 0], 0, grid.n_rows - 1)
    snapped[:, 1] = np.clip(snapped[:, 1], 0, grid.n_cols - 1)
    return np.unique(snapped[:, 0] * grid.n_cols + snapped[:, 1])
