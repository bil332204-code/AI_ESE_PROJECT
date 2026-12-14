"""Explainer animations for the ALERT-GSG project video (Manim Community).

Style: dark background, shapes and numbers that build up step by step,
calm pacing (in the spirit of math-explainer channels; no third-party
characters, music or branding are used).

All numbers shown come from outputs/results (simulation test worlds 21-30
and the real Hansen/UMD forest-loss experiment). Illustrations of the HMM
belief update are marked as illustrations on screen.

The 3D intro and planner and the real-data time-lapse are in alertgsg_video_3d.py
(S1Intro, S5Planner, S9InAction); S1Intro2D and S5Planner2D here are 2D fallbacks.

Render one scene at 1080p, 30 fps (no LaTeX needed):
    manim -r 1920,1080 --fps 30 video/alertgsg_video.py S1Intro
All scenes:
    manim -r 1920,1080 --fps 30 -a video/alertgsg_video.py
"""

from __future__ import annotations

import numpy as np
from manim import (
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UP,
    UL,
    UR,
    WHITE,
    Arrow,
    Circle,
    Create,
    CurvedArrow,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    GrowFromCenter,
    GrowFromEdge,
    Indicate,
    LaggedStart,
    Line,
    MoveAlongPath,
    Polygon,
    Rectangle,
    ReplacementTransform,
    RoundedRectangle,
    Scene,
    Square,
    Text,
    Transform,
    Triangle,
    ValueTracker,
    VGroup,
    Write,
    config,
    linear,
)

config.background_color = "#111418"

SERIF = "Liberation Serif"
SANS = "Inter"

INK = "#ECEFF1"
INK2 = "#9AA5AE"
FOREST = "#1E5A44"
FOREST_EDGE = "#2E7A5E"
OURS = "#58C4DD"  # ALERT-GSG
RECENT = "#F47230"
HOTSPOT = "#F2A600"
STATIC = "#00B894"
GREYBAR = "#6B7680"
ALERT = "#FFD34D"
RISK = "#FF4F8B"
DORMANT = "#6B8F7E"
DISPLACED = "#F2A600"
ACTIVE = "#FF4F8B"
BAD = "#FF6B5B"
GOOD = "#7BD389"


def T(s: str, size: float = 36, color: str = INK, font: str = SERIF, **kw) -> Text:
    return Text(s, font=font, font_size=size, color=color, **kw)


def S(s: str, size: float = 24, color: str = INK2, **kw) -> Text:
    return Text(s, font=SANS, font_size=size, color=color, **kw)


def forest_grid(rows: int, cols: int, size: float = 0.42, seed: int = 3) -> VGroup:
    rng = np.random.default_rng(seed)
    cells = VGroup()
    for _ in range(rows * cols):
        sq = Square(size, stroke_width=1, stroke_color=FOREST_EDGE, fill_color=FOREST, fill_opacity=0.55 + 0.35 * rng.random())
        cells.add(sq)
    cells.arrange_in_grid(rows, cols, buff=0.04)
    return cells


def hbars(rows: list[tuple[str, float, str]], origin=(-1.2, 1.2), width: float = 6.5, height: float = 0.46, gap: float = 0.34, max_v: float = 50.0):
    """Horizontal bars growing from x = origin[0]; row i at y = origin[1] - i*(height+gap).
    Bars and value labels are redrawn by updaters at absolute positions, so the
    group must NOT be moved after creation. Returns (group, updaters_holders, trackers)."""
    x0, y0 = origin
    group = VGroup()
    holders, trackers = [], []
    for i, (name, value, color) in enumerate(rows):
        y = y0 - i * (height + gap)
        if name == "ALERT-GSG":
            lab = Text(name, font=SANS, font_size=26, color=INK, weight="BOLD")
        else:
            lab = S(name, 24, INK2)
        lab.move_to([x0 - 0.25 - lab.width / 2, y, 0])
        tr = ValueTracker(0.0)
        bar = Rectangle(width=0.001, height=height, stroke_width=0, fill_color=color, fill_opacity=1).move_to([x0, y, 0], aligned_edge=LEFT)

        def upd(m, tr=tr, y=y, color=color):
            w = max(0.001, width * tr.get_value() / max_v)
            m.become(Rectangle(width=w, height=height, stroke_width=0, fill_color=color, fill_opacity=1).move_to([x0, y, 0], aligned_edge=LEFT))

        bar.add_updater(upd)
        val = S("", 24, INK)

        def vupd(m, tr=tr, y=y):
            w = width * tr.get_value() / max_v
            t = S(f"{tr.get_value():.1f}%", 24, INK)
            m.become(t.move_to([x0 + w + 0.2 + t.width / 2, y, 0]))

        val.add_updater(vupd)
        group.add(lab, bar, val)
        holders += [bar, val]
        trackers.append((tr, value))
    axis = Line([x0, y0 + height, 0], [x0, y0 - (len(rows) - 1) * (height + gap) - height, 0], color=GREYBAR, stroke_width=2)
    group.add(axis)
    return group, holders, trackers


# ============================================================================ 1
class S1Intro2D(Scene):
    """~30 s. Title, the forest, alerts appearing, the question, the team."""

    def construct(self):
        title = T("Patrolling without patrol data", 56)
        sub = T("Satellite alerts  →  forest patrol plans", 30, INK2)
        VGroup(title, sub).arrange(DOWN, buff=0.35)
        self.play(Write(title), run_time=2.2)
        self.play(FadeIn(sub, shift=0.2 * UP))
        self.wait(2.5)
        head = VGroup(title, sub)
        self.play(head.animate.scale(0.55).to_edge(UP, buff=0.35))

        grid = forest_grid(8, 16).shift(0.15 * DOWN)
        self.play(LaggedStart(*[FadeIn(c, scale=0.7) for c in grid], lag_ratio=0.004), run_time=2)
        rng = np.random.default_rng(11)
        centers = [(2, 3), (5, 11), (1, 12)]
        dots = VGroup()
        for _ in range(26):
            r0, c0 = centers[rng.integers(len(centers))]
            r = int(np.clip(r0 + rng.integers(-1, 2), 0, 7))
            c = int(np.clip(c0 + rng.integers(-1, 2), 0, 15))
            cell = grid[r * 16 + c]
            d = Dot(cell.get_center() + rng.uniform(-0.12, 0.12, 3) * np.array([1, 1, 0]), radius=0.055, color=ALERT)
            dots.add(d)
        for _ in range(6):  # isolated false alarms
            cell = grid[int(rng.integers(len(grid)))]
            dots.add(Dot(cell.get_center(), radius=0.05, color=WHITE, fill_opacity=0.0, stroke_width=2, stroke_color=WHITE))
        cap = S("Satellite deforestation alerts, week by week", 24).next_to(grid, DOWN, buff=0.3)
        self.play(FadeIn(cap))
        self.play(LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.08), run_time=4)
        self.wait(1)
        q = T("Where should the rangers go next week?", 40, ALERT).next_to(grid, DOWN, buff=0.3)
        self.play(ReplacementTransform(cap, q))
        self.wait(3)
        team = S("Bilal Ahmed  ·  Hamza Irfan  ·  Riyan Khalid", 24, INK2).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(team, shift=0.2 * UP))
        self.wait(4)
        self.play(FadeOut(VGroup(head, grid, dots, q, team)))


# ============================================================================ 2
class S2Problem(Scene):
    """~35 s. What planners need vs. what Pakistan has."""

    def construct(self):
        h = T("The problem", 44).to_edge(UP, buff=0.5)
        self.play(Write(h))

        # left: patrol records
        lt = T("AI patrol planners need…", 30).move_to([-3.6, 2.0, 0])
        papers = VGroup(*[RoundedRectangle(width=1.6, height=2.0, corner_radius=0.08, stroke_color=INK2, fill_color="#1b2127", fill_opacity=1).shift(i * 0.14 * (RIGHT + UP)) for i in range(4)])
        for p in papers:
            for k in range(5):
                p.add(Line(p.get_left() + 0.2 * RIGHT + (0.6 - 0.25 * k) * UP, p.get_right() + 0.2 * LEFT + (0.6 - 0.25 * k) * UP, stroke_width=1.5, color=GREYBAR))
        papers.move_to([-3.6, 0.1, 0])
        pl = S("years of ranger patrol records", 24).next_to(papers, DOWN, buff=0.3)
        self.play(FadeIn(lt), LaggedStart(*[FadeIn(p, shift=0.2 * UP) for p in papers], lag_ratio=0.2), FadeIn(pl))
        self.wait(2)
        cross = VGroup(Line(papers.get_corner(UL), papers.get_corner(DOWN + RIGHT), color=BAD, stroke_width=8), Line(papers.get_corner(UR), papers.get_corner(DOWN + LEFT), color=BAD, stroke_width=8))
        no = S("rarely available in usable form", 24, BAD).next_to(pl, DOWN, buff=0.15)
        self.play(Create(cross), FadeIn(no))
        self.wait(2.5)

        # right: satellites
        rt = T("…but satellites give us", 30).move_to([3.4, 2.0, 0])
        body = Rectangle(width=0.7, height=0.45, fill_color=INK2, fill_opacity=1, stroke_width=0)
        wing1 = Rectangle(width=0.9, height=0.3, fill_color=OURS, fill_opacity=0.8, stroke_width=0).next_to(body, LEFT, buff=0.08)
        wing2 = wing1.copy().next_to(body, RIGHT, buff=0.08)
        sat = VGroup(body, wing1, wing2).move_to([3.4, 1.0, 0])
        ground = Line([1.9, -0.9, 0], [4.9, -0.9, 0], color=FOREST_EDGE, stroke_width=6)
        beams = VGroup(*[DashedLine(sat.get_bottom(), [x, -0.85, 0], color=ALERT, stroke_width=2) for x in (2.6, 3.4, 4.2)])
        self.play(FadeIn(rt), FadeIn(sat, shift=0.3 * DOWN), Create(ground))
        self.play(LaggedStart(*[Create(b) for b in beams], lag_ratio=0.3))
        pros = S("free  ·  weekly  ·  every forest", 24, GOOD).move_to([3.4, -1.45, 0])
        self.play(FadeIn(pros))
        self.wait(1.5)
        cons = S("noisy  ·  delayed  ·  only shows the past", 22, BAD).move_to([3.4, -1.95, 0])
        self.play(FadeIn(cons))
        self.wait(3)

        idea = T("Idea: treat alerts as noisy, delayed glimpses of hidden offender activity", 28, ALERT).to_edge(DOWN, buff=0.45)
        self.play(Write(idea), run_time=2.5)
        self.wait(5)
        self.play(*[FadeOut(m) for m in self.mobjects])


# ============================================================================ 3
class S3HiddenStates(Scene):
    """~60 s. HMM states, belief update, displacement, delay."""

    def construct(self):
        h = T("A hidden Markov model, learned only from alerts", 40).to_edge(UP, buff=0.45)
        self.play(Write(h))

        names = [("Dormant", DORMANT), ("Displaced", DISPLACED), ("Active", ACTIVE)]
        pos = [np.array([-4.8, 0.9, 0]), np.array([-2.8, 2.1, 0]), np.array([-0.8, 0.9, 0])]
        circles = VGroup()
        for (n, c), p in zip(names, pos):
            circ = Circle(radius=0.78, color=c, fill_color=c, fill_opacity=0.18, stroke_width=4).move_to(p)
            circ.add(S(n, 19, INK).move_to(p))
            circles.add(circ)
        arrows = VGroup(
            CurvedArrow(pos[0] + 0.6 * RIGHT + 0.35 * UP, pos[1] + 0.65 * LEFT, angle=-0.6, color=INK2, stroke_width=3),
            CurvedArrow(pos[1] + 0.65 * RIGHT, pos[2] + 0.6 * LEFT + 0.35 * UP, angle=-0.6, color=INK2, stroke_width=3),
            CurvedArrow(pos[2] + 0.55 * LEFT + 0.35 * DOWN, pos[0] + 0.55 * RIGHT + 0.35 * DOWN, angle=-0.5, color=INK2, stroke_width=3),
        )
        hid = S("hidden: what offenders are doing in a 1 km cell", 22).next_to(circles, DOWN, buff=0.35)
        self.play(LaggedStart(*[GrowFromCenter(c) for c in circles], lag_ratio=0.3), run_time=2)
        self.play(*[Create(a) for a in arrows], FadeIn(hid))
        self.wait(2)

        # belief bars (right side)
        bt = S("belief (illustration)", 22).move_to([3.6, 2.35, 0])
        base_y = 0.0
        trackers = [ValueTracker(v) for v in (0.90, 0.07, 0.03)]
        xs = [2.6, 3.6, 4.6]
        bars = VGroup()
        for tr, x, (n, c) in zip(trackers, xs, names):
            b = Rectangle(width=0.6, height=0.01, stroke_width=0, fill_color=c, fill_opacity=0.9)

            def upd(m, tr=tr, x=x, c=c):
                hgt = max(0.01, 2.0 * tr.get_value())
                m.become(Rectangle(width=0.6, height=hgt, stroke_width=0, fill_color=c, fill_opacity=0.9).move_to([x, base_y, 0], aligned_edge=DOWN))

            b.add_updater(upd)
            bars.add(b)
        blabels = VGroup(*[S(n[:4] + ".", 18).move_to([x, -0.3, 0]) for x, (n, _) in zip(xs, names)])
        axis = Line([2.1, 0, 0], [5.1, 0, 0], color=GREYBAR, stroke_width=2)
        self.play(FadeIn(bt), Create(axis), FadeIn(bars), FadeIn(blabels))

        # observations: weeks
        obs_y = -1.9
        weeks = VGroup(*[RoundedRectangle(width=1.1, height=0.8, corner_radius=0.08, stroke_color=GREYBAR, stroke_width=2).move_to([-5.2 + 1.35 * i, obs_y, 0]) for i in range(6)])
        wl = VGroup(*[S(f"week {i + 1}", 16).next_to(w, DOWN, buff=0.08) for i, w in enumerate(weeks)])
        seen = S("seen: alerts in that cell", 22).next_to(weeks, UP, buff=0.15).align_to(weeks, LEFT)
        self.play(FadeIn(weeks), FadeIn(wl), FadeIn(seen))

        def alerts_in(w, n_hi, n_lo):
            g = VGroup()
            rng = np.random.default_rng(int(w.get_center()[0] * 100) % 97)
            for _ in range(n_hi):
                g.add(Dot(w.get_center() + rng.uniform(-0.3, 0.3, 3) * np.array([1, 0.6, 0]), radius=0.06, color=ALERT))
            for _ in range(n_lo):
                g.add(Dot(w.get_center() + rng.uniform(-0.3, 0.3, 3) * np.array([1, 0.6, 0]), radius=0.06, fill_opacity=0, stroke_width=2, stroke_color=WHITE))
            return g

        steps = [((0, 0), (0.93, 0.05, 0.02), None), ((0, 0), (0.94, 0.04, 0.02), None),
                 ((0, 1), (0.86, 0.11, 0.03), "a lone low-confidence alert: belief barely moves"),
                 ((0, 0), (0.91, 0.07, 0.02), None),
                 ((4, 0), (0.18, 0.27, 0.55), "a cluster of high-confidence alerts: now it moves"),
                 ((5, 1), (0.05, 0.15, 0.80), None)]
        note = None
        for i, ((nh, nl), target, msg) in enumerate(steps):
            g = alerts_in(weeks[i], nh, nl)
            anims = [Indicate(weeks[i], color=INK, scale_factor=1.05)]
            if len(g):
                anims.append(LaggedStart(*[GrowFromCenter(d) for d in g], lag_ratio=0.15))
            self.play(*anims, run_time=0.8)
            if msg:
                new = S(msg, 22, ALERT).move_to([0, -3.25, 0])
                self.play(FadeIn(new) if note is None else ReplacementTransform(note, new), *[tr.animate.set_value(v) for tr, v in zip(trackers, target)], run_time=1.4)
                note = new
                self.wait(2.2)
            else:
                self.play(*[tr.animate.set_value(v) for tr, v in zip(trackers, target)], run_time=0.8)
        self.wait(1.5)
        for b in bars:
            b.clear_updaters()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not h])

        # displacement on a 5x5 grid
        sub = T("Displacement: offenders move next door", 34).next_to(h, DOWN, buff=0.4)
        g5 = forest_grid(5, 5, size=0.75, seed=5).move_to([-2.5, -0.6, 0])
        self.play(FadeIn(sub), FadeIn(g5))
        centre = g5[12]
        self.play(centre.animate.set_fill(ACTIVE, opacity=0.85), run_time=1)
        patrol = Square(0.82, color=OURS, stroke_width=6).move_to(centre)
        self.play(Create(patrol))
        nxt = g5[13]
        arr = Arrow(centre.get_center(), nxt.get_center(), buff=0.1, color=WHITE, stroke_width=5)
        self.play(Create(arr), centre.animate.set_fill(FOREST, opacity=0.8), nxt.animate.set_fill(ACTIVE, opacity=0.85), run_time=1.5)
        txt = VGroup(
            S("The model's transitions depend on", 24, INK),
            S("alerts in the neighbouring cells,", 24, INK),
            S("so risk rises next to busy areas.", 24, INK),
            S("On real Hazara data, removing this", 22, INK2),
            S("coupling made predictions worse.", 22, INK2),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([3.3, -0.6, 0])
        self.play(LaggedStart(*[FadeIn(t, shift=0.1 * RIGHT) for t in txt], lag_ratio=0.25), run_time=2.5)
        self.wait(4)
        self.play(*[FadeOut(m) for m in [sub, g5, patrol, arr, txt]])

        # delay
        sub2 = T("Reporting delay: an empty week is not proof of nothing", 32).next_to(h, DOWN, buff=0.4)
        self.play(FadeIn(sub2))
        cols = VGroup()
        for i, (frac, lab) in enumerate([(1.0, "3 weeks ago"), (1.0, "2 weeks ago"), (0.4, "last week")]):
            box = Rectangle(width=1.5, height=2.2, stroke_color=INK2, stroke_width=2).move_to([-5.0 + 2.0 * i, -0.2, 0])
            fill = Rectangle(width=1.5, height=2.2 * frac, stroke_width=0, fill_color=OURS, fill_opacity=0.45).move_to(box.get_bottom(), aligned_edge=DOWN)
            pct = S(f"{int(frac * 100)}%", 24, INK).next_to(box, UP, buff=0.12)
            cols.add(VGroup(box, fill, pct, S(lab, 18).next_to(box, DOWN, buff=0.12)))
        cap = S("share of each week's alerts already published", 20, INK2).next_to(cols, UP, buff=0.25)
        self.play(FadeIn(cap), LaggedStart(*[FadeIn(c, shift=0.2 * UP) for c in cols], lag_ratio=0.3), run_time=2)
        expl = VGroup(
            S("A publication-mixture model in the HMM:", 21, INK),
            S("visible alerts keep their full weight;", 21, INK2),
            S("an incomplete, empty week counts little.", 21, INK2),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        expl.move_to([0.4 + expl.width / 2, -0.2, 0])
        self.play(FadeIn(expl, shift=0.1 * RIGHT))
        self.wait(5)
        self.play(*[FadeOut(m) for m in self.mobjects])


# ============================================================================ 4
class S4Pipeline(Scene):
    """~30 s. The full pipeline with the syllabus topic of each step."""

    def construct(self):
        h = T("From alerts to a weekly patrol plan", 42).to_edge(UP, buff=0.45)
        self.play(Write(h))
        steps = [
            ("Satellite alerts", "data", INK2),
            ("Fuzzy reliability", "fuzzy logic", GOOD),
            ("Alert HMM", "HMM · Bayes", ACTIVE),
            ("Stackelberg LP", "game theory · LP", OURS),
            ("CSP", "constraint satisfaction", HOTSPOT),
            ("Genetic algorithm", "evolutionary search", STATIC),
            ("Plan + explanation", "explainability", ALERT),
        ]
        boxes = VGroup()
        for name, topic, col in steps:
            r = RoundedRectangle(width=2.9, height=1.25, corner_radius=0.15, stroke_color=col, stroke_width=3, fill_color="#1a1f25", fill_opacity=1)
            t1 = S(name, 22, INK).move_to(r.get_center() + 0.18 * UP)
            t2 = S(topic, 17, col).move_to(r.get_center() + 0.28 * DOWN)
            boxes.add(VGroup(r, t1, t2))
        VGroup(*boxes[:4]).arrange(RIGHT, buff=0.55).move_to([0, 0.9, 0])
        # second row runs right-to-left so CSP sits directly under the LP
        for k, b in enumerate(boxes[4:]):
            b.move_to([boxes[3].get_center()[0] - k * (boxes[3].width + 0.55), -1.3, 0])
        arrows = VGroup()
        for a, b in zip(boxes[:3], boxes[1:4]):
            arrows.add(Arrow(a.get_right(), b.get_left(), buff=0.06, stroke_width=4, color=INK2))
        arrows.add(Arrow(boxes[3].get_bottom(), boxes[4].get_top(), buff=0.08, stroke_width=4, color=INK2))
        for a, b in zip(boxes[4:6], boxes[5:7]):
            arrows.add(Arrow(a.get_left(), b.get_right(), buff=0.06, stroke_width=4, color=INK2))
        self.play(FadeIn(boxes[0], shift=0.2 * UP))
        for i in range(1, 7):
            self.play(Create(arrows[i - 1]), FadeIn(boxes[i], shift=0.2 * UP), run_time=0.9)
            self.wait(1.4)
        own = S("HMM, fuzzy system, CSP and GA written by the team in Python  ·  LP solved with HiGHS", 20, INK2).to_edge(DOWN, buff=0.5)
        self.play(FadeIn(own))
        # data flowing through the pipeline: one glowing packet per arrow, twice
        for _ in range(2):
            packets = [Dot(a.get_start(), radius=0.09, color=ALERT) for a in arrows]
            self.play(
                LaggedStart(*[MoveAlongPath(p, Line(a.get_start(), a.get_end())) for p, a in zip(packets, arrows)], lag_ratio=0.35),
                run_time=3.2,
            )
            self.play(*[FadeOut(p) for p in packets], run_time=0.3)
        self.wait(1.5)
        self.play(*[FadeOut(m) for m in self.mobjects])


# ============================================================================ 5
class S5Planner2D(Scene):
    """~40 s. Risk map -> K cells -> randomisation question -> routes."""

    def construct(self):
        h = T("Planning: which cells, and how to get there", 40).to_edge(UP, buff=0.45)
        self.play(Write(h))
        rows, cols = 9, 15
        rng = np.random.default_rng(4)
        field = np.zeros((rows, cols))
        for (r0, c0, a) in [(2, 3, 1.0), (6, 10, 0.8), (3, 12, 0.6), (7, 4, 0.35)]:
            rr, cc = np.mgrid[0:rows, 0:cols]
            field += a * np.exp(-((rr - r0) ** 2 + (cc - c0) ** 2) / 2.5)
        field += 0.05 * rng.random((rows, cols))
        field /= field.max()
        grid = VGroup()
        for r in range(rows):
            for c in range(cols):
                v = field[r, c]
                sq = Square(0.42, stroke_width=1, stroke_color=FOREST_EDGE, fill_color=FOREST, fill_opacity=0.75)
                grid.add(sq)
        grid.arrange_in_grid(rows, cols, buff=0.04).move_to([-1.6, -0.5, 0])
        self.play(FadeIn(grid))
        cap = S("risk for next week from the HMM", 22).next_to(grid, DOWN, buff=0.2)
        heat = [grid[r * cols + c].animate.set_fill(RISK, opacity=0.1 + 0.85 * field[r, c] ** 1.4) for r in range(rows) for c in range(cols)]
        self.play(*heat, FadeIn(cap), run_time=2)
        self.wait(1.5)

        order = np.argsort(-field.ravel())[:6]
        picks = VGroup(*[Square(0.46, color=OURS, stroke_width=6).move_to(grid[i]) for i in order])
        side = VGroup(S("Risk-ranked plan", 26, OURS), S("K = 6 cells per week", 22, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([4.6, 1.6, 0])
        self.play(LaggedStart(*[Create(p) for p in picks], lag_ratio=0.2), FadeIn(side), run_time=2)
        self.wait(2.5)

        order12 = np.argsort(-field.ravel())[:12]
        probs = np.clip(1.15 * field.ravel()[order12] ** 0.6, 0.25, 0.85)
        probs = probs * 6 / probs.sum()
        rand = VGroup(*[Square(0.46, color=OURS, stroke_width=2 + 5 * p, stroke_opacity=min(1.0, 0.35 + p)).move_to(grid[i]) for i, p in zip(order12, probs)])
        side2 = VGroup(S("Randomised Stackelberg", 26, OURS), S("spread coverage so offenders", 22, INK), S("cannot predict patrols", 22, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([4.6, 0.0, 0])
        self.play(ReplacementTransform(picks, rand), FadeIn(side2), run_time=1.6)
        self.wait(2.5)
        verdict = VGroup(S("Tested on 30 paired runs:", 22, INK2), S("it did not prevent more logging", 22, BAD), S("→ default: risk-ranked", 22, GOOD)).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([4.6, -1.7, 0])
        self.play(FadeIn(verdict))
        self.wait(3.5)
        picks2 = VGroup(*[Square(0.46, color=OURS, stroke_width=6).move_to(grid[i]) for i in order])
        self.play(ReplacementTransform(rand, picks2), FadeOut(side2), FadeOut(verdict), FadeOut(side))

        posts = VGroup(*[Triangle(color="#D4AF37", fill_color="#D4AF37", fill_opacity=1).scale(0.16).move_to(grid[i]) for i in (4 * cols + 1, 8 * cols + 8, 1 * cols + 14)])
        self.play(LaggedStart(*[GrowFromCenter(p) for p in posts], lag_ratio=0.2))
        routes = VGroup()
        teams = [(posts[0], [order[0], order[1]]), (posts[1], [order[2], order[3]]), (posts[2], [order[4], order[5]])]
        for post, cells in teams:
            pts = [post.get_center()] + [grid[i].get_center() for i in cells] + [post.get_center()]
            for a, b in zip(pts[:-1], pts[1:]):
                routes.add(DashedLine(a, b, color=WHITE, stroke_width=3, dash_length=0.08))
        rtxt = VGroup(
            S("CSP: assign cells to ranger teams", 22, HOTSPOT),
            S("8-hour shifts · 5 days · terrain", 20, INK2),
            S("GA: order the visits", 22, STATIC),
            S("416 / 416 weekly plans feasible", 20, INK2),
            S("never longer than a greedy route", 20, INK2),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([4.45, 0.2, 0])
        self.play(LaggedStart(*[Create(r) for r in routes], lag_ratio=0.15), FadeIn(rtxt), run_time=3)
        self.wait(5)
        self.play(*[FadeOut(m) for m in self.mobjects])


# ============================================================================ 6
class S6Protocol(Scene):
    """~30 s. Validation vs test worlds, and no look-ahead."""

    def construct(self):
        h = T("A fair test", 44).to_edge(UP, buff=0.45)
        self.play(Write(h))
        worlds = VGroup(*[Square(0.34, stroke_width=0, fill_opacity=1, fill_color=(GREYBAR if i < 10 else (HOTSPOT if i < 20 else OURS))) for i in range(30)]).arrange(RIGHT, buff=0.08).move_to([0, 1.6, 0])
        self.play(LaggedStart(*[FadeIn(w, scale=0.5) for w in worlds], lag_ratio=0.03), run_time=1.6)
        labels = VGroup(
            S("worlds 1–10: choose settings", 20, INK2).next_to(worlds[4], DOWN, buff=0.25),
            S("11–20: second check", 20, HOTSPOT).next_to(worlds[14], DOWN, buff=0.25),
            S("21–30: final test, never touched before", 20, OURS).next_to(worlds[24], DOWN, buff=0.25),
        )
        for l in labels:
            self.play(FadeIn(l), run_time=0.8)
            self.wait(1.2)

        line = Line([-6, -1.4, 0], [6, -1.4, 0], color=INK2, stroke_width=2)
        ticks = VGroup(*[Line([x, -1.5, 0], [x, -1.3, 0], color=INK2, stroke_width=2) for x in np.linspace(-6, 6, 25)])
        self.play(Create(line), FadeIn(ticks))
        cut = ValueTracker(-2.0)
        known = Rectangle(width=4, height=0.5, stroke_width=0, fill_color=OURS, fill_opacity=0.25)
        known.add_updater(lambda m: m.become(Rectangle(width=cut.get_value() + 6, height=0.5, stroke_width=0, fill_color=OURS, fill_opacity=0.25).move_to([-6, -1.4, 0], aligned_edge=LEFT)))
        nxt = Rectangle(width=0.5, height=0.5, stroke_width=0, fill_color=ALERT, fill_opacity=0.6)
        nxt.add_updater(lambda m: m.move_to([cut.get_value() + 0.25, -1.4, 0]))
        kl = S("alerts published before the decision", 20, OURS)
        kl.add_updater(lambda m: m.move_to([(cut.get_value() - 6) / 2, -2.0, 0]))
        nl = S("score on the next week", 20, ALERT)
        nl.add_updater(lambda m: m.move_to([cut.get_value() + 1.8, -0.85, 0]))
        self.play(FadeIn(known), FadeIn(nxt), FadeIn(kl), FadeIn(nl))
        self.play(cut.animate.set_value(2.5), run_time=4, rate_func=linear)
        rule = S("Same data, same budget, same limits for every method  ·  no look-ahead", 22, INK).to_edge(DOWN, buff=0.45)
        self.play(FadeIn(rule))
        self.wait(4)
        for m in (known, nxt, kl, nl):
            m.clear_updaters()
        self.play(*[FadeOut(m) for m in self.mobjects])


# ============================================================================ 7
class S7Results(Scene):
    """~65 s. Simulation, real Hazara, Diamer failure, honest findings."""

    def grow(self, rows, title, sub, max_v=50.0):
        t = T(title, 40).to_edge(UP, buff=0.45)
        st = S(sub, 22).next_to(t, DOWN, buff=0.2)
        top = 1.3 if len(rows) > 3 else 0.9
        group, holders, trackers = hbars(rows, origin=(-1.0, top), max_v=max_v)
        self.play(FadeIn(t), FadeIn(st))
        self.add(group)
        self.play(*[tr.animate.set_value(v) for tr, v in trackers], run_time=2.5)
        return VGroup(t, st, group), holders

    def construct(self):
        sim = [("ALERT-GSG", 40.2, OURS), ("Recent alerts (4 wk)", 36.4, RECENT), ("Hotspot (all history)", 18.0, HOTSPOT), ("Static Stackelberg", 15.9, STATIC), ("Random", 1.4, GREYBAR)]
        g1, holders = self.grow(sim, "Future alerts covered", "realistic simulated world · 10 unseen test worlds · K = 6 of 576 cells")
        win = VGroup(S("best in 10 of 10 worlds", 24, GOOD), S("calibration (Brier skill): 0.136 vs 0.074", 22, INK2)).arrange(DOWN, aligned_edge=LEFT, buff=0.15).to_edge(DOWN, buff=0.45)
        self.play(FadeIn(win))
        self.wait(5)
        for b in holders:
            b.clear_updaters()
        self.play(FadeOut(g1), FadeOut(win))

        real = [("ALERT-GSG", 29.2, OURS), ("Recent loss (2 yrs)", 27.7, RECENT), ("Hotspot (all past loss)", 18.0, HOTSPOT), ("Static Stackelberg", 13.5, STATIC), ("Random", 0.4, GREYBAR)]
        g2, holders = self.grow(real, "Real forest loss, Hazara (2009–2024)", "Hansen/UMD satellite data · each year planned only from earlier years · K = 50 cells", max_v=40.0)
        note = VGroup(S("best overall, and far better calibrated", 24, GOOD), S("but only +1.5 points over recent loss: within noise", 22, INK2)).arrange(DOWN, aligned_edge=LEFT, buff=0.15).to_edge(DOWN, buff=0.45)
        self.play(FadeIn(note))
        self.wait(5)
        for b in holders:
            b.clear_updaters()
        self.play(FadeOut(g2), FadeOut(note))

        dia = [("Hotspot (all past loss)", 15.5, HOTSPOT), ("Recent loss (2 yrs)", 9.0, RECENT), ("ALERT-GSG", 7.6, OURS)]
        g3, holders = self.grow(dia, "Failure case: Diamer (2006–2011)", "very little loss (≈115 ha), recurring in the same few cells", max_v=20.0)
        why = S("a long-memory hotspot rule beats our 3-year memory", 24, BAD).to_edge(DOWN, buff=0.55)
        self.play(FadeIn(why))
        self.wait(5)
        for b in holders:
            b.clear_updaters()
        self.play(FadeOut(g3), FadeOut(why))

        t = T("Two honest findings", 38).to_edge(UP, buff=0.45)
        self.play(FadeIn(t))
        f1 = VGroup(S("When offenders react to patrols", 26, INK), S("logging prevented: 33.4% (ours) vs 34.1% (recent alerts)  →  a tie", 22, INK2)).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([0, 1.3, 0])
        self.play(FadeIn(f1, shift=0.1 * UP))
        self.wait(4)
        f2 = S("Randomised Stackelberg patrols vs risk-ranked (30 paired runs)", 26, INK).move_to([0, 0.0, 0])
        axis = Line([-4, -1.3, 0], [4, -1.3, 0], color=INK2, stroke_width=2)
        x = lambda v: -4 + (v + 10) * 8 / 14  # noqa: E731  maps -10..+4 points to the axis
        zero = DashedLine([x(0), -1.75, 0], [x(0), -0.85, 0], color=INK, stroke_width=2)
        zl = S("0", 20, INK).next_to(zero, DOWN, buff=0.1)
        ci = Line([x(-7.4), -1.3, 0], [x(0.5), -1.3, 0], color=BAD, stroke_width=10)
        pt = Dot([x(-3.3), -1.3, 0], radius=0.12, color=WHITE)
        lab = S("−3.3 points (95% CI −7.4 to +0.5)", 22, BAD).next_to(ci, UP, buff=0.2)
        self.play(FadeIn(f2), Create(axis), Create(zero), FadeIn(zl))
        self.play(GrowFromCenter(ci), GrowFromCenter(pt), FadeIn(lab))
        concl = S("randomising did not help against offenders who react to what they see", 22, INK2).to_edge(DOWN, buff=0.5)
        self.play(FadeIn(concl))
        self.wait(6)
        self.play(*[FadeOut(m) for m in self.mobjects])


# ============================================================================ 8
class S8Conclusion(Scene):
    """~30 s. Takeaways, limits, link."""

    def construct(self):
        h = T("What we learned", 44).to_edge(UP, buff=0.5)
        self.play(Write(h))
        pts = VGroup(
            S("✓  Free satellite data can replace missing patrol records for planning", 24, INK),
            S("✓  A hidden-state model beats alert-count rules and is better calibrated", 24, INK),
            S("✗  Randomised Stackelberg patrols did not pay off in our tests", 24, INK),
            S("!  Real data here is yearly; weekly real alerts and field tests are next", 24, INK),
            S("!  Covering alerts is a proxy: we make no claim of real deterrence", 24, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([0, 0.2, 0])
        for p in pts:
            self.play(FadeIn(p, shift=0.15 * RIGHT), run_time=0.8)
            self.wait(1.6)
        link = S("github.com/bil332204-code/AI_ESE_PROJECT", 24, OURS).to_edge(DOWN, buff=0.5)
        self.play(FadeIn(link))
        self.wait(5)
        self.play(*[FadeOut(m) for m in self.mobjects])
