"""3D versions of the remaining ALERT-GSG video scenes (Manim Community).

  S2Problem     archives collapse; satellite scan beam over a 3D forest
  S3HMM         state spheres + falling alerts + 3D belief bars;
                displacement (pillar collapses, rises next door); delay tanks
  S6Protocol    30 mini-worlds; conveyor of weeks through a decision wall
  S7Results     3D bar charts (simulation, real Hazara, real Diamer) + findings
  S8Conclusion  camera rises over the protected forest; takeaways

All numbers come from outputs/results (see VIDEO_GUIDE.md).
    manim -r 1920,1080 --fps 30 video/alertgsg_video_3d_part2.py S2Problem
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (
    DEGREES,
    DOWN,
    IN,
    LEFT,
    OUT,
    PI,
    RIGHT,
    UP,
    WHITE,
    Cone,
    Create,
    Dot3D,
    FadeIn,
    FadeOut,
    GrowFromCenter,
    GrowFromEdge,
    LaggedStart,
    Line,
    MoveAlongPath,
    Polygon,
    Prism,
    Rectangle,
    Sphere,
    Surface,
    Text,
    ThreeDScene,
    ValueTracker,
    VGroup,
    VMobject,
    Write,
    config,
    interpolate_color,
    linear,
    smooth,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alertgsg_video_3d import (  # noqa: E402
    ALERT,
    FOREST_HIGH,
    FOREST_LOW,
    GOLD,
    INK,
    INK2,
    LOSS,
    OURS,
    RECENT,
    RISK,
    C,
    S,
    T,
    hills,
)

config.background_color = "#111418"
HOTSPOT = "#F2A600"
STATIC = "#00B894"
GREYBAR = "#6B7680"
DORMANT = "#6B8F7E"
DISPLACED = "#F2A600"
ACTIVE = "#FF4F8B"
BAD = "#FF6B5B"
GOOD = "#7BD389"


def board(mob, pos):
    """Stand a flat text up so it faces a camera looking from -y (theta = -90 deg)."""
    mob.rotate(PI / 2, axis=RIGHT)
    return mob.move_to(pos)


def terrain(u=(-3.6, 3.6), v=(-2.4, 2.4), res=(30, 20), scale=1.0):
    surf = Surface(lambda a, b: np.array([a, b, scale * hills(a, b)]), u_range=list(u), v_range=list(v), resolution=res)
    for f in surf:
        z = f.get_center()[2]
        f.set_fill(interpolate_color(C(FOREST_LOW), C(FOREST_HIGH), min(1.0, max(0.0, z / 0.9))), opacity=1).set_stroke(color=C("#163E30"), width=0.4, opacity=0.7)
    return surf


def trees(n, seed, xr=(-3.3, 3.3), yr=(-2.2, 2.2), scale=1.0):
    rng = np.random.default_rng(seed)
    g = VGroup()
    for _ in range(n):
        x, y = rng.uniform(*xr), rng.uniform(*yr)
        c = Cone(base_radius=0.1, height=0.3, direction=OUT, resolution=(6, 1), fill_color=C("#2E8B57"), fill_opacity=1, stroke_width=0)
        g.add(c.move_to([x, y, scale * hills(x, y) + 0.15]))
    return g


def fixed(scene, *mobs):
    """Register screen-space (HUD) text, then hide it until it is animated in."""
    scene.add_fixed_in_frame_mobjects(*mobs)
    scene.remove(*mobs)
    return mobs[0] if len(mobs) == 1 else mobs


def arc3d(p0, p1, lift=0.8):
    mid = (np.array(p0) + np.array(p1)) / 2 + np.array([0, 0, lift])
    m = VMobject(stroke_color=C(INK2), stroke_width=3, stroke_opacity=0.7)
    m.set_points_smoothly([np.array(p0), mid, np.array(p1)])
    return m


# ============================================================================ 2
class S2Problem(ThreeDScene):
    """~30 s."""

    def construct(self):
        self.set_camera_orientation(phi=68 * DEGREES, theta=-70 * DEGREES, zoom=0.95, frame_center=[0, 0, 1.0])
        head = fixed(self, T("The problem", 46).to_edge(UP, buff=0.45))
        self.play(Write(head))

        # archive shelves full of patrol files
        files = VGroup()
        rng = np.random.default_rng(1)
        for shelf in range(3):
            for k in range(9):
                h = rng.uniform(0.55, 0.8)
                files.add(Prism(dimensions=[0.18, 0.5, h], fill_color=C(interpolate_color(C("#C9B38A"), C("#8D7B5A"), rng.random())), fill_opacity=1, stroke_width=0.5, stroke_color=C("#3A3226")).move_to([-1.0 + 0.22 * k, 0, 0.1 + 1.0 * shelf + h / 2]))
        boards = VGroup(*[Prism(dimensions=[2.3, 0.6, 0.06], fill_color=C("#5A4632"), fill_opacity=1, stroke_width=0).move_to([-0.12, 0, 1.0 * s + 0.07]) for s in range(3)])
        cap1 = fixed(self, S("AI patrol planners learn from years of ranger patrol records…", 26, INK).to_edge(DOWN, buff=0.5))
        self.play(FadeIn(boards), LaggedStart(*[GrowFromEdge(f, IN) for f in files], lag_ratio=0.02), FadeIn(cap1), run_time=2.5)
        self.begin_ambient_camera_rotation(rate=0.12)
        self.wait(1.5)
        cap2 = fixed(self, S("…which most forest departments in Pakistan do not have", 26, BAD).to_edge(DOWN, buff=0.5))
        self.play(
            LaggedStart(*[f.animate.shift(OUT * rng.uniform(1.5, 3)).rotate(rng.uniform(-2, 2), axis=RIGHT).set_opacity(0) for f in files], lag_ratio=0.015),
            FadeOut(cap1), FadeIn(cap2), run_time=2.5,
        )
        self.play(FadeOut(boards), run_time=0.6)
        self.stop_ambient_camera_rotation()
        self.remove(files)

        # satellite scanning a forest
        self.move_camera(phi=62 * DEGREES, theta=-60 * DEGREES, zoom=1.0, frame_center=[0, 0, 0.9], run_time=0.8)
        land = terrain()
        tr = trees(36, 4)
        cap3 = fixed(self, S("But satellites scan every forest, every week, for free", 26, GOOD).to_edge(DOWN, buff=0.5))
        self.play(FadeOut(cap2), FadeIn(land), FadeIn(cap3), run_time=1.2)
        self.play(LaggedStart(*[GrowFromCenter(t) for t in tr], lag_ratio=0.02), run_time=1.2)
        body = Prism(dimensions=[0.3, 0.2, 0.18], fill_color=C("#C9D1D9"), fill_opacity=1, stroke_width=0)
        w1 = Prism(dimensions=[0.5, 0.03, 0.16], fill_color=C(OURS), fill_opacity=1, stroke_width=0).shift(0.42 * LEFT)
        w2 = w1.copy().shift(0.84 * RIGHT)
        sat = VGroup(body, w1, w2).move_to([-4.2, 0.0, 2.3])
        sx = ValueTracker(-4.2)
        sat.add_updater(lambda m: m.move_to([sx.get_value(), 0.0, 2.3]))

        def beam_poly():
            x = sx.get_value()
            return Polygon([x, 0, 2.2], [x - 0.6, -2.4, 0.05], [x + 0.6, -2.4, 0.05], [x + 0.6, 2.4, 0.05], [x - 0.6, 2.4, 0.05], [x, 0, 2.2], stroke_width=0, fill_color=C(ALERT), fill_opacity=0.12)

        beam = beam_poly()
        beam.add_updater(lambda m: m.become(beam_poly()))
        self.add(sat, beam)
        real_spots = [(-2.0, 0.8), (-1.6, 1.1), (1.5, -0.8), (1.9, -1.1), (0.3, 1.6)]
        false_spots = [(-0.6, -1.5), (2.6, 1.4), (-2.9, -0.4)]
        self.begin_ambient_camera_rotation(rate=0.06)
        alerts, falses = VGroup(), VGroup()
        for x, y in real_spots:
            alerts.add(Dot3D([x, y, hills(x, y) + 0.1], radius=0.08, color=C(ALERT), resolution=(6, 6)))
        for x, y in false_spots:
            falses.add(Dot3D([x, y, hills(x, y) + 0.1], radius=0.07, color=WHITE, resolution=(6, 6)))
        self.play(sx.animate.set_value(4.2), LaggedStart(*[FadeIn(a, scale=2) for a in [*alerts, *falses]], lag_ratio=0.3), run_time=4.5, rate_func=linear)
        sat.clear_updaters()
        beam.clear_updaters()
        self.play(FadeOut(sat), FadeOut(beam), run_time=0.5)
        cap4 = fixed(self, S("…but alerts are noisy (false alarms), delayed, and only show the past", 26, BAD).to_edge(DOWN, buff=0.5))
        self.play(FadeOut(cap3), FadeIn(cap4))
        for _ in range(2):
            self.play(falses.animate.set_opacity(0.1), run_time=0.35)
            self.play(falses.animate.set_opacity(1.0), run_time=0.35)
        self.play(FadeOut(falses), run_time=0.6)
        idea = fixed(self, S("Idea: treat alerts as noisy, delayed glimpses of hidden offender activity", 28, ALERT).to_edge(DOWN, buff=0.5))
        self.play(FadeOut(cap4), FadeIn(idea))
        self.wait(4)
        self.stop_ambient_camera_rotation()
        self.play(*[FadeOut(m) for m in [land, tr, alerts, idea, head]])


# ============================================================================ 3
class S3HMM(ThreeDScene):
    """~55 s."""

    def construct(self):
        self.set_camera_orientation(phi=66 * DEGREES, theta=-72 * DEGREES, zoom=0.85, frame_center=[0.3, 0, 1.7])
        head = fixed(self, T("A hidden Markov model, learned only from alerts", 40).to_edge(UP, buff=0.4))
        self.play(Write(head))

        # one forest cell with a column of light
        land = terrain(u=(-3.0, 3.0), v=(-2.0, 2.0), res=(24, 16), scale=0.5)
        cell_xy = (-1.4, -0.2)
        cz = 0.5 * hills(*cell_xy)
        column = Prism(dimensions=[0.6, 0.6, 3.0], fill_color=C(OURS), fill_opacity=0.08, stroke_color=C(OURS), stroke_width=1.5).move_to([cell_xy[0], cell_xy[1], cz + 1.5])
        self.play(FadeIn(land), run_time=1.2)
        self.play(FadeIn(column), run_time=0.8)

        # three hidden states floating above
        pos = [np.array([-0.4, 0.6, 2.6]), np.array([1.0, 1.4, 3.3]), np.array([2.4, 0.6, 2.6])]
        cols = [DORMANT, DISPLACED, ACTIVE]
        names = ["Dormant", "Displaced", "Active"]
        spheres = VGroup(*[Sphere(radius=0.34, resolution=(12, 12)).set_color(C(c)).set_opacity(0.85).move_to(p) for p, c in zip(pos, cols)])
        labels = VGroup(*[board(S(n, 22, INK), p + np.array([0, -0.45, -0.55])) for n, p in zip(names, pos)])
        arcs = [arc3d(pos[0], pos[1]), arc3d(pos[1], pos[2]), arc3d(pos[2], pos[0], lift=-0.4)]
        cap = fixed(self, S("Hidden: what offenders are doing in this 1 km cell", 24, INK).to_edge(DOWN, buff=0.5))
        self.play(LaggedStart(*[GrowFromCenter(s) for s in spheres], lag_ratio=0.25), FadeIn(labels), FadeIn(cap), run_time=1.8)
        self.play(*[Create(a) for a in arcs], run_time=1.2)
        pulses = [Dot3D(a.get_start(), radius=0.06, color=WHITE, resolution=(6, 6)) for a in arcs]
        self.add(*pulses)
        self.play(*[MoveAlongPath(p, a) for p, a in zip(pulses, arcs)], run_time=1.6, rate_func=linear)
        self.remove(*pulses)
        self.begin_ambient_camera_rotation(rate=0.05)

        # belief bars next to the cell
        bx = [1.6, 2.05, 2.5]
        trk = [ValueTracker(v) for v in (0.9, 0.07, 0.03)]
        bars = VGroup()
        for x, c, t in zip(bx, cols, trk):
            b = Prism(dimensions=[0.35, 0.35, 0.01], fill_color=C(c), fill_opacity=0.95, stroke_width=0)

            def up(m, x=x, c=c, t=t):
                h = max(0.02, 2.2 * t.get_value())
                m.become(Prism(dimensions=[0.35, 0.35, h], fill_color=C(c), fill_opacity=0.95, stroke_width=0).move_to([x, -1.2, 0.4 + h / 2]))

            b.add_updater(up)
            bars.add(b)
        btitle = board(S("belief (illustration)", 20, INK2), [2.05, -1.5, 0.1])
        cap2 = fixed(self, S("Seen: alerts falling on the cell, week by week", 24, INK).to_edge(DOWN, buff=0.5))
        self.play(FadeIn(bars), FadeIn(btitle), FadeOut(cap), FadeIn(cap2))

        def rain(n, color, wide=0.22):
            drops = VGroup()
            r = np.random.default_rng(n * 7)
            for _ in range(n):
                x = cell_xy[0] + r.uniform(-wide, wide)
                y = cell_xy[1] + r.uniform(-wide, wide)
                drops.add(Dot3D([x, y, 3.4], radius=0.06, color=C(color), resolution=(6, 6)))
            return drops

        steps = [
            (0, None, (0.93, 0.05, 0.02), None),
            (1, WHITE, (0.86, 0.11, 0.03), "A lone low-confidence alert: the belief barely moves"),
            (0, None, (0.91, 0.07, 0.02), None),
            (5, ALERT, (0.18, 0.27, 0.55), "A cluster of high-confidence alerts: now it moves"),
            (6, ALERT, (0.05, 0.15, 0.80), None),
        ]
        note = cap2
        for n, colr, target, msg in steps:
            anims = [t.animate.set_value(v) for t, v in zip(trk, target)]
            if n:
                drops = rain(n, colr)
                self.add(drops)
                self.play(*[d.animate.move_to([d.get_center()[0], d.get_center()[1], cz + 0.08]) for d in drops], run_time=0.9, rate_func=smooth)
                self.play(*anims, FadeOut(drops), run_time=1.0)
            else:
                self.play(*anims, run_time=0.8)
            if msg:
                new = fixed(self, S(msg, 24, ALERT).to_edge(DOWN, buff=0.5))
                self.play(FadeOut(note), FadeIn(new))
                note = new
                self.wait(1.6)
        hi = spheres[2].copy().set_opacity(0.4).scale(1.6)
        self.play(FadeIn(hi), run_time=0.6)
        self.play(FadeOut(hi), run_time=0.6)
        self.wait(0.8)
        self.stop_ambient_camera_rotation()
        for b in bars:
            b.clear_updaters()
        self.play(*[FadeOut(m) for m in [land, column, spheres, labels, *arcs, bars, btitle, note]])

        # ---- displacement on a grid of tiles
        self.move_camera(phi=60 * DEGREES, theta=-65 * DEGREES, zoom=0.95, frame_center=[0, 0, 0.4], run_time=0.8)
        sub = fixed(self, T("Displacement: offenders move next door", 32).next_to(head, DOWN, buff=0.25))
        tiles = VGroup()
        for i in range(7):
            for j in range(5):
                tiles.add(Prism(dimensions=[0.9, 0.9, 0.12], fill_color=C(FOREST_LOW), fill_opacity=1, stroke_color=C("#2E7A5E"), stroke_width=1).move_to([-3.0 + i, -2.0 + j, 0.06]))
        self.play(FadeIn(sub), LaggedStart(*[GrowFromEdge(t, IN) for t in tiles], lag_ratio=0.01), run_time=1.5)
        a = np.array([0.0, 0.0, 0.0])
        b = np.array([1.0, 0.0, 0.0])
        h = ValueTracker(1.4)
        hb = ValueTracker(0.0)
        pil = Prism(dimensions=[0.7, 0.7, 1.4], fill_color=C(ACTIVE), fill_opacity=0.9, stroke_width=0).move_to(a + np.array([0, 0, 0.82]))
        pil.add_updater(lambda m: m.become(Prism(dimensions=[0.7, 0.7, max(0.02, h.get_value())], fill_color=C(ACTIVE), fill_opacity=0.9, stroke_width=0).move_to(a + np.array([0, 0, 0.12 + max(0.02, h.get_value()) / 2]))))
        pil2 = Prism(dimensions=[0.7, 0.7, 0.02], fill_color=C(ACTIVE), fill_opacity=0.9, stroke_width=0).move_to(b)
        pil2.add_updater(lambda m: m.become(Prism(dimensions=[0.7, 0.7, max(0.02, hb.get_value())], fill_color=C(ACTIVE), fill_opacity=0.9, stroke_width=0).move_to(b + np.array([0, 0, 0.12 + max(0.02, hb.get_value()) / 2]))))
        self.play(GrowFromEdge(pil, IN), run_time=1.0)
        self.add(pil2)
        ranger = Cone(base_radius=0.18, height=0.45, direction=OUT, resolution=(8, 1), fill_color=C(GOLD), fill_opacity=1, stroke_width=0).move_to([-3.0, -2.0, 0.35])
        c1 = fixed(self, S("A ranger patrol arrives…", 24, INK).to_edge(DOWN, buff=0.5))
        self.play(GrowFromCenter(ranger), FadeIn(c1))
        self.begin_ambient_camera_rotation(rate=0.06)
        self.play(ranger.animate.move_to([-0.45, -0.45, 0.35]), run_time=2.0)
        c2 = fixed(self, S("…the logging stops here and moves to the next cell", 24, ALERT).to_edge(DOWN, buff=0.5))
        self.play(h.animate.set_value(0.0), hb.animate.set_value(1.3), FadeOut(c1), FadeIn(c2), run_time=2.0)
        ring = [t for t in tiles if np.linalg.norm(t.get_center()[:2] - b[:2]) < 1.6 and np.linalg.norm(t.get_center()[:2] - b[:2]) > 0.1]
        c3 = fixed(self, S("So the model raises risk next to busy areas (it helped on real Hazara data too)", 22, INK).to_edge(DOWN, buff=0.5))
        self.play(*[t.animate.set_fill(interpolate_color(C(FOREST_LOW), C(ACTIVE), 0.45)) for t in ring], FadeOut(c2), FadeIn(c3), run_time=1.5)
        self.wait(2.5)
        self.stop_ambient_camera_rotation()
        pil.clear_updaters()
        pil2.clear_updaters()
        self.play(*[FadeOut(m) for m in [tiles, pil, pil2, ranger, c3, sub]])

        # ---- reporting delay: glass tanks filling
        self.move_camera(phi=72 * DEGREES, theta=-90 * DEGREES, zoom=0.95, frame_center=[0, 0, 1.0], run_time=0.6)
        sub2 = fixed(self, T("Reporting delay: an empty week is not proof of nothing", 30).next_to(head, DOWN, buff=0.25))
        self.play(FadeIn(sub2))
        tanks, fills, labs = VGroup(), VGroup(), VGroup()
        levels = [1.0, 1.0, 0.4]
        for i, (lv, nm) in enumerate(zip(levels, ["3 weeks ago", "2 weeks ago", "last week"])):
            x = -2.6 + 2.6 * i
            tanks.add(Prism(dimensions=[1.3, 1.0, 2.4], fill_color=C("#9AD7E8"), fill_opacity=0.08, stroke_color=C("#9AD7E8"), stroke_width=1.5).move_to([x, 0, 1.2]))
            fills.add(Prism(dimensions=[1.26, 0.96, 2.36 * lv], fill_color=C(OURS), fill_opacity=0.55, stroke_width=0).move_to([x, 0, 0.02 + 1.18 * lv]))
            labs.add(board(S(f"{int(lv * 100)}% published", 22, INK), [x, -0.6, -0.35]))
            labs.add(board(S(nm, 20, INK2), [x, -0.6, -0.8]))
        self.play(FadeIn(tanks), FadeIn(labs))
        self.play(LaggedStart(*[GrowFromEdge(f, IN) for f in fills], lag_ratio=0.35), run_time=2.5)
        c4 = fixed(self, S("Inside the HMM: visible alerts keep full weight; an incomplete, empty week counts little", 22, INK).to_edge(DOWN, buff=0.5))
        self.play(FadeIn(c4))
        self.wait(4)
        self.play(*[FadeOut(m) for m in [tanks, fills, labs, c4, sub2, head]])


# ============================================================================ 6
class S6Protocol(ThreeDScene):
    """~24 s."""

    def construct(self):
        self.set_camera_orientation(phi=64 * DEGREES, theta=-80 * DEGREES, zoom=1.0, frame_center=[0, 0, 0.3])
        head = fixed(self, T("A fair test", 46).to_edge(UP, buff=0.45))
        self.play(Write(head))
        worlds = VGroup()
        groups = [(GREYBAR, "worlds 1–10: choose the settings"), (HOTSPOT, "worlds 11–20: second check"), (OURS, "worlds 21–30: final test, never touched before")]
        for gi, (col, _) in enumerate(groups):
            for k in range(10):
                h = 0.25 + 0.25 * np.sin(k * 1.7 + gi)
                worlds.add(Prism(dimensions=[0.5, 0.5, 0.3 + abs(h)], fill_color=C(col), fill_opacity=0.95, stroke_width=0.5, stroke_color=C("#0E1116")).move_to([-3.0 + 0.66 * k, 1.6 - 1.4 * gi, (0.3 + abs(h)) / 2]))
        self.play(LaggedStart(*[GrowFromEdge(w, IN) for w in worlds], lag_ratio=0.02), run_time=2.2)
        self.begin_ambient_camera_rotation(rate=0.07)
        for gi, (col, txt) in enumerate(groups):
            cap = fixed(self, S(txt, 26, col if gi else INK).to_edge(DOWN, buff=0.5))
            self.play(FadeIn(cap), *[w.animate.shift(0.25 * OUT) for w in worlds[10 * gi:10 * gi + 10]], run_time=0.8)
            self.play(*[w.animate.shift(0.25 * IN) for w in worlds[10 * gi:10 * gi + 10]], run_time=0.6)
            self.wait(0.8)
            self.play(FadeOut(cap), run_time=0.3)
        self.stop_ambient_camera_rotation()
        self.play(FadeOut(worlds))

        # conveyor of weeks through a decision wall
        self.move_camera(phi=68 * DEGREES, theta=-62 * DEGREES, zoom=1.0, frame_center=[0, 0, 0.3], run_time=0.8)
        blocks = VGroup(*[Prism(dimensions=[0.6, 0.8, 0.5], fill_color=C("#2A333B"), fill_opacity=1, stroke_width=0.8, stroke_color=C("#47525C")).move_to([-5.0 + 0.75 * i, 0, 0.25]) for i in range(14)])
        wall = Prism(dimensions=[0.06, 1.6, 1.6], fill_color=C(ALERT), fill_opacity=0.35, stroke_width=0).move_to([0.4, 0, 0.8])
        self.play(LaggedStart(*[FadeIn(b, shift=0.3 * OUT) for b in blocks], lag_ratio=0.04), FadeIn(wall), run_time=1.4)
        cap = fixed(self, S("Each decision uses only alerts published before it, and is scored on the week after", 24, INK).to_edge(DOWN, buff=0.5))
        self.play(FadeIn(cap))
        for _ in range(4):
            known = [b for b in blocks if b.get_center()[0] < 0.4]
            nxt = [b for b in blocks if 0.4 < b.get_center()[0] < 1.2]
            self.play(*[b.animate.set_fill(C(OURS), opacity=0.8) for b in known], *[b.animate.set_fill(C(ALERT), opacity=0.9) for b in nxt], run_time=0.5)
            self.play(blocks.animate.shift(0.75 * LEFT), run_time=0.8, rate_func=smooth)
            self.play(*[b.animate.set_fill(C("#2A333B"), opacity=1) for b in blocks], run_time=0.2)
        rule = fixed(self, S("Same data · same budget · same limits for every method · no look-ahead", 24, GOOD).to_edge(DOWN, buff=0.5))
        self.play(FadeOut(cap), FadeIn(rule))
        self.wait(3)
        self.play(*[FadeOut(m) for m in [blocks, wall, rule, head]])


# ============================================================================ 7
class S7Results(ThreeDScene):
    """~60 s. 3D bar charts."""

    def chart(self, rows, title, sub, max_v, note_lines):
        head = fixed(self, T(title, 40).to_edge(UP, buff=0.4))
        st = fixed(self, S(sub, 21).next_to(head, DOWN, buff=0.15))
        n = len(rows)
        span = 2.3
        xs = [(-(n - 1) / 2 + i) * span for i in range(n)]
        floor = Prism(dimensions=[span * n + 0.6, 2.0, 0.06], fill_color=C("#1A2026"), fill_opacity=1, stroke_width=0).move_to([0, 0, -0.03])
        bars, vals, names = VGroup(), VGroup(), VGroup()
        for (name, v, col), x in zip(rows, xs):
            hgt = max(0.05, 3.6 * v / max_v)
            bars.add(Prism(dimensions=[1.1, 1.1, hgt], fill_color=C(col), fill_opacity=0.95, stroke_width=0.5, stroke_color=C("#0E1116")).move_to([x, 0, hgt / 2]))
            vals.add(board(S(f"{v:.1f}%", 30, INK, weight="BOLD" if name == "ALERT-GSG" else "NORMAL"), [x, -0.6, hgt + 0.35]))
            names.add(board(S(name, 22, INK if name == "ALERT-GSG" else INK2), [x, -1.2, -0.25]))
        self.play(FadeIn(head), FadeIn(st), FadeIn(floor), FadeIn(names))
        self.play(LaggedStart(*[GrowFromEdge(b, IN) for b in bars], lag_ratio=0.12), run_time=2.2)
        self.play(LaggedStart(*[FadeIn(v, shift=0.2 * OUT) for v in vals], lag_ratio=0.1), run_time=1.0)
        note = fixed(self, VGroup(*[S(t, sz, c) for t, sz, c in note_lines]).arrange(DOWN, buff=0.15).to_edge(DOWN, buff=0.4))
        self.play(FadeIn(note))
        self.move_camera(theta=-80 * DEGREES, run_time=4.5, rate_func=smooth)
        self.play(*[FadeOut(m) for m in [head, st, floor, bars, vals, names, note]], run_time=0.8)
        self.set_camera_orientation(phi=72 * DEGREES, theta=-96 * DEGREES, zoom=0.8, frame_center=[0, 0, 1.7])

    def construct(self):
        self.set_camera_orientation(phi=72 * DEGREES, theta=-96 * DEGREES, zoom=0.8, frame_center=[0, 0, 1.7])
        self.chart(
            [("ALERT-GSG", 40.2, OURS), ("Recent alerts", 36.4, RECENT), ("Hotspot", 18.0, HOTSPOT), ("Static Stackelberg", 15.9, STATIC), ("Random", 1.4, GREYBAR)],
            "Future alerts covered",
            "realistic simulated world · 10 unseen test worlds · K = 6 of 576 cells",
            45.0,
            [("best in 10 of 10 test worlds", 24, GOOD), ("and better-calibrated risk (Brier skill 0.136 vs 0.074)", 21, INK2)],
        )
        self.chart(
            [("ALERT-GSG", 29.2, OURS), ("Recent loss", 27.7, RECENT), ("Hotspot", 18.0, HOTSPOT), ("Static Stackelberg", 13.5, STATIC), ("Random", 0.4, GREYBAR)],
            "Real forest loss, Hazara (2009–2024)",
            "Hansen/UMD satellite data · each year planned only from earlier years · K = 50 cells",
            35.0,
            [("best overall and far better calibrated", 24, GOOD), ("but only +1.5 points over recent loss: within noise", 21, INK2)],
        )
        self.chart(
            [("Hotspot", 15.5, HOTSPOT), ("Recent loss", 9.0, RECENT), ("ALERT-GSG", 7.6, OURS)],
            "Failure case: Diamer (2006–2011)",
            "very little loss (≈115 ha), recurring in the same few cells",
            18.0,
            [("a long-memory hotspot rule beats our 3-year memory", 24, BAD)],
        )

        # honest findings (screen space)
        head = fixed(self, T("Two honest findings", 40).to_edge(UP, buff=0.45))
        f1 = fixed(self, VGroup(S("When offenders react to patrols", 26, INK), S("logging prevented: 33.4% (ours) vs 34.1% (recent alerts)  →  a tie", 22, INK2)).arrange(DOWN, buff=0.15).move_to([0, 1.3, 0]))
        self.play(FadeIn(head), FadeIn(f1))
        self.wait(3)
        x = lambda v: -4 + (v + 10) * 8 / 14  # noqa: E731
        f2 = S("Randomised Stackelberg patrols vs risk-ranked (30 paired runs)", 26, INK).move_to([0, 0.0, 0])
        axis = Line([-4, -1.3, 0], [4, -1.3, 0], color=C(INK2), stroke_width=2)
        zero = Line([x(0), -1.75, 0], [x(0), -0.85, 0], color=C(INK), stroke_width=2)
        ci = Line([x(-7.4), -1.3, 0], [x(0.5), -1.3, 0], color=C(BAD), stroke_width=10)
        lab = S("−3.3 points (95% CI −7.4 to +0.5)", 22, BAD).next_to(ci, UP, buff=0.2)
        zl = S("0", 20, INK).next_to(zero, DOWN, buff=0.1)
        concl = S("randomising did not help against offenders who react to what they see", 22, INK2).to_edge(DOWN, buff=0.5)
        fixed(self, f2, axis, zero, ci, lab, zl, concl)
        self.play(FadeIn(f2), Create(axis), Create(zero), FadeIn(zl))
        self.play(GrowFromCenter(ci), FadeIn(lab))
        self.play(FadeIn(concl))
        self.wait(5)
        self.play(*[FadeOut(m) for m in [head, f1, f2, axis, zero, ci, lab, zl, concl]])


# ============================================================================ 8
class S8Conclusion(ThreeDScene):
    """~26 s."""

    def construct(self):
        self.set_camera_orientation(phi=70 * DEGREES, theta=-50 * DEGREES, zoom=1.05)
        land = terrain()
        tr = trees(40, 9)
        beacons = VGroup()
        for x, y in [(-2.0, 0.9), (1.8, -0.9), (0.3, 1.6), (-1.1, -1.2), (2.5, 1.0), (-2.8, -0.5)]:
            zb = hills(x, y)
            beacons.add(Prism(dimensions=[0.28, 0.28, 1.4], fill_color=C(OURS), fill_opacity=0.45, stroke_color=C(OURS), stroke_width=1).move_to([x, y, zb + 0.7]))
        self.play(FadeIn(land), run_time=1.0)
        self.play(LaggedStart(*[GrowFromCenter(t) for t in tr], lag_ratio=0.015), LaggedStart(*[GrowFromEdge(b, IN) for b in beacons], lag_ratio=0.2), run_time=2.0)
        panel = Rectangle(width=13.6, height=4.3, stroke_width=0, fill_color=C("#111418"), fill_opacity=0.78).move_to([0, 0.6, 0])
        head = T("What we learned", 44).move_to([0, 2.3, 0])
        pts = VGroup(
            S("✓  Free satellite data can stand in for missing patrol records", 24, INK),
            S("✓  A hidden-state model beats alert-count rules, with better-calibrated risk", 24, INK),
            S("✗  Randomised Stackelberg patrols did not pay off in our tests", 24, INK),
            S("!  Real data here is yearly; weekly alerts and field tests come next", 24, INK),
            S("!  Covering alerts is a proxy: no claim of real deterrence", 24, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([0, 0.3, 0])
        link = S("github.com/bil332204-code/AI_ESE_PROJECT", 26, OURS).to_edge(DOWN, buff=0.45)
        fixed(self, panel, head, *pts, link)
        self.move_camera(phi=40 * DEGREES, theta=-80 * DEGREES, zoom=0.75, run_time=3, added_anims=[FadeIn(panel), Write(head)])
        self.begin_ambient_camera_rotation(rate=0.05)
        for p in pts:
            self.play(FadeIn(p, shift=0.15 * RIGHT), run_time=0.7)
            self.wait(1.4)
        self.play(FadeIn(link))
        self.wait(4)
        self.stop_ambient_camera_rotation()
        self.play(*[FadeOut(m) for m in [land, tr, beacons, panel, head, *pts, link]], run_time=1.5)
