"""3D and data-driven scenes for the ALERT-GSG video (Manim Community).

  S1Intro          3D: rotating Earth, orbiting satellite, dive into a forested
                   mountain landscape where deforestation alerts appear; title.
  S5Planner        3D: risk as a landscape of hills, patrol pillars on the peaks,
                   rangers walking their routes, orbiting camera.
  S9InAction       2D time-lapse of 12 REAL weeks of model output
                   (video/data/timelapse.json, made by video/make_timelapse_data.py).

Render (1080p, 30 fps, no LaTeX needed):
    manim -r 1920,1080 --fps 30 video/alertgsg_video_3d.py S1Intro
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from manim import (
    DEGREES,
    DOWN,
    LEFT,
    OUT,
    RIGHT,
    UP,
    WHITE,
    Circle,
    Cone,
    Create,
    Dot,
    Dot3D,
    FadeIn,
    FadeOut,
    GrowFromCenter,
    LaggedStart,
    Line,
    MoveAlongPath,
    Prism,
    Rectangle,
    Scene,
    Sphere,
    Square,
    Surface,
    Text,
    ThreeDScene,
    Transform,
    ValueTracker,
    VGroup,
    VMobject,
    Write,
    config,
    interpolate_color,
    linear,
    smooth,
    there_and_back,
)
from manim.utils.color import ManimColor

config.background_color = "#111418"

SERIF = "Liberation Serif"
SANS = "Inter"
INK = "#ECEFF1"
INK2 = "#9AA5AE"
OURS = "#58C4DD"
RECENT = "#F47230"
ALERT = "#FFD34D"
RISK = "#FF4F8B"
GOLD = "#D4AF37"
OCEAN = "#173E6B"
LAND = "#2F6B4F"
FOREST_LOW = "#1E5A44"
FOREST_HIGH = "#3F8F62"
ROCK = "#7A7F6A"
LOSS = "#8B5A2B"

DATA = Path(__file__).resolve().parent / "data" / "timelapse.json"


def T(s, size=40, color=INK):
    return Text(s, font=SERIF, font_size=size, color=color)


def S(s, size=24, color=INK2, **kw):
    return Text(s, font=SANS, font_size=size, color=color, **kw)


def C(hexstr):
    return ManimColor(hexstr)


# ---------------------------------------------------------------- terrain helpers
def hills(x, y):
    """Smooth mountain landscape (Galiyat-like ridges)."""
    z = 0.9 * np.exp(-((x + 1.5) ** 2 + (y - 0.6) ** 2) / 2.2)
    z += 0.7 * np.exp(-((x - 1.8) ** 2 + (y + 0.8) ** 2) / 1.8)
    z += 0.45 * np.exp(-((x - 0.3) ** 2 + (y - 1.8) ** 2) / 1.2)
    z += 0.08 * np.sin(1.7 * x) * np.cos(1.3 * y)
    return z


# ============================================================================ 1
class S1Intro(ThreeDScene):
    """~32 s. Earth + satellite -> forested 3D landscape with alerts -> title."""

    def construct(self):
        # ---- Earth with stylised continents
        self.set_camera_orientation(phi=72 * DEGREES, theta=-100 * DEGREES, zoom=1.0)
        res_u, res_v = 64, 32
        earth = Sphere(radius=2.1, resolution=(res_u, res_v))
        rng = np.random.default_rng(2)
        blobs = [(73, 34, 28), (20, 15, 30), (-60, -15, 25), (-100, 45, 30), (110, 50, 35), (135, -25, 20), (20, 50, 18), (80, 20, 15)]
        for k, face in enumerate(earth):
            i, j = divmod(k, res_v)
            lon = np.degrees((i + 0.5) / res_u * 2 * np.pi)
            lon = lon - 360 if lon > 180 else lon
            lat = np.degrees((j + 0.5) / res_v * np.pi) - 90
            land = any(((lon - a) ** 2 + (lat - b) ** 2) < r ** 2 for a, b, r in blobs) and rng.random() > 0.08
            face.set_fill(C(LAND if land else OCEAN), opacity=1).set_stroke(width=0.3, color=C("#0E2A47") if not land else C("#245640"), opacity=0.6)
        self.play(FadeIn(earth), run_time=1.5)

        # Pakistan marker (lat 34 N, lon 73 E): Manim sphere uses z = -cos(v)
        lat, lon = np.radians(34), np.radians(73)
        pk = 2.12 * np.array([np.cos(lon) * np.cos(lat), np.sin(lon) * np.cos(lat), np.sin(lat)])
        marker = Dot3D(pk, radius=0.06, color=C(ALERT))
        self.add(marker)

        # satellite on an inclined orbit
        t = ValueTracker(0.0)
        body = Prism(dimensions=[0.22, 0.14, 0.14], fill_color=C("#C9D1D9"), fill_opacity=1, stroke_width=0)
        w1 = Prism(dimensions=[0.36, 0.02, 0.12], fill_color=C(OURS), fill_opacity=1, stroke_width=0).shift(0.3 * LEFT)
        w2 = w1.copy().shift(0.6 * RIGHT)
        sat = VGroup(body, w1, w2)

        def orbit(a):
            r = 3.0
            p = np.array([r * np.cos(a), r * np.sin(a), 0.0])
            inc = np.radians(40)
            rot = np.array([[1, 0, 0], [0, np.cos(inc), -np.sin(inc)], [0, np.sin(inc), np.cos(inc)]])
            return rot @ p

        a0 = np.arctan2(pk[1], pk[0]) - 1.6
        sat.move_to(orbit(a0))
        sat.add_updater(lambda m: m.move_to(orbit(a0 + t.get_value())))
        self.add(sat)
        beam = Line(sat.get_center(), pk, color=C(ALERT), stroke_width=3, stroke_opacity=0.0)
        beam.add_updater(lambda m: m.put_start_and_end_on(sat.get_center(), pk).set_stroke(opacity=max(0.0, 1.0 - abs(t.get_value() - 1.6) * 1.6)))
        self.add(beam)
        self.begin_ambient_camera_rotation(rate=0.12)
        cap = S("Satellites scan every forest on Earth, every week", 26, INK).to_edge(DOWN, buff=0.5)
        self.add_fixed_in_frame_mobjects(cap)
        self.play(FadeIn(cap), t.animate.set_value(1.6), run_time=5, rate_func=smooth)
        self.play(t.animate.set_value(2.0), run_time=1.5, rate_func=linear)
        self.stop_ambient_camera_rotation()
        sat.clear_updaters()
        beam.clear_updaters()
        self.play(FadeOut(VGroup(earth, sat, beam, marker)), FadeOut(cap), run_time=1.2)

        # ---- forested landscape (dive in)
        self.set_camera_orientation(phi=64 * DEGREES, theta=-55 * DEGREES, zoom=0.95)
        terrain = Surface(lambda u, v: np.array([u, v, hills(u, v)]), u_range=[-3.6, 3.6], v_range=[-2.6, 2.6], resolution=(36, 26))
        for face in terrain:
            z = face.get_center()[2]
            face.set_fill(interpolate_color(C(FOREST_LOW), C(FOREST_HIGH), min(1.0, z / 0.9)), opacity=1).set_stroke(color=C("#163E30"), width=0.4, opacity=0.7)
        trees = VGroup()
        tr = np.random.default_rng(5)
        for _ in range(42):
            x, y = tr.uniform(-3.3, 3.3), tr.uniform(-2.3, 2.3)
            cone = Cone(base_radius=0.11, height=0.32, direction=OUT, resolution=(6, 1), fill_color=C("#2E8B57"), fill_opacity=1, stroke_width=0)
            cone.move_to([x, y, hills(x, y) + 0.16])
            trees.add(cone)
        self.play(FadeIn(terrain, scale=0.9), run_time=1.8)
        self.play(LaggedStart(*[GrowFromCenter(c) for c in trees], lag_ratio=0.03), run_time=1.8)
        self.begin_ambient_camera_rotation(rate=0.08)

        cap2 = S("Each week: new alerts where forest has been cut", 26, INK).to_edge(DOWN, buff=0.5)
        self.add_fixed_in_frame_mobjects(cap2)
        self.play(FadeIn(cap2))
        spots = [(-1.3, 0.4), (-1.0, 0.9), (1.6, -0.6), (1.9, -1.0), (0.4, 1.6), (-1.6, 0.8)]
        alerts = VGroup()
        for x, y in spots:
            # forest loss: nearby terrain faces turn brown while an alert appears above
            near = [f for f in terrain if (f.get_center()[0] - x) ** 2 + (f.get_center()[1] - y) ** 2 < 0.09]
            d = Dot3D([x, y, hills(x, y) + 0.12], radius=0.08, color=C(ALERT), resolution=(8, 8))
            alerts.add(d)
            self.play(*[f.animate.set_fill(C(LOSS), opacity=1) for f in near], GrowFromCenter(d), run_time=0.7)
        ring_anims = []
        for d in alerts:
            ring = Circle(radius=0.12, color=C(ALERT), stroke_width=3).move_to(d.get_center())
            ring_anims.append(ring)
        self.play(*[r.animate.scale(4).set_stroke(opacity=0) for r in ring_anims], run_time=1.6)
        self.wait(1.0)

        title = T("Patrolling without patrol data", 58)
        sub = S("ALERT-GSG  ·  satellite alerts → forest patrol plans", 28, INK2)
        team = S("Bilal Ahmed  ·  Hamza Irfan  ·  Riyan Khalid", 24, INK2)
        head = VGroup(title, sub, team).arrange(DOWN, buff=0.3).to_edge(UP, buff=0.5)
        bg = Rectangle(width=14.5, height=head.height + 0.7, stroke_width=0, fill_color=C("#111418"), fill_opacity=0.72).move_to(head)
        self.add_fixed_in_frame_mobjects(bg, title, sub, team)
        self.remove(bg, title, sub, team)
        self.play(FadeOut(cap2), FadeIn(bg), Write(title), run_time=2)
        self.play(FadeIn(sub, shift=0.15 * UP), FadeIn(team, shift=0.15 * UP))
        q = S("Where should the rangers go next week?", 30, ALERT).to_edge(DOWN, buff=0.55)
        self.add_fixed_in_frame_mobjects(q)
        self.remove(q)
        self.play(FadeIn(q))
        self.wait(5)
        self.stop_ambient_camera_rotation()
        self.play(FadeOut(VGroup(terrain, trees, alerts)), FadeOut(VGroup(bg, title, sub, team, q)), run_time=1.2)


# ============================================================================ 5
class S5Planner(ThreeDScene):
    """~38 s. Risk landscape in 3D, patrol pillars, moving rangers."""

    def construct(self):
        self.set_camera_orientation(phi=62 * DEGREES, theta=-62 * DEGREES, zoom=0.9)
        head = T("Planning: which cells, and how to get there", 40).to_edge(UP, buff=0.4)
        self.add_fixed_in_frame_mobjects(head)
        self.remove(head)
        self.play(Write(head))

        peaks = [(-2.0, 0.9, 1.0), (1.8, -0.9, 0.85), (1.2, 1.4, 0.6), (-1.0, -1.3, 0.4)]

        def risk(x, y):
            z = sum(a * np.exp(-((x - px) ** 2 + (y - py) ** 2) / 0.55) for px, py, a in peaks)
            return 1.7 * z

        flat = Surface(lambda u, v: np.array([u, v, 0.0]), u_range=[-3.6, 3.6], v_range=[-2.4, 2.4], resolution=(30, 20))
        for f in flat:
            f.set_fill(C("#1E5A44"), opacity=0.95).set_stroke(color=C("#2E7A5E"), width=0.6, opacity=0.8)
        self.play(FadeIn(flat))
        cap = S("The HMM's risk for next week, as a landscape", 24, INK).to_edge(DOWN, buff=0.5)
        self.add_fixed_in_frame_mobjects(cap)
        self.remove(cap)
        self.play(FadeIn(cap))

        land = Surface(lambda u, v: np.array([u, v, risk(u, v)]), u_range=[-3.6, 3.6], v_range=[-2.4, 2.4], resolution=(30, 20))
        for f in land:
            z = f.get_center()[2]
            f.set_fill(interpolate_color(C("#1E5A44"), C(RISK), min(1.0, z / 1.5)), opacity=0.95).set_stroke(color=C("#2E7A5E"), width=0.6, opacity=0.8)
        self.play(Transform(flat, land), run_time=2.5)
        self.begin_ambient_camera_rotation(rate=0.1)
        self.wait(2)

        # K = 6 patrol pillars on the highest cells of a coarse grid
        xs, ys = np.linspace(-3.3, 3.3, 15), np.linspace(-2.1, 2.1, 9)
        cells = sorted(((risk(x, y), x, y) for x in xs for y in ys), reverse=True)
        chosen, taken = [], []
        for r, x, y in cells:
            if all((x - a) ** 2 + (y - b) ** 2 > 0.15 for a, b in taken):
                chosen.append((x, y, r))
                taken.append((x, y))
            if len(chosen) == 6:
                break
        pillars = VGroup()
        for x, y, r in chosen:
            h = r + 0.9
            p = Prism(dimensions=[0.32, 0.32, h], fill_color=C(OURS), fill_opacity=0.55, stroke_color=C(OURS), stroke_width=1.5).move_to([x, y, h / 2])
            pillars.add(p)
        cap2 = S("Risk-ranked plan: K = 6 cells per week", 24, OURS).to_edge(DOWN, buff=0.5)
        self.add_fixed_in_frame_mobjects(cap2)
        self.remove(cap2)
        self.play(FadeOut(cap), FadeIn(cap2), LaggedStart(*[FadeIn(p, shift=0.6 * OUT) for p in pillars], lag_ratio=0.2), run_time=2.2)
        self.wait(2.5)

        cap3 = S("Randomised Stackelberg patrols were tested too: they did not prevent more logging", 22, INK2).to_edge(DOWN, buff=0.5)
        self.add_fixed_in_frame_mobjects(cap3)
        self.remove(cap3)
        self.play(FadeOut(cap2), FadeIn(cap3), pillars.animate.set_fill(opacity=0.25), run_time=1.2)
        self.play(pillars.animate.set_fill(opacity=0.55), run_time=1.0)
        self.wait(2.0)

        # ranger posts and walking routes
        posts_xy = [(-3.2, -2.0), (3.2, 2.0), (0.0, -2.2)]
        posts = VGroup(*[Cone(base_radius=0.16, height=0.34, direction=OUT, resolution=(6, 1), fill_color=C(GOLD), fill_opacity=1, stroke_width=0).move_to([x, y, 0.2]) for x, y in posts_xy])
        assign = [[0, 3], [1, 2], [4, 5]]
        paths, walkers = [], []
        for (px, py), idx in zip(posts_xy, assign):
            pts = [(px, py)] + [(chosen[i][0], chosen[i][1]) for i in idx] + [(px, py)]
            dense = []
            for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
                for s in np.linspace(0, 1, 18, endpoint=False):
                    x, y = x0 + s * (x1 - x0), y0 + s * (y1 - y0)
                    dense.append([x, y, risk(x, y) + 0.06])
            dense.append([pts[-1][0], pts[-1][1], risk(*pts[-1]) + 0.06])
            path = VMobject(stroke_color=WHITE, stroke_width=3, stroke_opacity=0.9)
            path.set_points_as_corners([np.array(p) for p in dense])
            paths.append(path)
            walkers.append(Dot3D(dense[0], radius=0.07, color=C(GOLD), resolution=(8, 8)))
        cap4 = S("CSP assigns cells to teams (8 h shifts, 5 days) · GA orders the visits · 416/416 plans feasible", 21, INK).to_edge(DOWN, buff=0.5)
        self.add_fixed_in_frame_mobjects(cap4)
        self.remove(cap4)
        self.play(FadeOut(cap3), FadeIn(cap4), LaggedStart(*[GrowFromCenter(p) for p in posts], lag_ratio=0.2))
        self.play(*[Create(p) for p in paths], run_time=2)
        self.add(*walkers)
        self.play(*[MoveAlongPath(w, p) for w, p in zip(walkers, paths)], run_time=6, rate_func=linear)
        self.wait(1.5)
        self.stop_ambient_camera_rotation()
        self.play(FadeOut(VGroup(flat, pillars, posts, *paths, *walkers)), FadeOut(VGroup(head, cap4)))


# ============================================================================ 9
class S9InAction(Scene):
    """~34 s. 12 real weeks of model output (realistic simulated world)."""

    def construct(self):
        d = json.loads(DATA.read_text())
        R, Cc = d["rows"], d["cols"]
        size = 0.215
        head = T("The model in action: 12 real weeks", 40).to_edge(UP, buff=0.4)
        sub = S("output of ALERT-GSG on the realistic simulated world (not hand-made)", 20).next_to(head, DOWN, buff=0.15)
        self.play(Write(head), FadeIn(sub))

        def cell_pos(c):
            r, col = divmod(c, Cc)
            return np.array([-5.6 + (col + 0.5) * (size + 0.02), -3.2 + (r + 0.5) * (size + 0.02), 0])

        base = VGroup()
        for c in range(R * Cc):
            color = "#1E5A44" if d["forest"][c] else "#1A1F24"
            if d["roads"][c]:
                color = "#6B5A3A"
            base.add(Square(size, stroke_width=0, fill_color=C(color), fill_opacity=1).move_to(cell_pos(c)))
        heat = VGroup(*[Square(size, stroke_width=0, fill_color=C(RISK), fill_opacity=0).move_to(cell_pos(c)) for c in range(R * Cc)])
        posts = VGroup(*[Dot(cell_pos(p), radius=0.09, color=C(GOLD)) for p in d["posts"]])
        self.play(FadeIn(base), FadeIn(heat), FadeIn(posts), run_time=1.2)

        # right-hand panel
        px = 3.6
        date = T("", 34)
        legend = VGroup(
            VGroup(Square(0.22, stroke_width=0, fill_color=C(RISK), fill_opacity=0.8), S("predicted risk", 20)).arrange(RIGHT, buff=0.15),
            VGroup(Dot(radius=0.07, color=C(ALERT)), S("high-confidence alert", 20)).arrange(RIGHT, buff=0.15),
            VGroup(Circle(radius=0.07, color=WHITE, stroke_width=2), S("low-confidence alert", 20)).arrange(RIGHT, buff=0.15),
            VGroup(Square(0.24, color=C(OURS), stroke_width=4), S("ALERT-GSG patrol", 20)).arrange(RIGHT, buff=0.15),
            VGroup(Circle(radius=0.12, color=C("#FF3B30"), stroke_width=3), S("true logging (hidden from the model)", 20)).arrange(RIGHT, buff=0.15),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([px, -0.9, 0])
        self.play(FadeIn(legend))

        alerts_g = VGroup()
        ours_g = VGroup()
        truth_g = VGroup()
        score = S("", 22, INK)
        for k, wk in enumerate(d["weeks"]):
            new_date = T(wk["date"], 34).move_to([px, 1.6, 0])
            new_score = S(f"this week: {wk['caught'][0]:.0f} of {wk['caught'][2]:.0f} alert pixels inside the patrol", 19, INK).move_to([px, 0.95, 0])
            risk_anims = [heat[c].animate.set_fill(opacity=(0.0 if v < 0.04 else 0.12 + 0.8 * v ** 0.8)) for c, v in enumerate(wk["risk"])]
            new_alerts = VGroup()
            for c, hi, age in wk["alerts"]:
                op = max(0.35, 1.0 - 0.2 * age)
                p = cell_pos(c) + np.array([0.04 * ((c * 7) % 3 - 1), 0.04 * ((c * 5) % 3 - 1), 0])
                if hi:
                    new_alerts.add(Dot(p, radius=0.055, color=C(ALERT), fill_opacity=op))
                else:
                    new_alerts.add(Circle(radius=0.05, color=WHITE, stroke_width=1.6, stroke_opacity=op).move_to(p))
            new_ours = VGroup(*[Square(size + 0.06, color=C(OURS), stroke_width=4).move_to(cell_pos(c)) for c in wk["ours"]])
            anims = [*risk_anims, FadeOut(alerts_g), FadeIn(new_alerts)]
            anims.append(Transform(date, new_date) if k else FadeIn(new_date))
            anims.append(Transform(score, new_score) if k else FadeIn(new_score))
            anims.append(Transform(ours_g, new_ours) if k else FadeIn(new_ours))
            if k == 0:
                date, score, ours_g = new_date, new_score, new_ours
            self.play(*anims, run_time=1.0)
            alerts_g = new_alerts
            new_truth = VGroup(*[Circle(radius=0.15, color=C("#FF3B30"), stroke_width=3).move_to(cell_pos(c)) for c in wk["truth"]])
            self.play(FadeOut(truth_g), FadeIn(new_truth, scale=1.6), run_time=0.6)
            truth_g = new_truth
            self.wait(0.8 if k < 3 else 0.4)
        note = S("Patrols follow the activity as it moves; lone false alarms are ignored.", 22, ALERT).to_edge(DOWN, buff=0.35)
        self.play(FadeIn(note))
        self.wait(3.5)
        self.play(*[FadeOut(m) for m in self.mobjects])
