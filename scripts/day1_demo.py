"""Day-1 demo: simulate a region, train the alert HMM, and run a quick
rolling comparison against simple baselines.

Run from the repository root:
    python scripts/day1_demo.py

(The full evaluation with all baselines, metrics and ablations is built on
Day 2 in alertgsg/evaluation.py.)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from alertgsg.config import ExperimentConfig  # noqa: E402
from alertgsg.pipeline import AlertGSG, dataset_from_sim  # noqa: E402
from alertgsg.simulator import simulate_history  # noqa: E402
from alertgsg.stackelberg import greedy_top_k  # noqa: E402


def main() -> None:
    cfg = ExperimentConfig()
    K = cfg.planner.budget_k
    print("Simulating 3 years of forest crime and satellite alerts ...")
    res = simulate_history(cfg.grid, cfg.sim)
    ds = dataset_from_sim(res)
    print(f"  grid {ds.grid.n_rows}x{ds.grid.n_cols} cells of {ds.grid.cell_km} km, {ds.n_weeks} weeks")
    print(f"  {len(ds.alerts)} alert pixels ({ds.alerts.is_true_loss.mean():.0%} from real loss events)")

    model = AlertGSG(ds, cfg.model, cfg.planner).fit(cfg.train_weeks)
    print(f"HMM trained on the first {cfg.train_weeks} weeks in {len(model.hmm.loglik_trace)} EM iterations")

    future = ds.full_observations().raw_H  # scoring only
    truth = ds.truth
    rng = np.random.default_rng(0)
    rows = {"Random": [], "Hotspot-greedy": [], "HMM greedy (ours, no LP)": [], "HMM + Stackelberg LP (ours)": []}
    truth_rows = {k: [] for k in rows}

    for week in range(cfg.train_weeks, ds.n_weeks):
        y = future[:, week]
        z = truth[:, week]
        if y.sum() == 0:
            continue
        obs = model.observations(week)
        pred = model.predict(week)
        plan = model.plan(week, rng)
        sets = {
            "Random": rng.choice(ds.grid.n_cells, K, replace=False),
            "Hotspot-greedy": greedy_top_k(obs.raw_H.sum(1) + 1e-6 * rng.random(ds.grid.n_cells), K),
            "HMM greedy (ours, no LP)": greedy_top_k(pred.risk, K),
        }
        for name, cells in sets.items():
            rows[name].append(y[cells].sum() / y.sum())
            truth_rows[name].append(z[cells].sum() / max(z.sum(), 1))
        x = plan.coverage.x  # expected (marginal) coverage of the randomised plan
        rows["HMM + Stackelberg LP (ours)"].append((x * y).sum() / y.sum())
        truth_rows["HMM + Stackelberg LP (ours)"].append((x * z).sum() / max(z.sum(), 1))

    print(f"\nRolling backtest, weeks {cfg.train_weeks}-{ds.n_weeks - 1}, budget K={K} of {ds.grid.n_cells} cells")
    print("(this is a replay of fixed history: offenders do NOT react to our patrols here)")
    print(f"{'method':32s} {'future high-conf alerts covered':>32s} {'true loss covered':>20s}")
    for name in rows:
        a, b = np.array(rows[name]), np.array(truth_rows[name])
        print(f"{name:32s} {a.mean():>22.3f} ± {a.std():.3f} {b.mean():>12.3f} ± {b.std():.3f}")

    # ---- figure ---------------------------------------------------------------
    week = 100
    pred = model.predict(week)
    plan = model.plan(week, np.random.default_rng(1))
    obs = model.observations(week)
    R, C = ds.grid.n_rows, ds.grid.n_cols
    recent = obs.raw_all[:, week - 4 : week].sum(1)
    panels = [
        ("Forest (green) & roads", None),
        ("Alert pixels, last 4 weeks", recent),
        ("HMM P(Displaced or Active) next week", pred.p_next[:, 1:].sum(1)),
        ("Stackelberg coverage x (K=12)", plan.coverage.x),
        ("TRUE logging next week (hidden)", truth[:, week]),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.8))
    for ax, (title, val) in zip(axes, panels):
        if val is None:
            img = np.where(ds.forest_frac.reshape(R, C) > 0, 0.55, 0.92)
            ax.imshow(img, origin="lower", cmap="Greens_r", vmin=0, vmax=1)
            road = ds.cell_info["road"].to_numpy().reshape(R, C)
            ax.imshow(np.ma.masked_where(~road, road), origin="lower", cmap="Oranges", vmin=0, vmax=1.2)
            pr, pc = ds.grid.rc(np.array(ds.extra["posts"]))
            ax.scatter(pc, pr, marker="^", s=80, c="navy", label="ranger post")
            ax.legend(loc="lower right", fontsize=8)
        else:
            im = ax.imshow(val.reshape(R, C), origin="lower", cmap="magma")
            fig.colorbar(im, ax=ax, fraction=0.046)
        if title.startswith("Stackelberg"):
            pr, pc = ds.grid.rc(plan.patrol)
            ax.scatter(pc, pr, marker="s", s=40, facecolors="none", edgecolors="lime", label="sampled patrol")
            ax.legend(loc="lower right", fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"ALERT-GSG Day 1 - decision for week {week} ({ds.week_dates()[week].date()})", fontsize=13)
    fig.tight_layout()
    out = ROOT / "outputs" / "day1_risk_map.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"\nSaved figure: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
