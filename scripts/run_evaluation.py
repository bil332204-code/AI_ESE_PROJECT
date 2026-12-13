"""Full ALERT-GSG evaluation: baselines vs ours, ablations, budget sweep,
closed-loop deterrence test, statistics over several worlds; and the same
replay protocol on real Global Forest Watch alerts.

Simulation (default, ~5 minutes on a laptop):
    python scripts/run_evaluation.py
Quick smoke run:
    python scripts/run_evaluation.py --quick
Real data (after scripts/download_gfw.py):
    python scripts/run_evaluation.py --real data/raw/hazara_dist.csv --region hazara --K 20

Outputs: outputs/results/*.json, outputs/results/RESULTS.md, outputs/figures/*.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alertgsg import figures  # noqa: E402
from alertgsg.config import ExperimentConfig, scenario_config  # noqa: E402
from alertgsg.evaluation import ABLATIONS, reachable_mask, run_ablations, run_closed_loop, run_replay, sim_dataset  # noqa: E402

# Seed roles: 1-10 validation (lambda sweep), 11-20 second validation
# (randomisation study), 21-30 final test worlds reported here.
TEST_SEEDS = list(range(21, 31))
BUDGETS = [3, 6, 12, 24]
BUDGET_POLICIES = ["ALERT-GSG", "Recent alerts (4 wk)", "Static Stackelberg", "Hotspot (all history)"]
RES_DIR = ROOT / "outputs" / "results"
FIG_DIR = ROOT / "outputs" / "figures"


def _cfg_with_k(cfg: ExperimentConfig, k: int) -> ExperimentConfig:
    c = replace(cfg)
    c.planner = replace(cfg.planner, budget_k=k)
    return c


def sim_worker(scenario: str, seed: int, extras: bool, closed: bool) -> dict:
    cfg = scenario_config(scenario)
    ds = sim_dataset(cfg, seed)
    allowed, _ = reachable_mask(ds)
    out: dict = {"seed": seed}
    rep = run_replay(ds, cfg, allowed=allowed)
    out["replay"] = rep.summary.reset_index().to_dict("records")
    out["bootstrap"] = rep.bootstrap
    out["calibration"] = rep.calibration
    out["weekly"] = rep.weekly[rep.weekly.policy.isin(["ALERT-GSG", "Recent alerts (4 wk)", "Hotspot (all history)", "Random"])][["policy", "week", "coverage"]].to_dict("records")
    if extras:
        out["ablations"] = run_ablations(ds, cfg, allowed).reset_index().to_dict("records")
        bud = {}
        for k in BUDGETS:
            r = run_replay(ds, _cfg_with_k(cfg, k), BUDGET_POLICIES, allowed=allowed)
            bud[k] = r.summary["coverage_mean"].to_dict()
        out["budget"] = bud
    if closed:
        out["closed_loop"] = run_closed_loop(cfg, seed=seed).reset_index().to_dict("records")
    return out


def aggregate(records: list[list[dict]], key: str) -> pd.DataFrame:
    df = pd.concat([pd.DataFrame(r) for r in records], ignore_index=True)
    num = df.select_dtypes("number").columns.drop(["seed"], errors="ignore")
    g = df.groupby(key)[list(num)]
    return g.mean().join(g.std(), rsuffix="_sd")


def fmt_pct(m, s=None):
    return f"{m:.1%}" if s is None or np.isnan(s) else f"{m:.1%} ± {s:.1%}"


def run_simulation(args, scenario: str) -> dict:
    seeds = TEST_SEEDS[: 3 if args.quick else args.seeds]
    n_extra = 1 if args.quick else 3
    t0 = time.time()
    print(f"Simulation [{scenario}]: {len(seeds)} test worlds (seeds {seeds[0]}-{seeds[-1]}), {args.workers} workers")
    jobs = [(scenario, s, i < n_extra, not args.no_closed_loop) for i, s in enumerate(seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(sim_worker, *zip(*jobs)))
    print(f"  done in {time.time() - t0:.0f}s")

    replay = aggregate([[{**r, "seed": res["seed"]} for r in res["replay"]] for res in results], "policy")
    out = {"scenario": scenario, "seeds": seeds, "replay": replay.round(4).reset_index().to_dict("records")}
    # Paired comparison across worlds: ours minus each baseline (per-world means)
    per_world = pd.concat([pd.DataFrame(res["replay"]).assign(seed=res["seed"]) for res in results])
    piv = per_world.pivot(index="seed", columns="policy", values="coverage_mean")
    out["wins_vs"] = {b: int((piv["ALERT-GSG"] > piv[b]).sum()) for b in piv.columns if b != "ALERT-GSG"}
    out["bootstrap_first_world"] = results[0]["bootstrap"]
    out["calibration"] = results[0]["calibration"]
    out["weekly_first_world"] = results[0]["weekly"]
    extras = [r for r in results if "ablations" in r]
    out["ablations"] = aggregate([r["ablations"] for r in extras], "variant").round(4).reindex(list(ABLATIONS)).reset_index().to_dict("records")
    bud = {}
    for p in BUDGET_POLICIES:
        bud[p] = {k: float(np.mean([r["budget"][k][p] for r in extras])) for k in BUDGETS}
    out["budget"] = bud
    if not args.no_closed_loop:
        cl = aggregate([r["closed_loop"] for r in results], "policy")
        out["closed_loop"] = cl.round(4).reset_index().to_dict("records")
        clw = pd.concat([pd.DataFrame(r["closed_loop"]) for r in results])
        cp = clw.pivot(index="seed", columns="policy", values="loss_reduction_vs_no_patrol")
        out["closed_loop_wins_vs"] = {b: int((cp["ALERT-GSG"] > cp[b]).sum()) for b in cp.columns if b not in ("ALERT-GSG", "No patrol")}
    return out


HANSEN_NAMES = {"Recent alerts (4 wk)": "Recent loss (last 2 yrs)", "Hotspot (all history)": "Hotspot (all past loss)"}


def run_hansen(region: str, quick: bool = False) -> dict:
    """Real forest loss (Hansen/UMD GFC, annual) for a Pakistani region."""
    from alertgsg.hansen import REGION_SETTINGS, hansen_config, hansen_dataset, summary

    ds = hansen_dataset(region)
    cfg = hansen_config(region)
    allowed = np.ones(ds.grid.n_cells, dtype=bool)
    years = ds.extra["years"]
    print(f"Hansen {region}: {ds.grid.n_cells} cells, decisions {years[cfg.train_weeks]}-{years[-1]}, K={cfg.planner.budget_k}")
    rep = run_replay(ds, cfg, allowed=allowed)
    summ = rep.summary.copy()
    summ["response_delay_years"] = summ["response_delay_days"] / 7.0  # one period = one year here
    out = {
        "kind": "hansen",
        "region": region,
        "region_name": __import__("alertgsg.regions", fromlist=["get_region"]).get_region(region).name,
        "data_summary": summary(ds, cfg),
        "K": cfg.planner.budget_k,
        "display_names": HANSEN_NAMES,
        "replay": summ.drop(columns=["response_delay_days"]).round(4).reset_index().to_dict("records"),
        "bootstrap": rep.bootstrap,
        "calibration": rep.calibration,
        "per_year": rep.weekly[rep.weekly.policy.isin(["ALERT-GSG", "Recent alerts (4 wk)", "Hotspot (all history)"])]
        .assign(year=lambda d: [years[w] for w in d.week])[["policy", "year", "coverage"]]
        .to_dict("records"),
        "settings": {"train_years": cfg.train_weeks, "history_window": cfg.model.history_window, "recent_window": cfg.recent_window},
    }
    if not quick:
        ab = run_ablations(ds, cfg, allowed)
        keep = ["ALERT-GSG", "- neighbour coupling", "- history input", "- fuzzy reliability"]  # no confidence/delay in annual data
        out["ablations"] = ab.loc[keep].round(4).reset_index().to_dict("records")
        out["budget"] = {}
        for k in REGION_SETTINGS[region]["budgets"]:
            r = run_replay(ds, _cfg_with_k(cfg, k), BUDGET_POLICIES, allowed=allowed)
            for p, v in r.summary["coverage_mean"].items():
                out["budget"].setdefault(HANSEN_NAMES.get(p, p), {})[k] = float(v)
    return out


def run_real(args) -> dict:
    from alertgsg.gfw_loader import load_gfw_csv, summarise
    from alertgsg.grid import Grid
    from alertgsg.pipeline import dataset_from_gfw
    from alertgsg.regions import get_region

    region = get_region(args.region)
    alerts = load_gfw_csv(args.real)
    grid = Grid.from_bbox(*region.bbox, cell_km=1.0)
    ds = dataset_from_gfw(alerts, grid, name=f"gfw-{region.key}")
    cfg = _cfg_with_k(ExperimentConfig(), args.K)
    print(f"Real data {region.name}: {grid.n_rows}x{grid.n_cols} cells, {ds.n_weeks} weeks, {len(ds.alerts)} rows")
    allowed = np.ones(grid.n_cells, dtype=bool)  # post locations unknown: no reachability limit
    rep = run_replay(ds, cfg, allowed=allowed)
    out = {
        "region": region.key,
        "region_name": region.name,
        "data_summary": summarise(alerts),
        "K": args.K,
        "replay": rep.summary.round(4).reset_index().to_dict("records"),
        "bootstrap": rep.bootstrap,
        "calibration": rep.calibration,
    }
    if not args.quick:
        out["ablations"] = run_ablations(ds, cfg, allowed).round(4).reset_index().to_dict("records")
        out["budget"] = {}
        for k in [max(1, args.K // 4), args.K // 2, args.K, args.K * 2]:
            r = run_replay(ds, _cfg_with_k(cfg, k), BUDGET_POLICIES, allowed=allowed)
            for p, v in r.summary["coverage_mean"].items():
                out["budget"].setdefault(p, {})[k] = float(v)
    return out


# ---------------------------------------------------------------------------- report
SCENARIO_TEXT = {
    "easy": "Easy world: settled offender groups (~11 weeks per site), few false alarms, 2-14 day publication lag.",
    "realistic": "Realistic world: half the groups do hit-and-run logging (move every 1-3 weeks), 25 recurring false-alarm cells, 5-25 day publication lag.",
}


def write_report(sims: list[dict], real: list[dict]) -> None:
    lines = [
        "# ALERT-GSG results",
        "",
        "_Generated by `scripts/run_evaluation.py`. Simulation numbers are means over 10 final test worlds (seeds 21-30, ± SD between worlds). "
        "Seeds 1-10 were used to sweep the LP weight lambda (`scripts/validate_lambda.py`) and seeds 11-20 for the paired randomisation study "
        "(`scripts/randomisation_study.py`); neither set is reused for the final numbers._",
        "",
    ]
    for sim in sims:
        lines += [f"# Scenario: {sim['scenario']}", "", SCENARIO_TEXT.get(sim["scenario"], ""), ""]
        lines += _sim_section(sim)
        lines += _lambda_section(sim["scenario"])
    for rr in real:
        lines += _real_section(rr)
    (RES_DIR / "RESULTS.md").write_text("\n".join(lines))


def _sim_section(sim: dict) -> list[str]:
    lines: list[str] = []
    if sim:
        rp = pd.DataFrame(sim["replay"]).set_index("policy")
        lines += [
            "## 1. Rolling-origin backtest (simulation)",
            f"Final test worlds: seeds {sim['seeds'][0]}-{sim['seeds'][-1]} ({len(sim['seeds'])} worlds), budget K = {ExperimentConfig().planner.budget_k} of 576 cells, 1 km grid.",
            "",
            "| Policy | Coverage@K | Precision@K | True-loss coverage | Shift-week coverage | Response delay (days) | Brier skill |",
            "|---|---|---|---|---|---|---|",
        ]
        for p, r in rp.sort_values("coverage_mean").iterrows():
            lines.append(
                f"| {'**' + p + '**' if p == 'ALERT-GSG' else p} | {fmt_pct(r.coverage_mean, r.coverage_mean_sd)} | {fmt_pct(r.precision_mean, r.precision_mean_sd)} | "
                f"{fmt_pct(r.true_loss_coverage, r.true_loss_coverage_sd)} | {fmt_pct(r.shift_week_coverage)} | {r.response_delay_days:.1f} | {r.brier_skill:.3f} |"
            )
        lines += ["", "ALERT-GSG beats each policy in this many of the test worlds (coverage@K): " + ", ".join(f"{k}: {v}/{len(sim['seeds'])}" for k, v in sim["wins_vs"].items()), ""]
        if "closed_loop" in sim:
            cl = pd.DataFrame(sim["closed_loop"]).set_index("policy")
            lines += [
                "## 2. Closed loop: offenders react to the patrols",
                "",
                "| Policy | Logging reduced vs no patrol | True loss events | Groups caught |",
                "|---|---|---|---|",
            ]
            for p, r in cl.sort_values("loss_reduction_vs_no_patrol").iterrows():
                lines.append(f"| {'**' + p + '**' if p == 'ALERT-GSG' else p} | {fmt_pct(r.loss_reduction_vs_no_patrol, r.loss_reduction_vs_no_patrol_sd)} | {r.true_loss_events:.0f} ± {r.true_loss_events_sd:.0f} | {r.groups_caught:.1f} |")
            lines += ["", "ALERT-GSG reduces logging more than each policy in this many worlds: " + ", ".join(f"{k}: {v}/{len(sim['seeds'])}" for k, v in sim["closed_loop_wins_vs"].items()), ""]
        ab = pd.DataFrame(sim["ablations"]).set_index("variant")
        lines += ["## 3. Ablations (simulation)", "", "| Variant | Coverage@K | Coverage@K (randomised LP) | Brier skill |", "|---|---|---|---|"]
        for v, r in ab.iterrows():
            lines.append(f"| {v} | {fmt_pct(r.coverage, r.coverage_sd)} | {fmt_pct(r.coverage_randomised)} | {r.brier_skill:.3f} |")
        lines += ["", "## 4. Budget sweep (simulation)", "", "| Policy | " + " | ".join(f"K={k}" for k in BUDGETS) + " |", "|---|" + "---|" * len(BUDGETS)]
        for p, ser in sim["budget"].items():
            lines.append(f"| {p} | " + " | ".join(fmt_pct(float(ser[k] if k in ser else ser[str(k)])) for k in BUDGETS) + " |")
        lines.append("")
    return lines


def _lambda_section(scenario: str) -> list[str]:
    lines: list[str] = []
    val = RES_DIR / f"lambda_validation_{scenario}.csv"
    if val.exists():
        v = pd.read_csv(val)
        g = v.groupby("lambda", sort=False)[["replay_coverage", "closed_loop_reduction"]].agg(["mean", "std"])
        lines += [
            "## 5. Choosing the LP weight lambda (validation worlds 1-10 only)",
            "",
            "| lambda | Replay coverage@K | Closed-loop logging reduced |",
            "|---|---|---|",
        ]
        for lam, r in g.iterrows():
            lines.append(f"| {lam} | {fmt_pct(r[('replay_coverage', 'mean')], r[('replay_coverage', 'std')])} | {fmt_pct(r[('closed_loop_reduction', 'mean')], r[('closed_loop_reduction', 'std')])} |")
        lines.append("")
    studies = [(f"randomisation_{scenario}.json", "second validation worlds 11-20"), (f"randomisation_{scenario}_final.json", "final test worlds 21-30")]
    found = [(RES_DIR / f, label) for f, label in studies if (RES_DIR / f).exists()]
    if found:
        lines += [
            "## 6. Does randomised (Stackelberg) patrolling pay off?",
            "",
            "Paired closed-loop runs (each world x 3 random replicates), lambda=2 (randomised) minus lambda=0 (risk-ranked top-K):",
            "",
            "| Worlds | Runs | lambda=0 | lambda=2 | Difference (95% CI) | lambda=2 better in |",
            "|---|---|---|---|---|---|",
        ]
        for path, label in found:
            r = json.loads(path.read_text())
            d = r["lambda2_minus_lambda0"]
            lines.append(
                f"| {label} | {r['runs_per_lambda']} | {fmt_pct(r['lambda0_mean'])} | {fmt_pct(r['lambda2_mean'])} | "
                f"{d['mean_diff']:+.1%} ({d['ci95'][0]:+.1%} to {d['ci95'][1]:+.1%}) | {r['lambda2_better_share']:.0%} of runs |"
            )
        lines.append("")
    return lines


def _hansen_section(rr: dict) -> list[str]:
    d = rr["data_summary"]
    names = rr.get("display_names", {})
    rp = pd.DataFrame(rr["replay"]).set_index("policy")
    lines = [
        f"# Real data: {rr['region_name']}",
        "",
        f"{d['dataset']}. {d['forest_cells']:,} forested 1 km cells, {d['loss_pixels']:,} lost 30 m pixels "
        f"(~{d['loss_hectares']:,.0f} ha) in {d['years'][0]}-{d['years'][1]}. Training years {d['train_years'][0]}-{d['train_years'][1]}; "
        f"each year from {d['decision_years'][0]} is planned with only earlier years and scored on that year's loss. Budget K = {rr['K']} cells per year.",
        "",
        "| Policy | Coverage@K | Precision@K | New-cell coverage | Response delay (years) | Brier skill |",
        "|---|---|---|---|---|---|",
    ]
    for p, r in rp.sort_values("coverage_mean").iterrows():
        name = names.get(p, p)
        lines.append(
            f"| {'**' + name + '**' if p == 'ALERT-GSG' else name} | {fmt_pct(r.coverage_mean, r.coverage_std)} | {fmt_pct(r.precision_mean)} | "
            f"{fmt_pct(r.new_cell_coverage)} | {r.response_delay_years:.1f} | {r.brier_skill:.3f} |"
        )
    lines += ["", "Paired bootstrap over decision years, ALERT-GSG minus each policy (coverage@K):", ""]
    for b, v in rr["bootstrap"].items():
        lines.append(f"* {names.get(b, b)}: {v['mean_diff']:+.1%} (95% CI {v['ci95'][0]:+.1%} to {v['ci95'][1]:+.1%})")
    if "ablations" in rr:
        lines += ["", "| Variant | Coverage@K | Brier skill |", "|---|---|---|"]
        for a in rr["ablations"]:
            lines.append(f"| {a['variant']} | {fmt_pct(a['coverage'])} | {a['brier_skill']:.3f} |")
    if "budget" in rr:
        ks = sorted({int(k) for ser in rr["budget"].values() for k in ser})
        lines += ["", "| Policy | " + " | ".join(f"K={k}" for k in ks) + " |", "|---|" + "---|" * len(ks)]
        for p, ser in rr["budget"].items():
            lines.append(f"| {p} | " + " | ".join(fmt_pct(float(ser.get(k, ser.get(str(k), np.nan)))) for k in ks) + " |")
    lines.append("")
    return lines


def _real_section(rr: dict) -> list[str]:
    if rr.get("kind") == "hansen":
        return _hansen_section(rr)
    lines: list[str] = []
    if rr:
        rp = pd.DataFrame(rr["replay"]).set_index("policy")
        lines += [f"## Real data: {rr['region_name']}", "", f"Data: {json.dumps(rr['data_summary'])}", "", "| Policy | Coverage@K | Precision@K | New-cell coverage | Response delay (days) | Brier skill |", "|---|---|---|---|---|---|"]
        for p, r in rp.sort_values("coverage_mean").iterrows():
            lines.append(f"| {p} | {fmt_pct(r.coverage_mean, r.coverage_std)} | {fmt_pct(r.precision_mean)} | {fmt_pct(r.new_cell_coverage)} | {r.response_delay_days:.1f} | {r.brier_skill:.3f} |")
        lines.append("")
    return lines


def make_figures(sims: list[dict], real: list[dict]) -> None:
    figures.ensure_dir(FIG_DIR)
    for sim in sims:
        _sim_figures(sim)
    _real_figures(real)


def _sim_figures(sim: dict) -> None:
    sc = sim["scenario"]
    tag = f"{sc.capitalize()} world"
    if sim:
        rp = pd.DataFrame(sim["replay"])
        figures.bar_compare(
            rp.policy.tolist(), rp.coverage_mean.to_numpy(), rp.coverage_mean_sd.fillna(0).to_numpy(),
            f"Future high-confidence alerts covered ({tag}, replay)", "Coverage@K (mean ± SD over test worlds)",
            FIG_DIR / f"replay_coverage_{sc}.png", subtitle=f"Simulation, {len(sim['seeds'])} test worlds, K={ExperimentConfig().planner.budget_k} of 576 cells. Mean ± SD between worlds.",
        )
        if "closed_loop" in sim:
            cl = pd.DataFrame(sim["closed_loop"])
            cl = cl[cl.policy != "No patrol"]
            figures.bar_compare(
                cl.policy.tolist(), cl.loss_reduction_vs_no_patrol.to_numpy(), cl.loss_reduction_vs_no_patrol_sd.fillna(0).to_numpy(),
                f"Logging prevented when offenders adapt ({tag})", "Reduction in true loss events vs no patrol",
                FIG_DIR / f"closed_loop_{sc}.png", subtitle="Offenders observe patrols, get caught or displace. Mean ± SD over test worlds.",
            )
        ab = pd.DataFrame(sim["ablations"])
        figures.bar_compare(
            ab.variant.tolist(), ab.coverage.to_numpy(), ab.coverage_sd.fillna(0).to_numpy(),
            f"Ablations: what each component contributes ({tag})", "Coverage@K", FIG_DIR / f"ablations_{sc}.png",
        )
        figures.budget_curve(sim["budget"], FIG_DIR / f"budget_sweep_{sc}.png", title=f"Coverage vs patrol budget ({tag})")
        figures.calibration_plot({k: v for k, v in sim["calibration"].items() if k != "HMM greedy (no LP)"}, FIG_DIR / f"calibration_{sc}.png")


def _real_figures(real: list[dict]) -> None:
    for rr in real:
        if rr.get("kind") == "hansen":
            names = rr.get("display_names", {})
            rp = pd.DataFrame(rr["replay"])
            figures.bar_compare(
                [names.get(p, p) for p in rp.policy], rp.coverage_mean.to_numpy(), rp.coverage_std.fillna(0).to_numpy(),
                f"Real forest loss in {rr['region'].capitalize()}, Pakistan (2009-2024)" if rr["region"] == "hazara" else f"Real forest loss in {rr['region'].capitalize()}, Pakistan",
                "Next year's forest loss inside the K patrolled cells (mean ± SD over years)",
                FIG_DIR / f"real_hansen_{rr['region']}_coverage.png",
                subtitle=f"Hansen/UMD GFC v1.12, K={rr['K']} cells/year, decision years {rr['data_summary']['decision_years'][0]}-{rr['data_summary']['decision_years'][1]}",
            )
            if "budget" in rr:
                figures.budget_curve(rr["budget"], FIG_DIR / f"real_hansen_{rr['region']}_budget.png", title=f"Real forest loss covered vs budget ({rr['region'].capitalize()})")
            continue
        rp = pd.DataFrame(rr["replay"])
        figures.bar_compare(
            rp.policy.tolist(), rp.coverage_mean.to_numpy(), rp.coverage_std.fillna(0).to_numpy(),
            f"Real GFW alerts: {rr['region_name']}", "Coverage@K (mean ± SD over weeks)",
            FIG_DIR / f"real_{rr['region']}_coverage.png", subtitle=f"K={rr['K']}",
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="3 worlds, fewer extras")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 0))
    ap.add_argument("--no-closed-loop", action="store_true")
    ap.add_argument("--no-sim", action="store_true", help="skip simulation (only real data)")
    ap.add_argument("--scenario", nargs="*", default=["easy", "realistic"], choices=["easy", "realistic"])
    ap.add_argument("--real", nargs="*", default=[], help="GFW CSV file(s)")
    ap.add_argument("--region", nargs="*", default=["hazara"], help="region key per CSV")
    ap.add_argument("--K", type=int, default=20, help="budget for real regions")
    ap.add_argument("--hansen", nargs="*", default=None, help="run the Hansen real-data experiment for these regions (default: hazara diamer)")
    args = ap.parse_args()
    figures.ensure_dir(RES_DIR)

    sims = []
    for sc in args.scenario:
        path = RES_DIR / f"simulation_{sc}.json"
        if not args.no_sim:
            sim = run_simulation(args, sc)
            path.write_text(json.dumps(sim, indent=1, default=float))
        elif path.exists():
            sim = json.loads(path.read_text())
        else:
            continue
        sims.append(sim)

    real = []
    for i, path in enumerate(args.real):
        a = argparse.Namespace(**{**vars(args), "real": path, "region": args.region[min(i, len(args.region) - 1)]})
        rr = run_real(a)
        (RES_DIR / f"real_{rr['region']}.json").write_text(json.dumps(rr, indent=1, default=float))
        real.append(rr)
    if args.hansen is not None:
        from alertgsg.hansen import available

        for region in args.hansen or ["hazara", "diamer"]:
            if not available(region):
                print(f"skip Hansen {region}: run scripts/prepare_hansen.py first")
                continue
            rr = run_hansen(region, args.quick)
            (RES_DIR / f"real_hansen_{region}.json").write_text(json.dumps(rr, indent=1, default=float))
            real.append(rr)
    for p in sorted(RES_DIR.glob("real_*.json")):
        if not any(p.stem in (f"real_{r['region']}", f"real_hansen_{r['region']}") and (p.stem.startswith("real_hansen") == (r.get("kind") == "hansen")) for r in real):
            real.append(json.loads(p.read_text()))

    write_report(sims, real)
    make_figures(sims, real)
    print(f"\nWrote {RES_DIR / 'RESULTS.md'} and figures in {FIG_DIR}")
    print((RES_DIR / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
