"""Choose the LP's strategic weight (lambda) on VALIDATION worlds only.

Test worlds (scripts/run_evaluation.py) use different seeds, so the reported
results are not tuned on the data they are scored on.

    python scripts/validate_lambda.py --scenario realistic
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alertgsg.config import scenario_config  # noqa: E402
from alertgsg.evaluation import reachable_mask, run_closed_loop, run_replay, sim_dataset  # noqa: E402

VALIDATION_SEEDS = list(range(1, 11))  # test worlds are 11-20
LAMBDAS = [0.0, 0.5, 2.0, 8.0, None]


def job(scenario: str, seed: int, lam):
    cfg = scenario_config(scenario)
    ds = sim_dataset(cfg, seed)
    allowed, _ = reachable_mask(ds)
    rep = run_replay(ds, cfg, ["ALERT-GSG"], allowed=allowed, strategic_weight=lam)
    cl = run_closed_loop(cfg, ["ALERT-GSG", "No patrol"], strategic_weight=lam, seed=seed)
    return {
        "scenario": scenario,
        "seed": seed,
        "lambda": "minimax" if lam is None else lam,
        "replay_coverage": rep.summary.loc["ALERT-GSG", "coverage_mean"],
        "closed_loop_reduction": cl.loc["ALERT-GSG", "loss_reduction_vs_no_patrol"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="realistic", choices=["easy", "realistic"])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()
    tasks = [(args.scenario, s, lam) for s in VALIDATION_SEEDS for lam in LAMBDAS]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(job, *zip(*tasks)))
    df = pd.DataFrame(rows)
    agg = df.groupby("lambda", sort=False)[["replay_coverage", "closed_loop_reduction"]].agg(["mean", "std"]).round(3)
    print(agg.to_string())
    out = ROOT / "outputs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"lambda_validation_{args.scenario}.csv", index=False)
    print(f"saved {out / f'lambda_validation_{args.scenario}.csv'}")


if __name__ == "__main__":
    main()
