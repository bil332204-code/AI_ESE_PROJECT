"""Is randomised (Stackelberg) patrolling worth it? Paired comparison of the
LP with strategic weight lambda=2 against lambda=0 (deterministic top-K) in
the closed-loop simulator, over test worlds x replicates.

    python scripts/randomisation_study.py --scenario realistic
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alertgsg.config import scenario_config  # noqa: E402
from alertgsg.evaluation import paired_bootstrap, run_closed_loop  # noqa: E402

# Seeds 11-20 were the second validation set; pass --seeds 21 30 to confirm on the final test worlds.
TEST_SEEDS = list(range(11, 21))


def job(scenario: str, seed: int, rep: int, lam: float) -> dict:
    df = run_closed_loop(scenario_config(scenario), ["ALERT-GSG", "No patrol"], strategic_weight=lam, seed=seed, replicate=rep)
    return {"seed": seed, "replicate": rep, "lambda": lam, "reduction": float(df.loc["ALERT-GSG", "loss_reduction_vs_no_patrol"]), "caught": int(df.loc["ALERT-GSG", "groups_caught"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="realistic", choices=["easy", "realistic"])
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--seeds", nargs=2, type=int, default=[11, 20], help="first and last world seed")
    ap.add_argument("--tag", default="", help="suffix for the output file")
    args = ap.parse_args()
    seeds = list(range(args.seeds[0], args.seeds[1] + 1))
    tasks = [(args.scenario, s, r, lam) for s in seeds for r in range(args.replicates) for lam in (0.0, 2.0)]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(job, *zip(*tasks)))
    df = pd.DataFrame(rows)
    piv = df.pivot_table(index=["seed", "replicate"], columns="lambda", values="reduction")
    diff = paired_bootstrap(piv[2.0].to_numpy(), piv[0.0].to_numpy())
    out = {
        "scenario": args.scenario,
        "seeds": [seeds[0], seeds[-1]],
        "runs_per_lambda": int(len(piv)),
        "lambda0_mean": float(piv[0.0].mean()),
        "lambda2_mean": float(piv[2.0].mean()),
        "lambda2_minus_lambda0": diff,
        "lambda2_better_share": float((piv[2.0] > piv[0.0]).mean()),
    }
    print(json.dumps(out, indent=1))
    res = ROOT / "outputs" / "results"
    res.mkdir(parents=True, exist_ok=True)
    (res / f"randomisation_{args.scenario}{args.tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
