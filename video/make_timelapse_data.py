"""Export real ALERT-GSG output (simulated realistic world) for the video's
"model in action" time-lapse scene: per week the HMM risk map, the visible new
alerts, both patrol plans, the true hidden logging and the running scores.

    python video/make_timelapse_data.py      # writes video/data/timelapse.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alertgsg import service  # noqa: E402

FIRST_WEEK, N_WEEKS = 96, 12


def main() -> None:
    sc = service.get_scenario("sim-realistic")
    g = sc.grid
    weeks = []
    cum = {"ours": 0.0, "base": 0.0, "total": 0.0}
    for w in range(FIRST_WEEK, FIRST_WEEK + N_WEEKS):
        v = service.week_view(sc, w)
        risk = np.zeros(g.n_cells)
        for cell, r, *_ in v["cells"]:
            risk[cell] = r
        alerts = {}
        for a in v["alerts"]:  # everything visible at the decision (last 4 weeks)
            c = int(g.cell_of(np.array([a["lat"]]), np.array([a["lon"]]))[0])
            key = (c, a["conf"] != "low")
            alerts[key] = min(alerts.get(key, 9), a["age"])
        new_alerts = [[c, hi, age] for (c, hi), age in alerts.items()]
        cum["ours"] += v["ours"]["caught"]
        cum["base"] += v["baseline"]["caught"]
        cum["total"] += v["future_total"]
        weeks.append(
            {
                "week": w,
                "date": v["date"],
                "risk": np.round(risk / max(risk.max(), 1e-9), 3).tolist(),
                "alerts": new_alerts,
                "ours": v["ours"]["cells"],
                "base": v["baseline"]["cells"],
                "truth": [c for c, _ in v.get("truth", [])],
                "caught": [v["ours"]["caught"], v["baseline"]["caught"], v["future_total"]],
                "cum": [cum["ours"], cum["base"], cum["total"]],
            }
        )
    out = {
        "rows": g.n_rows,
        "cols": g.n_cols,
        "forest": sc.ds.cell_info["forest"].astype(int).tolist(),
        "roads": sc.ds.cell_info["road"].astype(int).tolist(),
        "posts": [int(p) for p in sc.posts],
        "weeks": weeks,
    }
    path = ROOT / "video" / "data" / "timelapse.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    print(f"wrote {path.relative_to(ROOT)}: weeks {weeks[0]['date']} to {weeks[-1]['date']}, cumulative ours {cum['ours']:.0f} vs base {cum['base']:.0f} of {cum['total']:.0f}")


if __name__ == "__main__":
    main()
