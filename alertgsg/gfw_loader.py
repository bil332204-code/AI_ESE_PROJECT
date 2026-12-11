"""Load real Global Forest Watch alert exports into the standard alert table.

Supported inputs (CSV):
* GFW Data API query results for the integrated deforestation alerts
  (``gfw_integrated_alerts__date`` / ``gfw_integrated_alerts__confidence``),
* DIST-ALERT, GLAD-L, GLAD-S2 or RADD query results (``*__date`` /
  ``*__confidence`` columns),
* any CSV with latitude / longitude / date / confidence columns.

An optional count column (e.g. ``count`` or ``alert__count``) is used as a
pixel weight when the export is already aggregated.

The loader produces the same columns the simulator produces, so everything
downstream is identical for real and simulated data:

    latitude, longitude, alert_date, confidence ('low'|'high'|'highest'),
    published_date, count, [tree_cover %]

GFW exports do not contain a publication date. ``published_date`` is set to
``alert_date + assumed_lag_days`` (a documented modelling assumption).

Data source and licence: Global Forest Watch, World Resources Institute,
https://www.globalforestwatch.org/ (alert datasets are CC BY 4.0).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

_CONF_MAP = {
    "low": "low",
    "nominal": "low",
    "medium": "low",
    "2": "low",
    "high": "high",
    "3": "high",
    "highest": "highest",
    "very high": "highest",
    "4": "highest",
}


def _find(cols: list[str], patterns: list[str]) -> str | None:
    lower = {c: c.lower() for c in cols}
    for pat in patterns:
        for c, lc in lower.items():
            if re.search(pat, lc):
                return c
    return None


def normalise_confidence(values: pd.Series) -> pd.Series:
    s = values.astype(str).str.strip().str.lower()
    s = s.str.replace(r"\.0$", "", regex=True)
    out = s.map(_CONF_MAP)
    return out.fillna("low")


def load_gfw_csv(path: str | Path, assumed_lag_days: int = 7) -> pd.DataFrame:
    df = pd.read_csv(path)
    return standardise_alerts(df, assumed_lag_days=assumed_lag_days)


def standardise_alerts(df: pd.DataFrame, assumed_lag_days: int = 7) -> pd.DataFrame:
    cols = list(df.columns)
    lat = _find(cols, [r"^latitude$", r"^lat$", r"lat"])
    lon = _find(cols, [r"^longitude$", r"^lon$", r"^lng$", r"lon", r"lng"])
    date = _find(cols, [r"^alert_date$", r"__date$", r"date"])
    conf = _find(cols, [r"^confidence$", r"__confidence$", r"conf"])
    count = _find(cols, [r"^count$", r"__count$", r"^pixels$"])
    tree = _find(cols, [r"^tree_cover$", r"tree_cover_density.*percent", r"tree_cover", r"treecover"])
    missing = [n for n, c in [("latitude", lat), ("longitude", lon), ("date", date)] if c is None]
    if missing:
        raise ValueError(f"Could not find column(s) {missing} in alert file. Columns present: {cols}")

    out = pd.DataFrame(
        {
            "latitude": pd.to_numeric(df[lat], errors="coerce"),
            "longitude": pd.to_numeric(df[lon], errors="coerce"),
            "alert_date": pd.to_datetime(df[date], errors="coerce"),
        }
    )
    out["confidence"] = normalise_confidence(df[conf]) if conf else "high"
    out["count"] = pd.to_numeric(df[count], errors="coerce").fillna(1.0) if count else 1.0
    if tree:
        out["tree_cover"] = pd.to_numeric(df[tree], errors="coerce")
    out = out.dropna(subset=["latitude", "longitude", "alert_date"]).reset_index(drop=True)
    out["published_date"] = out["alert_date"] + pd.Timedelta(days=int(assumed_lag_days))
    return out


def summarise(alerts: pd.DataFrame) -> dict:
    """Quick coverage check (proposal 'first task': is coverage usable?)."""
    if alerts.empty:
        return {"n_rows": 0}
    weeks = alerts["alert_date"].dt.to_period("W")
    return {
        "n_rows": int(len(alerts)),
        "pixels": float(alerts.get("count", pd.Series(np.ones(len(alerts)))).sum()),
        "first_date": str(alerts["alert_date"].min().date()),
        "last_date": str(alerts["alert_date"].max().date()),
        "weeks_with_alerts": int(weeks.nunique()),
        "confidence_share": alerts["confidence"].value_counts(normalize=True).round(3).to_dict(),
        "bbox": [
            float(alerts.latitude.min()),
            float(alerts.longitude.min()),
            float(alerts.latitude.max()),
            float(alerts.longitude.max()),
        ],
    }
