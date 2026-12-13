"""Prepare real forest-loss data for Pakistan from the Hansen / UMD Global
Forest Change dataset (no account or API key needed).

Data: Hansen, M. C. et al. (2013). High-Resolution Global Maps of 21st-Century
Forest Cover Change. Science 342, 850-853. Version GFC-2024-v1.12 (loss years
2001-2024), University of Maryland / Google. Licence: CC BY 4.0.
https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/download.html

Two 10x10 degree tiles are used (40N_070E covers 30-40 N, 70-80 E, i.e. all of
Hazara and Diamer):
  * treecover2000: canopy cover % in 2000 per 30 m pixel
  * lossyear:      year of stand-replacing forest loss (1 = 2001 ... 24 = 2024)

For each study region (alertgsg/regions.py) the 30 m pixels are aggregated to
the project's 1 km grid: number of forest pixels (canopy >= 30%, the GFW
convention) and, per year, the number of those pixels lost. The small CSV
written to data/hansen/ is what the evaluation and dashboard use, so rasterio
and the large tiles are only needed to re-create it.

    pip install rasterio
    python scripts/prepare_hansen.py --download            # fetch the 2 tiles (~126 MB)
    python scripts/prepare_hansen.py --region hazara diamer
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alertgsg.grid import Grid  # noqa: E402
from alertgsg.regions import get_region  # noqa: E402

VERSION = "GFC-2024-v1.12"
BASE = f"https://storage.googleapis.com/earthenginepartners-hansen/{VERSION}"
TILE = "40N_070E"
RAW = ROOT / "data" / "raw" / "hansen"
OUT = ROOT / "data" / "hansen"
CANOPY_THRESHOLD = 30
FIRST_YEAR, LAST_YEAR = 2001, 2024


def tile_path(layer: str) -> Path:
    return RAW / f"Hansen_{VERSION}_{layer}_{TILE}.tif"


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for layer in ("treecover2000", "lossyear"):
        dest = tile_path(layer)
        if dest.exists():
            print(f"already have {dest.name}")
            continue
        url = f"{BASE}/{dest.name}"
        print(f"downloading {url} ...")
        urllib.request.urlretrieve(url, dest)
    print("done")


def prepare(region_key: str, cell_km: float = 1.0) -> pd.DataFrame:
    import rasterio
    from rasterio.windows import from_bounds

    region = get_region(region_key)
    grid = Grid.from_bbox(*region.bbox, cell_km=cell_km)
    s, w, n, e = grid.bounds
    with rasterio.open(tile_path("treecover2000")) as tc_src, rasterio.open(tile_path("lossyear")) as ly_src:
        win = from_bounds(w, s, e, n, transform=tc_src.transform).round_offsets().round_lengths()
        tc = tc_src.read(1, window=win)
        ly = ly_src.read(1, window=win)
        transform = tc_src.window_transform(win)
    rows, cols = np.indices(tc.shape)
    lon = transform.c + (cols + 0.5) * transform.a
    lat = transform.f + (rows + 0.5) * transform.e
    cell = grid.cell_of(lat.ravel(), lon.ravel())
    forest = (tc.ravel() >= CANOPY_THRESHOLD)
    inside = cell >= 0
    N = grid.n_cells
    total_px = np.bincount(cell[inside], minlength=N)
    forest_px = np.bincount(cell[inside & forest], minlength=N)
    years = list(range(FIRST_YEAR, LAST_YEAR + 1))
    loss = np.zeros((N, len(years)), dtype=np.int64)
    lyr = ly.ravel()
    for k, _ in enumerate(years):
        m = inside & forest & (lyr == k + 1)
        loss[:, k] = np.bincount(cell[m], minlength=N)
    clat, clon = grid.centroid(np.arange(N))
    r, c = grid.rc(np.arange(N))
    df = pd.DataFrame(
        {
            "cell": np.arange(N),
            "row": r,
            "col": c,
            "lat": np.round(clat, 6),
            "lon": np.round(clon, 6),
            "total_px": total_px,
            "forest_px": forest_px,
            "forest_frac": np.round(forest_px / np.maximum(total_px, 1), 4),
        }
    )
    for k, y in enumerate(years):
        df[f"loss_{y}"] = loss[:, k]
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="download the two Hansen tiles first")
    ap.add_argument("--region", nargs="*", default=["hazara", "diamer"])
    args = ap.parse_args()
    if args.download:
        download()
    OUT.mkdir(parents=True, exist_ok=True)
    for key in args.region:
        df = prepare(key)
        path = OUT / f"{key}_cells.csv"
        df.to_csv(path, index=False)
        loss_cols = [c for c in df.columns if c.startswith("loss_")]
        yearly = df[loss_cols].sum()
        print(
            f"{key}: {len(df)} cells, {(df.forest_px > 0).sum()} with forest, "
            f"{int(df.forest_px.sum()):,} forest pixels, {int(yearly.sum()):,} loss pixels 2001-2024 "
            f"(max year {yearly.idxmax()[5:]}: {int(yearly.max()):,}) -> {path.relative_to(ROOT)}"
        )


if __name__ == "__main__":
    main()
