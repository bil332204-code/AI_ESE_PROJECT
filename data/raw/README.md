# Real alert data

Put Global Forest Watch exports here, created with `scripts/download_gfw.py`:

| File | Region | Dataset |
|---|---|---|
| `hazara_dist.csv` | Hazara forests (Galiyat, Siran, Kaghan) | DIST-ALERT (`umd_glad_dist_alerts`) |
| `diamer_dist.csv` | Diamer / Astore, Gilgit-Baltistan | DIST-ALERT |

Files are aggregated to ~250 m points with a pixel `count`, so they stay small enough to commit.
The dashboard and `scripts/run_evaluation.py --real ...` pick them up automatically.

Source and licence: Global Forest Watch, World Resources Institute, https://www.globalforestwatch.org/ (CC BY 4.0).
