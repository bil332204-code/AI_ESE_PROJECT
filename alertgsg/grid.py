"""Regular lat/lon grid of square cells (approximately cell_km x cell_km)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import GridConfig

KM_PER_DEG_LAT = 110.574


@dataclass
class Grid:
    lat0: float  # southern edge
    lon0: float  # western edge
    dlat: float  # cell height in degrees
    dlon: float  # cell width in degrees
    n_rows: int
    n_cols: int
    cell_km: float

    @classmethod
    def from_config(cls, cfg: GridConfig) -> "Grid":
        dlat = cfg.cell_km / KM_PER_DEG_LAT
        dlon = cfg.cell_km / (111.320 * math.cos(math.radians(cfg.center_lat)))
        return cls(
            lat0=cfg.center_lat - dlat * cfg.n_rows / 2,
            lon0=cfg.center_lon - dlon * cfg.n_cols / 2,
            dlat=dlat,
            dlon=dlon,
            n_rows=cfg.n_rows,
            n_cols=cfg.n_cols,
            cell_km=cfg.cell_km,
        )

    @classmethod
    def from_bbox(cls, south: float, west: float, north: float, east: float, cell_km: float = 1.0) -> "Grid":
        mid = (south + north) / 2
        dlat = cell_km / KM_PER_DEG_LAT
        dlon = cell_km / (111.320 * math.cos(math.radians(mid)))
        n_rows = max(1, math.ceil((north - south) / dlat))
        n_cols = max(1, math.ceil((east - west) / dlon))
        return cls(south, west, dlat, dlon, n_rows, n_cols, cell_km)

    @property
    def n_cells(self) -> int:
        return self.n_rows * self.n_cols

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(south, west, north, east)."""
        return (
            self.lat0,
            self.lon0,
            self.lat0 + self.dlat * self.n_rows,
            self.lon0 + self.dlon * self.n_cols,
        )

    # Row 0 is the southern-most row.
    def cell_of(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Cell id for each point, or -1 if outside the grid."""
        lat = np.asarray(lat, dtype=float)
        lon = np.asarray(lon, dtype=float)
        r = np.floor((lat - self.lat0) / self.dlat).astype(int)
        c = np.floor((lon - self.lon0) / self.dlon).astype(int)
        inside = (r >= 0) & (r < self.n_rows) & (c >= 0) & (c < self.n_cols)
        return np.where(inside, r * self.n_cols + c, -1)

    def rc(self, cell: np.ndarray | int) -> tuple[np.ndarray, np.ndarray]:
        cell = np.asarray(cell)
        return cell // self.n_cols, cell % self.n_cols

    def centroid(self, cell: np.ndarray | int) -> tuple[np.ndarray, np.ndarray]:
        r, c = self.rc(cell)
        return self.lat0 + (r + 0.5) * self.dlat, self.lon0 + (c + 0.5) * self.dlon

    def cell_polygon(self, cell: int) -> list[list[float]]:
        """[[lat, lon], ...] corners, for map drawing."""
        r, c = self.rc(cell)
        s, w = self.lat0 + r * self.dlat, self.lon0 + c * self.dlon
        n, e = s + self.dlat, w + self.dlon
        return [[float(s), float(w)], [float(n), float(w)], [float(n), float(e)], [float(s), float(e)]]

    def neighbor_matrix(self, radius: int = 1) -> np.ndarray:
        """Dense 0/1 adjacency (Chebyshev distance <= radius, no self loops)."""
        r, c = np.divmod(np.arange(self.n_cells), self.n_cols)
        dr = np.abs(r[:, None] - r[None, :])
        dc = np.abs(c[:, None] - c[None, :])
        adj = (np.maximum(dr, dc) <= radius).astype(float)
        np.fill_diagonal(adj, 0.0)
        return adj

    def distance_km(self, a: int, b: int) -> float:
        ra, ca = self.rc(a)
        rb, cb = self.rc(b)
        return float(math.hypot(ra - rb, ca - cb) * self.cell_km)
