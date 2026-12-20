"""Project configuration, paths, and universe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_ifind_dir() -> Path | None:
    raw = os.environ.get("BARRA_IFIND_DIR", "").strip()
    return Path(raw) if raw else None


@dataclass(slots=True)
class BarraConfig:
    """Centralized configuration for data paths, dates, and model hyperparameters."""

    root_dir: Path = field(default_factory=_default_root)
    start_date: str = "2022-06-01"
    end_date: str = "2026-12-18"
    universe_mode: str = "hs300"  # "hs300" for fast MVP, "csi800" for full run
    ifind_dir: Path | None = field(default_factory=_default_ifind_dir)
    max_ifind_basic_points_per_run: int = 120_000

    # A-share regime & estimation universe thresholds
    min_listing_calendar_days: int = 180
    mad_winsor_scale: float = 5.2

    # Risk estimator half-lives (trading days)
    var_halflife: int = 63
    corr_halflife: int = 180
    nw_lags_factor: int = 2
    nw_lags_specific: int = 4
    eigen_mc_simulations: int = 500
    forecast_horizon: int = 21  # 21 trading days (~1 month) for Bias evaluation

    @property
    def data_dir(self) -> Path:
        return self.root_dir / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def warehouse_path(self) -> Path:
        return self.data_dir / "warehouse.duckdb"

    @property
    def reports_dir(self) -> Path:
        return self.root_dir / "reports" / "generated"

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.processed_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)
