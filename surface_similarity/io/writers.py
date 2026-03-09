"""Output writers: JSON summary, CSV files, and run log.

No scientific logic — pure I/O.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# summary.json
# ---------------------------------------------------------------------------

def write_summary_json(
    output_dir: str,
    *,
    version: str,
    mode: str,
    reference: str,
    test: str,
    s_global: float,
    s_epitope: Optional[float],
    cov: float,
    q_norm: float,
    t_norm: float,
    active_components: list[str],
    surface_counts: dict[str, int],
    top_divergent: list[dict],
    charge_summary: dict,
    parameters: dict,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    data = {
        "version": version,
        "mode": mode,
        "reference": reference,
        "test": test,
        "scores": {
            "S_global":          _fmt(s_global),
            "S_epitope":         _fmt(s_epitope) if s_epitope is not None else None,
            "COV":               _fmt(cov),
            "Q_norm":            _fmt(q_norm),
            "T_norm":            _fmt(t_norm),
            "components_active": active_components,
        },
        "surface_residue_counts": surface_counts,
        "top_divergent_positions": top_divergent,
        "charge_map_summary": charge_summary,
        "parameters": parameters,
    }
    path = os.path.join(output_dir, "summary.json")
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    log.info("Written: %s", path)


def _fmt(v: Any) -> Any:
    if isinstance(v, float) and np.isnan(v):
        return None
    if isinstance(v, (np.floating, np.integer)):
        return float(round(float(v), 6))
    if isinstance(v, float):
        return round(v, 6)
    return v


# ---------------------------------------------------------------------------
# per_residue_scores.csv
# ---------------------------------------------------------------------------

def write_per_residue_csv(output_dir: str, df: pd.DataFrame) -> None:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "per_residue_scores.csv")
    df.to_csv(path, index=False, float_format="%.4f")
    log.info("Written: %s", path)


# ---------------------------------------------------------------------------
# charge_map.csv
# ---------------------------------------------------------------------------

def write_charge_map_csv(output_dir: str, df: pd.DataFrame) -> None:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "charge_map.csv")
    df.to_csv(path, index=False, float_format="%.4f")
    log.info("Written: %s", path)


# ---------------------------------------------------------------------------
# batch_summary.csv
# ---------------------------------------------------------------------------

def write_batch_csv(output_dir: str, df: pd.DataFrame) -> None:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "batch_summary.csv")
    df.to_csv(path, index=False, float_format="%.4f")
    log.info("Written: %s", path)


# ---------------------------------------------------------------------------
# run.log handler setup
# ---------------------------------------------------------------------------

def setup_run_log(output_dir: str) -> logging.FileHandler:
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "run.log")
    handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s — %(message)s"))
    return handler
