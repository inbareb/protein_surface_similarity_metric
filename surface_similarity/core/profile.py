"""Physicochemical surface profile vectors and z-score normalization.

All functions are pure — no I/O.
"""

from __future__ import annotations

import logging
import numpy as np

from surface_similarity.core.constants import (
    AA_ORDER,
    FEATURE_STATS,
    FEATURE_TABLES,
    VALID_FEATURES,
)

log = logging.getLogger(__name__)


def resolve_feature_set(feature_str: str) -> list[str]:
    """Parse a comma-separated feature string into a validated list.

    Raises ValueError if the resolved set is empty or contains unknowns.
    """
    features = [f.strip() for f in feature_str.split(",") if f.strip()]
    unknown = [f for f in features if f not in VALID_FEATURES]
    if unknown:
        raise ValueError(f"Unknown profile features: {unknown}. Valid: {sorted(VALID_FEATURES)}")
    if not features:
        raise ValueError("At least one profile feature must be active.")
    return features


def compute_profile(residues: list[str], feature_set: list[str]) -> np.ndarray:
    """Compute mean surface feature vector Φ_k.

    Parameters
    ----------
    residues    : list of one-letter AA codes of surface-exposed residues
    feature_set : list of active feature keys

    Returns
    -------
    phi : shape (len(feature_set),) — mean value per feature
    """
    if not feature_set:
        raise ValueError("feature_set must not be empty.")
    if not residues:
        return np.zeros(len(feature_set))

    rows = []
    for aa in residues:
        row = [FEATURE_TABLES[feat].get(aa, 0.0) for feat in feature_set]
        rows.append(row)
    arr = np.array(rows, dtype=float)
    return arr.mean(axis=0)


def zscore_profile(phi: np.ndarray, feature_set: list[str]) -> np.ndarray:
    """Z-score normalize a profile vector using hardcoded population statistics.

    Parameters
    ----------
    phi         : raw mean profile vector, shape (len(feature_set),)
    feature_set : list of active feature keys (same order as phi)

    Returns
    -------
    phi_z : z-scored vector, shape (len(feature_set),)
    """
    phi_z = np.empty_like(phi)
    for d, feat in enumerate(feature_set):
        mu, sigma = FEATURE_STATS[feat]
        if sigma == 0.0:
            phi_z[d] = 0.0
        else:
            phi_z[d] = (phi[d] - mu) / sigma
    return phi_z


def profile_similarity(
    residues_ref: list[str],
    residues_var: list[str],
    feature_set: list[str],
) -> float:
    """Compute P ∈ [0, 1] — physicochemical profile similarity.

    Uses z-scored mean surface feature vectors.
    Logs a warning and returns 1.0 if the denominator is zero.
    """
    phi_ref = compute_profile(residues_ref, feature_set)
    phi_var = compute_profile(residues_var, feature_set)

    phi_ref_z = zscore_profile(phi_ref, feature_set)
    phi_var_z = zscore_profile(phi_var, feature_set)

    num = np.linalg.norm(phi_ref_z - phi_var_z)
    denom = np.linalg.norm(phi_ref_z) + np.linalg.norm(phi_var_z)

    if denom == 0.0:
        log.warning("Zero-norm profile: both z-scored profile vectors have zero norm; setting P = 1.0")
        return 1.0

    p = 1.0 - num / denom
    return float(np.clip(p, 0.0, 1.0))
