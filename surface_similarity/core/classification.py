"""Surface regime classification: A (shared), B (ref only), C (variant only).

All functions are pure — no I/O.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from surface_similarity.core.constants import MAX_SASA_MILLER

Regime = Literal["A", "B", "C", "buried"]


def compute_rsasa(sasa: float, amino_acid: str) -> float:
    """Compute relative SASA for a residue given its absolute SASA.

    Falls back gracefully for unknown residues (returns 0.0).
    """
    max_s = MAX_SASA_MILLER.get(amino_acid)
    if max_s is None or max_s == 0:
        return 0.0
    return sasa / max_s


def classify_regimes(
    sasa_ref: list[float],
    aa_ref: list[str],
    sasa_var: list[float],
    aa_var: list[str],
    threshold: float = 30.0,
    threshold_type: str = "absolute",
    partial_zone: bool = False,
) -> tuple[list[Regime], list[float]]:
    """Classify each aligned position into surface regime.

    Parameters
    ----------
    sasa_ref, sasa_var : per-position SASA (NaN = gap)
    aa_ref, aa_var     : one-letter amino acid codes ('-' for gap)
    threshold          : SASA cutoff
    threshold_type     : 'absolute' (Å²) or 'relative' (fraction)
    partial_zone       : if True, rSASA in [0.10, 0.20) gets weight 0.5

    Returns
    -------
    regimes : regime label per position
    weights : partial-zone weight per position (1.0 or 0.5); used by callers
              to scale positional weights when partial_zone is active.
    """
    n = len(sasa_ref)
    regimes: list[Regime] = []
    partial_weights: list[float] = []

    for i in range(n):
        sr = sasa_ref[i]
        sv = sasa_var[i]
        aar = aa_ref[i]
        aav = aa_var[i]

        # Determine exposure booleans
        exp_ref, pw_ref = _is_exposed(sr, aar, threshold, threshold_type, partial_zone)
        exp_var, pw_var = _is_exposed(sv, aav, threshold, threshold_type, partial_zone)

        if exp_ref and exp_var:
            regimes.append("A")
            partial_weights.append(min(pw_ref, pw_var))
        elif exp_ref and not exp_var:
            regimes.append("B")
            partial_weights.append(pw_ref)
        elif not exp_ref and exp_var:
            regimes.append("C")
            partial_weights.append(pw_var)
        else:
            regimes.append("buried")
            partial_weights.append(1.0)

    return regimes, partial_weights


def _is_exposed(
    sasa: float,
    aa: str,
    threshold: float,
    threshold_type: str,
    partial_zone: bool,
) -> tuple[bool, float]:
    """Return (is_exposed, partial_weight).

    partial_weight is 0.5 for residues in the partial zone, 1.0 otherwise.
    """
    if np.isnan(sasa) or aa == "-":
        # Gap: treat as buried
        return False, 1.0

    rsasa = compute_rsasa(sasa, aa)

    if threshold_type == "relative":
        value = rsasa
    else:
        value = sasa

    # Partial zone applies only when using rSASA semantics
    if partial_zone:
        # Compute rSASA regardless of threshold_type
        if rsasa >= 0.20:
            return True, 1.0
        elif rsasa >= 0.10:
            return True, 0.5
        else:
            return False, 1.0
    else:
        return value >= threshold, 1.0
