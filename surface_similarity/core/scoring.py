"""Core scoring functions: s_i, weights, COV, Q, T, S.

Formula:  S = COV_eff · (α·Q_norm + (1−α)·T_norm)

  COV  ∈ [0,1]  fraction of reference surface also exposed in test
  Q    ∈ [0,1]  substitution quality at shared surface (regime A)
  T    ∈ [0,1]  topology penalty — reference residues buried in test (regime B)
  α    ∈ [0,1]  weight on Q vs T  (default 1.0 → Q only, T ignored)

P (physicochemical profile similarity) has been removed — it loses positional
information and is not useful for cross-reactivity prediction.

SASA is used only as a classification threshold (is a residue exposed or not).
Uniform positional weights (w_i = 1.0 for every surface residue) are the default.
Pass sasa_weighted=True to recover the original SASA-proportional weighting.
"""

from __future__ import annotations

import logging

import numpy as np

from surface_similarity.core.matrix import SurfaceMatrix

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-residue score
# ---------------------------------------------------------------------------

def per_residue_scores(
    aa_ref: list[str],
    aa_test: list[str],
    regimes: list[str],
    matrix: SurfaceMatrix,
) -> np.ndarray:
    """Compute s_i ∈ [-1, 1] for each aligned position.

    Regime A: M(aa_ref, aa_test)
    Regime B: M(aa_ref, 'b')   — ref exposed, test buried
    Regime C: M(aa_test, 'b')  — ref buried, test exposed
    Buried:   NaN
    """
    n = len(regimes)
    scores = np.full(n, np.nan)
    for i, regime in enumerate(regimes):
        if regime == "A":
            scores[i] = matrix.lookup(aa_ref[i], aa_test[i])
        elif regime == "B":
            scores[i] = matrix.lookup(aa_ref[i], "b")
        elif regime == "C":
            scores[i] = matrix.lookup(aa_test[i], "b")
    return scores


# ---------------------------------------------------------------------------
# Positional weights
# ---------------------------------------------------------------------------

def positional_weights(
    regimes: list[str],
    sasa_weighted: bool = False,
    sasa_ref: list[float] | None = None,
    sasa_test: list[float] | None = None,
    sasa_max: float = 1.0,
    partial_zone_weights: list[float] | None = None,
) -> np.ndarray:
    """Compute w_i per aligned position.

    Default (sasa_weighted=False):
      w_i = 1.0 for any surface regime (A, B, C), 0.0 for buried.
      SASA is used only as a classification threshold — every exposed residue
      counts equally regardless of how exposed it is.

    Optional (sasa_weighted=True):
      Regime A: min(SASA_ref, SASA_test) / SASA_max
      Regime B: SASA_ref / SASA_max
      Regime C: SASA_test / SASA_max
      More exposed residues contribute proportionally more to Q and T.

    partial_zone_weights: optional per-position scaling [0.5 or 1.0].
    """
    n = len(regimes)
    weights = np.zeros(n)

    if sasa_max <= 0:
        sasa_max = 1.0

    for i, regime in enumerate(regimes):
        if regime == "buried":
            w = 0.0
        elif not sasa_weighted:
            w = 1.0
        else:
            sr = (sasa_ref[i] if sasa_ref and not np.isnan(sasa_ref[i]) else 0.0)
            sv = (sasa_test[i] if sasa_test and not np.isnan(sasa_test[i]) else 0.0)
            if regime == "A":
                w = min(sr, sv) / sasa_max
            elif regime == "B":
                w = sr / sasa_max
            else:  # C
                w = sv / sasa_max

        if partial_zone_weights is not None and regime != "buried":
            w *= partial_zone_weights[i]

        weights[i] = w

    return weights


# ---------------------------------------------------------------------------
# COV
# ---------------------------------------------------------------------------

def cov_score(
    regimes: list[str],
    mode: str = "baseline",
) -> float:
    """Surface coverage COV ∈ [0, 1].

    baseline:  |A| / (|A|+|B|)
      "What fraction of the reference's surface is also exposed in the test?"
      Appropriate for cross-reactivity: an antibody raised against the reference
      cares only about whether the reference surface is preserved in the test.
      New surface on the test protein (regime C) is irrelevant and ignored.

    symmetric: |A| / (|A|+|B|+|C|)
      "What fraction of either protein's surface is shared?"
      Penalises both gains and losses of surface. Use when comparing two
      proteins without a clear reference/test asymmetry.
    """
    n_A = sum(1 for r in regimes if r == "A")
    n_B = sum(1 for r in regimes if r == "B")
    n_C = sum(1 for r in regimes if r == "C")

    denom = (n_A + n_B + n_C) if mode == "symmetric" else (n_A + n_B)
    return n_A / denom if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# Q (substitution quality)
# ---------------------------------------------------------------------------

def q_score(
    s_i: np.ndarray,
    weights: np.ndarray,
    regimes: list[str],
) -> float:
    """Q_norm ∈ [0, 1].

    Q_raw = weighted mean of s_i over regime-A positions only.
    Q_norm = (Q_raw + 1) / 2  → maps [-1, 1] to [0, 1].

    With uniform weights: simple arithmetic mean of matrix scores at shared
    surface positions.  Q_norm = 1.0 means all shared residues are identical;
    Q_norm = 0.0 means all shared residues are maximally divergent.
    """
    mask = np.array([r == "A" for r in regimes])
    if not mask.any():
        return 0.0

    w_A = weights[mask]
    denom = w_A.sum()
    if denom == 0:
        return 0.0

    q_raw = float(np.nansum(w_A * s_i[mask]) / denom)
    return (q_raw + 1.0) / 2.0


# ---------------------------------------------------------------------------
# T (topology / burial penalty)
# ---------------------------------------------------------------------------

def t_score(
    s_i: np.ndarray,
    weights: np.ndarray,
    regimes: list[str],
    mode: str = "baseline",
) -> float:
    """T_norm ∈ [0, 1].

    Penalises reference-surface residues that are buried in the test protein
    (regime B).  T_norm = 1.0 means no topology change; T_norm < 1.0 means
    some reference-surface residues are buried in the test.

    baseline:  T_raw = Σ_{B} w_i·s_i / |R_ref|      (only B positions penalise)
    symmetric: T_raw = (Σ_{B} + Σ_{C}) w_i·s_i / |R_ref ∪ R_test|
    T_norm = 1 + T_raw   (T_raw ∈ [-1, 0] by construction, so T_norm ∈ [0, 1])
    """
    n_A = sum(1 for r in regimes if r == "A")
    n_B = sum(1 for r in regimes if r == "B")
    n_C = sum(1 for r in regimes if r == "C")

    mask_B = np.array([r == "B" for r in regimes])
    mask_C = np.array([r == "C" for r in regimes])

    if mode == "symmetric":
        denom = n_A + n_B + n_C
        numerator = (float(np.nansum(weights[mask_B] * s_i[mask_B]))
                     + float(np.nansum(weights[mask_C] * s_i[mask_C])))
    else:
        denom = n_A + n_B
        numerator = float(np.nansum(weights[mask_B] * s_i[mask_B]))

    if denom == 0:
        return 1.0

    return 1.0 + numerator / denom


# ---------------------------------------------------------------------------
# Final score S
# ---------------------------------------------------------------------------

def final_score(
    cov: float,
    q_norm: float,
    t_norm: float,
    alpha: float = 1.0,
    active_components: set[str] | None = None,
) -> float:
    """S = COV_eff · (α·Q_norm + (1−α)·T_norm)

    active_components: subset of {'cov', 'q', 't'}.
      Disabled components are replaced by their neutral value:
        COV → 1.0  (no coverage penalty)
        Q   → 1.0  (assume all substitutions are identical)
        T   → 1.0  (assume no topology change)

    Default α = 1.0 means T is ignored even if 't' is active — raise α < 1
    to include the topology penalty.

    Raises ValueError if α ∉ [0, 1].
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"α = {alpha} is outside [0, 1].")

    if active_components is None:
        active_components = {"cov", "q"}

    cov_eff = cov if "cov" in active_components else 1.0

    has_q = "q" in active_components
    has_t = "t" in active_components

    if has_q and has_t:
        qt = alpha * q_norm + (1.0 - alpha) * t_norm
    elif has_q:
        qt = q_norm
    elif has_t:
        qt = t_norm
    else:
        return float(np.clip(cov_eff, 0.0, 1.0))

    s = float(np.clip(cov_eff * qt, 0.0, 1.0))
    return s


# ---------------------------------------------------------------------------
# Sanity checks — warn only, never abort
# ---------------------------------------------------------------------------

def run_sanity_checks(
    s_i: np.ndarray,
    s_global: float,
    t_norm: float,
    regimes: list[str],
    weights: np.ndarray,
) -> None:
    """Log warnings for any invariant violations."""
    finite_mask = ~np.isnan(s_i)
    if finite_mask.any():
        bad = finite_mask & ((s_i < -1.0 - 1e-9) | (s_i > 1.0 + 1e-9))
        if bad.any():
            log.warning("SANITY: %d positions have s_i outside [-1, 1].", bad.sum())

    for i, regime in enumerate(regimes):
        if regime == "buried" and not np.isnan(s_i[i]):
            log.warning("SANITY: buried position %d has s_i = %.4f.", i, s_i[i])

    if not (0.0 <= s_global <= 1.0):
        log.warning("SANITY: S = %.4f outside [0, 1].", s_global)

    if not (0.0 <= t_norm <= 1.0 + 1e-6):
        log.warning("SANITY: T_norm = %.4f outside [0, 1].", t_norm)
