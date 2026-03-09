"""Pair-mode pipeline orchestration.

Wires together io/, core/, glycosylation, and returns all results as
plain data structures.  No I/O beyond SASA computation and PDB reading.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from surface_similarity.core.classification import classify_regimes, compute_rsasa
from surface_similarity.core.constants import FORMAL_CHARGE
from surface_similarity.core.matrix import SurfaceMatrix
from surface_similarity.core.scoring import (
    cov_score,
    final_score,
    per_residue_scores,
    positional_weights,
    q_score,
    run_sanity_checks,
    t_score,
)
from surface_similarity.glycosylation import detect_sequons
from surface_similarity.io.alignment import align, AlignmentResult
from surface_similarity.io.pdb_reader import read_chain, ResidueRecord
from surface_similarity.io.sasa_compute import compute_sasa

log = logging.getLogger(__name__)


@dataclass
class PairResult:
    s_global: float
    s_epitope: Optional[float]
    cov: float
    q_norm: float
    t_norm: float
    active_components: list[str]
    surface_counts: dict
    per_residue_df: pd.DataFrame
    charge_map_df: pd.DataFrame
    charge_summary: dict
    top_divergent: list[dict]
    alignment: AlignmentResult
    residues_ref: list[ResidueRecord]
    residues_test: list[ResidueRecord]
    alpha: float = 1.0


def run_pair(
    *,
    pdb1: Optional[str] = None,
    pdb2: Optional[str] = None,
    sasa1_path: Optional[str] = None,
    sasa2_path: Optional[str] = None,
    chain1: str = "A",
    chain2: str = "A",
    matrix: SurfaceMatrix,
    mode: str = "baseline",
    threshold: float = 30.0,
    threshold_type: str = "absolute",
    partial_zone: bool = False,
    alpha: float = 1.0,
    active_components: Optional[set[str]] = None,
    sasa_weighted: bool = False,
    alignment_method: str = "auto",
    probe_radius: float = 1.4,
    include_hetero: bool = False,
    epitope_path: Optional[str] = None,
    top_n: int = 10,
) -> PairResult:
    """Run the full pair-mode scoring pipeline.

    Returns a PairResult with all computed values.

    Parameters
    ----------
    pdb1, pdb2         : reference and test protein PDB paths
    chain1, chain2     : chain IDs
    alpha              : weight on Q vs T (default 1.0 = Q only)
    active_components  : subset of {'cov','q','t'} (default {'cov','q'})
    sasa_weighted      : if True, weight residues by SASA magnitude;
                         if False (default), SASA is a binary threshold only
    """
    if active_components is None:
        active_components = {"cov", "q"}

    # ------------------------------------------------------------------
    # 1. Load residues
    # ------------------------------------------------------------------
    residues_ref  = read_chain(pdb1, chain1, include_hetero) if pdb1 else []
    residues_test = read_chain(pdb2, chain2, include_hetero) if pdb2 else []

    # ------------------------------------------------------------------
    # 2. Compute / load SASA
    # ------------------------------------------------------------------
    if sasa1_path:
        from surface_similarity.io.sasa_reader import read_sasa_table
        sasa_raw1 = read_sasa_table(sasa1_path)
        sasa_map1 = {(r.residue_number, r.insertion_code): sasa_raw1.get((r.residue_number, r.chain_id), 0.0)
                     for r in residues_ref}
    else:
        sasa_map1 = compute_sasa(pdb1, chain1, probe_radius, include_hetero)

    if sasa2_path:
        from surface_similarity.io.sasa_reader import read_sasa_table
        sasa_raw2 = read_sasa_table(sasa2_path)
        sasa_map2 = {(r.residue_number, r.insertion_code): sasa_raw2.get((r.residue_number, r.chain_id), 0.0)
                     for r in residues_test}
    else:
        sasa_map2 = compute_sasa(pdb2, chain2, probe_radius, include_hetero)

    # ------------------------------------------------------------------
    # 3. Align
    # ------------------------------------------------------------------
    seq_ref  = "".join(r.aa_one for r in residues_ref)
    seq_test = "".join(r.aa_one for r in residues_test)
    aln = align(seq_ref, seq_test, alignment_method, pdb1, pdb2, chain1, chain2)

    # ------------------------------------------------------------------
    # 4. Build per-alignment-column SASA arrays
    # ------------------------------------------------------------------
    sasa_ref_aln:  list[float] = []
    sasa_test_aln: list[float] = []

    for ir, iv in zip(aln.idx_ref, aln.idx_var):
        sr = sasa_map1.get((residues_ref[ir].residue_number,  residues_ref[ir].insertion_code),  np.nan) if ir is not None else np.nan
        sv = sasa_map2.get((residues_test[iv].residue_number, residues_test[iv].insertion_code), np.nan) if iv is not None else np.nan
        sasa_ref_aln.append(sr)
        sasa_test_aln.append(sv)

    aa_ref_aln  = aln.aa_ref
    aa_test_aln = aln.aa_var

    # ------------------------------------------------------------------
    # 5. Classify regimes (SASA used as threshold only)
    # ------------------------------------------------------------------
    regimes, partial_weights = classify_regimes(
        sasa_ref=sasa_ref_aln,
        aa_ref=aa_ref_aln,
        sasa_var=sasa_test_aln,
        aa_var=aa_test_aln,
        threshold=threshold,
        threshold_type=threshold_type,
        partial_zone=partial_zone,
    )

    # ------------------------------------------------------------------
    # 6. Positional weights  (uniform by default; SASA-proportional if requested)
    # ------------------------------------------------------------------
    sasa_max: float = 1.0
    if sasa_weighted:
        surface_vals = []
        for i, r in enumerate(regimes):
            if r in ("A", "B") and not np.isnan(sasa_ref_aln[i]):
                surface_vals.append(sasa_ref_aln[i])
            if r in ("A", "C") and not np.isnan(sasa_test_aln[i]):
                surface_vals.append(sasa_test_aln[i])
        sasa_max = max(surface_vals) if surface_vals else 1.0

    weights = positional_weights(
        regimes=regimes,
        sasa_weighted=sasa_weighted,
        sasa_ref=sasa_ref_aln,
        sasa_test=sasa_test_aln,
        sasa_max=sasa_max,
        partial_zone_weights=partial_weights if partial_zone else None,
    )

    # ------------------------------------------------------------------
    # 7. Score
    # ------------------------------------------------------------------
    s_i    = per_residue_scores(aa_ref_aln, aa_test_aln, regimes, matrix)
    cov    = cov_score(regimes, mode)
    q_norm = q_score(s_i, weights, regimes)
    t_norm = t_score(s_i, weights, regimes, mode)

    s_global = final_score(cov, q_norm, t_norm, alpha, active_components)
    run_sanity_checks(s_i, s_global, t_norm, regimes, weights)

    # ------------------------------------------------------------------
    # 8. Epitope-restricted score
    # ------------------------------------------------------------------
    s_epitope: Optional[float] = None
    epitope_positions: set[int] = set()
    if epitope_path:
        epitope_positions = _load_epitope(epitope_path, residues_ref, aln)
        s_epitope = _epitope_score(
            epitope_positions, regimes, s_i, weights,
            sasa_ref_aln, sasa_test_aln, sasa_max,
            matrix, aa_ref_aln, aa_test_aln,
            alpha, active_components, mode, sasa_weighted,
        )

    # ------------------------------------------------------------------
    # 9. Surface counts
    # ------------------------------------------------------------------
    n_A = sum(1 for r in regimes if r == "A")
    n_B = sum(1 for r in regimes if r == "B")
    n_C = sum(1 for r in regimes if r == "C")
    surface_counts = {
        "R_ref":      n_A + n_B,
        "R_test":     n_A + n_C,
        "A_shared":   n_A,
        "B_ref_only": n_B,
        "C_test_only": n_C,
    }

    # ------------------------------------------------------------------
    # 10. Glycosylation
    # ------------------------------------------------------------------
    surf_idx_ref = {i for i, r in enumerate(regimes) if r in ("A", "B")}
    gly_risk = detect_sequons(residues_ref, surf_idx_ref) if residues_ref else set()

    # ------------------------------------------------------------------
    # 11. Build DataFrames
    # ------------------------------------------------------------------
    per_residue_df = _build_per_residue_df(
        aln, regimes, weights, s_i, sasa_ref_aln, sasa_test_aln,
        residues_ref, residues_test, epitope_positions, gly_risk,
    )
    charge_map_df, charge_summary = _build_charge_data(per_residue_df)
    top_divergent = _top_divergent(per_residue_df, top_n)

    return PairResult(
        s_global=s_global,
        s_epitope=s_epitope,
        cov=cov,
        q_norm=q_norm,
        t_norm=t_norm,
        active_components=sorted(active_components),
        surface_counts=surface_counts,
        per_residue_df=per_residue_df,
        charge_map_df=charge_map_df,
        charge_summary=charge_summary,
        top_divergent=top_divergent,
        alignment=aln,
        residues_ref=residues_ref,
        residues_test=residues_test,
        alpha=alpha,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_epitope(
    epitope_path: str,
    residues_ref: list[ResidueRecord],
    aln: AlignmentResult,
) -> set[int]:
    df = pd.read_csv(epitope_path, sep="\t")
    epitope_res = set(zip(df["residue_number"].astype(int), df["chain_id"].astype(str)))

    ref_resnum_to_aln_idx: dict[int, int] = {}
    for aln_idx, orig_idx in enumerate(aln.idx_ref):
        if orig_idx is not None and orig_idx < len(residues_ref):
            r = residues_ref[orig_idx]
            ref_resnum_to_aln_idx[r.residue_number] = aln_idx

    result: set[int] = set()
    for resnum, chain in epitope_res:
        if resnum in ref_resnum_to_aln_idx:
            result.add(ref_resnum_to_aln_idx[resnum])
    return result


def _epitope_score(
    epitope_cols: set[int],
    regimes: list[str],
    s_i: np.ndarray,
    weights: np.ndarray,
    sasa_ref: list[float],
    sasa_test: list[float],
    sasa_max: float,
    matrix: SurfaceMatrix,
    aa_ref: list[str],
    aa_test: list[str],
    alpha: float,
    active_components: set[str],
    mode: str,
    sasa_weighted: bool,
) -> Optional[float]:
    if not epitope_cols:
        log.warning("Epitope file provided but no positions matched; S_epitope = null.")
        return None

    ep_regimes = [regimes[i] if i in epitope_cols else "buried" for i in range(len(regimes))]
    ep_surface = [r for i, r in enumerate(ep_regimes) if i in epitope_cols and r in ("A", "B")]
    if not ep_surface:
        log.warning("All epitope residues are buried in the reference; S_epitope = null.")
        return None

    ep_weights = positional_weights(
        ep_regimes, sasa_weighted=sasa_weighted,
        sasa_ref=sasa_ref, sasa_test=sasa_test, sasa_max=sasa_max,
    )
    ep_cov = cov_score(ep_regimes, mode)
    ep_q   = q_score(s_i, ep_weights, ep_regimes)
    ep_t   = t_score(s_i, ep_weights, ep_regimes, mode)
    return final_score(ep_cov, ep_q, ep_t, alpha, active_components)


def _build_per_residue_df(
    aln: AlignmentResult,
    regimes: list[str],
    weights: np.ndarray,
    s_i: np.ndarray,
    sasa_ref: list[float],
    sasa_test: list[float],
    residues_ref: list[ResidueRecord],
    residues_test: list[ResidueRecord],
    epitope_positions: set[int],
    gly_risk: set[int],
) -> pd.DataFrame:
    rows = []
    for col in range(aln.length):
        ir = aln.idx_ref[col]
        iv = aln.idx_var[col]
        aa_r = aln.aa_ref[col]
        aa_t = aln.aa_var[col]
        regime = regimes[col]
        wi = float(weights[col])
        si = float(s_i[col]) if not np.isnan(s_i[col]) else float("nan")
        wc = wi * si if not np.isnan(si) else float("nan")

        rr = residues_ref[ir]  if ir is not None and ir < len(residues_ref)  else None
        rt = residues_test[iv] if iv is not None and iv < len(residues_test) else None

        resnum_r = rr.residue_number if rr else None
        resnum_t = rt.residue_number if rt else None

        charge_r = FORMAL_CHARGE.get(aa_r, 0.0) if aa_r != "-" else 0.0
        charge_t = FORMAL_CHARGE.get(aa_t, 0.0) if aa_t != "-" else 0.0

        rsasa_r = compute_rsasa(sasa_ref[col],  aa_r) if aa_r != "-" else float("nan")
        rsasa_t = compute_rsasa(sasa_test[col], aa_t) if aa_t != "-" else float("nan")

        rows.append({
            "position":            col,
            "residue_number_ref":  resnum_r,
            "residue_number_test": resnum_t,
            "aa_ref":              aa_r,
            "aa_test":             aa_t,
            "sasa_ref":            sasa_ref[col]  if not np.isnan(sasa_ref[col])  else None,
            "sasa_test":           sasa_test[col] if not np.isnan(sasa_test[col]) else None,
            "rsasa_ref":           rsasa_r,
            "rsasa_test":          rsasa_t,
            "regime":              regime,
            "weight":              wi,
            "s_i":                 si,
            "weighted_contribution": wc,
            "charge_ref":          charge_r,
            "charge_test":         charge_t,
            "charge_change":       charge_t - charge_r,
            "glycosylation_risk":  (ir in gly_risk) if ir is not None else False,
            "in_epitope":          col in epitope_positions,
        })
    return pd.DataFrame(rows)


def _build_charge_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    surface_df = df[df["regime"].isin(["A", "B", "C"])].copy()
    charge_map_df = surface_df[[
        "position", "residue_number_ref", "aa_ref", "aa_test",
        "charge_ref", "charge_test", "charge_change", "sasa_ref", "regime",
    ]].copy()

    ref_charge = float(surface_df["charge_ref"].sum())
    test_charge = float(surface_df["charge_test"].sum())

    reversals = []
    for _, row in surface_df.iterrows():
        cr = row["charge_ref"]
        ct = row["charge_test"]
        if cr != 0 and ct != 0 and (cr > 0) != (ct > 0):
            reversals.append({
                "position":    int(row["position"]),
                "ref_charge":  float(cr),
                "test_charge": float(ct),
            })

    summary = {
        "ref_net_surface_charge":  round(ref_charge, 2),
        "test_net_surface_charge": round(test_charge, 2),
        "charge_difference":       round(test_charge - ref_charge, 2),
        "charge_reversals":        reversals,
    }
    return charge_map_df, summary


def _top_divergent(df: pd.DataFrame, top_n: int) -> list[dict]:
    surface = (df[df["regime"].isin(["A", "B", "C"])]
               .dropna(subset=["weighted_contribution"])
               .sort_values("weighted_contribution")
               .head(top_n))
    results = []
    for _, row in surface.iterrows():
        aa_t = row["aa_test"] if row["aa_test"] != "-" else "b"
        results.append({
            "position":             int(row["position"]),
            "residue_number_ref":   row["residue_number_ref"],
            "aa_ref":               row["aa_ref"],
            "aa_test":              aa_t,
            "regime":               row["regime"],
            "s_i":                  round(float(row["s_i"]), 4) if not pd.isna(row["s_i"]) else None,
            "weighted_contribution": round(float(row["weighted_contribution"]), 4),
        })
    return results
