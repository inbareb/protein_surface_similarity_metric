"""Batch mode orchestration.

Compares one reference protein against N test proteins.
Per-test failures are caught and logged; the batch continues.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from surface_similarity.core.matrix import SurfaceMatrix
from surface_similarity.pipeline import run_pair, PairResult

log = logging.getLogger(__name__)


@dataclass
class VariantSpec:
    """Specification for a single test protein in a batch run."""
    name: str
    pdb: str
    chain: str = "A"
    group: str = ""


def load_variants(
    variants_path: str,
    default_chain: str = "A",
    fixtures_dir: Optional[str] = None,
) -> list[VariantSpec]:
    """Load test proteins from a directory of PDBs or a TSV manifest."""
    if os.path.isdir(variants_path):
        specs = []
        for fname in sorted(os.listdir(variants_path)):
            if fname.lower().endswith(".pdb"):
                specs.append(VariantSpec(
                    name=fname[:-4],
                    pdb=os.path.join(variants_path, fname),
                    chain=default_chain,
                ))
        return specs

    df = pd.read_csv(variants_path, sep="\t")
    missing = {"name", "pdb"} - set(df.columns)
    if missing:
        raise ValueError(f"Test manifest missing columns: {missing}")

    base_dir = fixtures_dir or os.path.dirname(os.path.abspath(variants_path))
    specs = []
    for _, row in df.iterrows():
        pdb_path = row["pdb"]
        if not os.path.isabs(pdb_path):
            pdb_path = os.path.join(base_dir, pdb_path)
        specs.append(VariantSpec(
            name=str(row["name"]),
            pdb=pdb_path,
            chain=str(row.get("chain", default_chain)) if pd.notna(row.get("chain")) else default_chain,
            group=str(row.get("group", "")) if pd.notna(row.get("group")) else "",
        ))
    return specs


def run_batch(
    ref_pdb: str,
    ref_chain: str,
    variants: list[VariantSpec],
    matrix: SurfaceMatrix,
    output_dir: str,
    **pair_kwargs,
) -> pd.DataFrame:
    """Run pair-mode scoring for each test protein; collect results.

    Returns a ranked batch_summary DataFrame.
    """
    from surface_similarity.io.writers import (
        write_batch_csv,
        write_per_residue_csv,
        write_charge_map_csv,
        write_summary_json,
    )
    from surface_similarity.viz.pair_plots import generate_pair_plots

    rows = []
    per_residue_data: dict[str, pd.DataFrame] = {}

    no_plots = pair_kwargs.pop("no_plots", False)

    for spec in variants:
        log.info("Processing test protein: %s", spec.name)
        test_output = os.path.join(output_dir, spec.name)

        try:
            result: PairResult = run_pair(
                pdb1=ref_pdb,
                pdb2=spec.pdb,
                chain1=ref_chain,
                chain2=spec.chain,
                matrix=matrix,
                **pair_kwargs,
            )

            write_per_residue_csv(test_output, result.per_residue_df)
            write_charge_map_csv(test_output, result.charge_map_df)
            write_summary_json(
                test_output,
                version="2.0",
                mode=pair_kwargs.get("mode", "baseline"),
                reference=os.path.basename(ref_pdb),
                test=os.path.basename(spec.pdb),
                s_global=result.s_global,
                s_epitope=result.s_epitope,
                cov=result.cov,
                q_norm=result.q_norm,
                t_norm=result.t_norm,
                active_components=result.active_components,
                surface_counts=result.surface_counts,
                top_divergent=result.top_divergent,
                charge_summary=result.charge_summary,
                parameters={
                    "alpha":          pair_kwargs.get("alpha", 1.0),
                    "threshold":      pair_kwargs.get("threshold", 30.0),
                    "threshold_type": pair_kwargs.get("threshold_type", "absolute"),
                    "sasa_weighted":  pair_kwargs.get("sasa_weighted", False),
                },
            )

            if not no_plots:
                try:
                    generate_pair_plots(result, test_output, pair_kwargs.get("top_n", 10))
                except Exception as pe:
                    log.warning("Plot generation failed for %s: %s", spec.name, pe)

            per_residue_data[spec.name] = result.per_residue_df

            top_labels = ";".join(
                f"{td['aa_ref']}{td['residue_number_ref']}{td['aa_test']}"
                for td in result.top_divergent
            )
            n_reversals = len(result.charge_summary.get("charge_reversals", []))

            rows.append({
                "name":             spec.name,
                "S_global":         result.s_global,
                "S_epitope":        result.s_epitope,
                "COV":              result.cov,
                "Q_norm":           result.q_norm,
                "T_norm":           result.t_norm,
                "n_surface_ref":    result.surface_counts["R_ref"],
                "n_surface_test":   result.surface_counts["R_test"],
                "n_shared":         result.surface_counts["A_shared"],
                "n_charge_reversals": n_reversals,
                "net_charge_ref":   result.charge_summary["ref_net_surface_charge"],
                "net_charge_test":  result.charge_summary["test_net_surface_charge"],
                "top_divergent_positions": top_labels,
                "group":            spec.group,
                "error":            None,
            })

        except Exception as e:
            log.error("Test protein '%s' failed: %s", spec.name, e, exc_info=True)
            rows.append({
                "name": spec.name,
                "S_global": None, "S_epitope": None, "COV": None,
                "Q_norm": None, "T_norm": None,
                "n_surface_ref": None, "n_surface_test": None, "n_shared": None,
                "n_charge_reversals": None,
                "net_charge_ref": None, "net_charge_test": None,
                "top_divergent_positions": None,
                "group": spec.group, "error": str(e),
            })

    summary_df = pd.DataFrame(rows)
    summary_df = summary_df.sort_values("S_global", ascending=False, na_position="last")
    summary_df.insert(0, "rank", range(1, len(summary_df) + 1))

    batch_dir = os.path.join(output_dir, "batch")
    write_batch_csv(batch_dir, summary_df)

    if not no_plots and per_residue_data:
        try:
            from surface_similarity.viz.batch_plots import generate_batch_plots
            generate_batch_plots(summary_df, per_residue_data, batch_dir)
        except Exception as be:
            log.warning("Batch plot generation failed: %s", be)

    return summary_df
