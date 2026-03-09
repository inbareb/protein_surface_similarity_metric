"""Click CLI — orchestration only, no science or direct I/O logic."""

from __future__ import annotations

import logging
import os
import sys
import time
from typing import Optional

import click

from surface_similarity.core.matrix import load_matrix

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared options decorator
# ---------------------------------------------------------------------------

def _shared_options(f):
    decorators = [
        click.option("--mode", type=click.Choice(["baseline", "symmetric"]), default="baseline", show_default=True,
                     help="Surface coverage mode. 'baseline' (recommended for cross-reactivity): COV = shared/reference surface. "
                          "'symmetric': COV = shared/(reference+test) surface."),
        click.option("--threshold", type=float, default=30.0, show_default=True,
                     help="SASA threshold for classifying a residue as surface-exposed (Å² for absolute, fraction for relative)."),
        click.option("--threshold-type", type=click.Choice(["absolute", "relative"]), default="absolute", show_default=True,
                     help="Interpret --threshold as absolute SASA (Å²) or relative (fraction of max SASA for that amino acid type)."),
        click.option("--matrix", "matrix_path", default=None,
                     help="Path to surface_matrix.csv. Defaults to the bundled matrix."),
        click.option("--alpha", type=float, default=1.0, show_default=True,
                     help="Weight on Q_norm vs T_norm: S = COV*(alpha*Q + (1-alpha)*T). "
                          "Default 1.0 = use Q only. Lower to include topology penalty T."),
        click.option("--components", default="cov,q", show_default=True,
                     help="Active scoring components. Valid values: cov, q, t. "
                          "Default 'cov,q' is recommended for cross-reactivity prediction."),
        click.option("--sasa-weighted", is_flag=True, default=False,
                     help="Weight residues by SASA magnitude (higher SASA = more weight). "
                          "OFF by default: SASA is used only as a binary threshold."),
        click.option("--partial-zone", is_flag=True, default=False,
                     help="Assign half-weight (0.5) to residues in the partial exposure zone (rSASA 10-20%%)."),
        click.option("--alignment-method", type=click.Choice(["sequence", "structure", "auto"]), default="auto", show_default=True,
                     help="Alignment method. 'auto' uses TM-align if available, otherwise falls back to sequence alignment."),
        click.option("--probe-radius", type=float, default=1.4, show_default=True,
                     help="Solvent probe radius in Å for SASA computation (default 1.4 = water)."),
        click.option("--include-hetero", is_flag=True, default=False,
                     help="Include HETATM records (ligands, modified residues) in SASA computation."),
        click.option("--top-n", type=int, default=10, show_default=True,
                     help="Number of most-divergent positions to report in the summary and plots."),
        click.option("--no-plots", is_flag=True, default=False,
                     help="Skip plot generation (faster for large batches)."),
        click.option("--output-dir", default="./results", show_default=True,
                     help="Directory to write all output files."),
    ]
    for d in reversed(decorators):
        f = d(f)
    return f


# ---------------------------------------------------------------------------
# Main group
# ---------------------------------------------------------------------------

@click.group()
@click.version_option(version="2.0.0", prog_name="pss")
def main():
    """Protein Surface Similarity — cross-reactivity prediction pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s — %(message)s",
        stream=sys.stderr,
    )


# ---------------------------------------------------------------------------
# pair command
# ---------------------------------------------------------------------------

@main.command("pair")
@click.option("--ref", "pdb1", type=click.Path(exists=True), default=None,
              help="Reference protein PDB file.")
@click.option("--test", "pdb2", type=click.Path(exists=True), default=None,
              help="Test protein PDB file.")
@click.option("--ref-chain", "chain1", default="A", show_default=True,
              help="Chain ID to use from the reference PDB.")
@click.option("--test-chain", "chain2", default="A", show_default=True,
              help="Chain ID to use from the test PDB.")
@click.option("--sasa-ref", "sasa1_path", type=click.Path(exists=True), default=None,
              help="Pre-computed SASA table for the reference (TSV/CSV). Skips SASA computation.")
@click.option("--sasa-test", "sasa2_path", type=click.Path(exists=True), default=None,
              help="Pre-computed SASA table for the test protein.")
@click.option("--epitope", "epitope_path", type=click.Path(exists=True), default=None,
              help="TSV file defining the epitope region on the reference protein. "
                   "When provided, also computes S_epitope restricted to these positions.")
@_shared_options
def pair_cmd(
    pdb1, pdb2, chain1, chain2, sasa1_path, sasa2_path, epitope_path,
    mode, threshold, threshold_type, matrix_path, alpha,
    components, sasa_weighted, partial_zone, alignment_method,
    probe_radius, include_hetero, top_n, no_plots, output_dir,
):
    """Compare a reference protein against a single test protein."""
    t0 = time.time()

    if not pdb1 and not sasa1_path:
        raise click.UsageError("Provide --ref or --sasa-ref for the reference protein.")
    if not pdb2 and not sasa2_path:
        raise click.UsageError("Provide --test or --sasa-test for the test protein.")

    matrix_path = _resolve_matrix(matrix_path)
    matrix = load_matrix(matrix_path)
    active_components = _parse_components(components)

    from surface_similarity.io.writers import setup_run_log
    os.makedirs(output_dir, exist_ok=True)
    handler = setup_run_log(output_dir)
    logging.getLogger().addHandler(handler)

    try:
        from surface_similarity.pipeline import run_pair
        result = run_pair(
            pdb1=pdb1,
            pdb2=pdb2,
            sasa1_path=sasa1_path,
            sasa2_path=sasa2_path,
            chain1=chain1,
            chain2=chain2,
            matrix=matrix,
            mode=mode,
            threshold=threshold,
            threshold_type=threshold_type,
            partial_zone=partial_zone,
            alpha=alpha,
            active_components=active_components,
            sasa_weighted=sasa_weighted,
            alignment_method=alignment_method,
            probe_radius=probe_radius,
            include_hetero=include_hetero,
            epitope_path=epitope_path,
            top_n=top_n,
        )

        _write_pair_outputs(
            result=result,
            output_dir=output_dir,
            reference=pdb1 or sasa1_path,
            test=pdb2 or sasa2_path,
            mode=mode,
            alpha=alpha,
            threshold=threshold,
            threshold_type=threshold_type,
            sasa_weighted=sasa_weighted,
            no_plots=no_plots,
            top_n=top_n,
        )

        elapsed = time.time() - t0
        log.info("Pair run complete in %.2f s. S_global = %.4f", elapsed, result.s_global)
        click.echo(f"S_global = {result.s_global:.4f}")
        if result.s_epitope is not None:
            click.echo(f"S_epitope = {result.s_epitope:.4f}")
        click.echo(f"Results written to: {output_dir}")

    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


# ---------------------------------------------------------------------------
# batch command
# ---------------------------------------------------------------------------

@main.command("batch")
@click.option("--ref", "ref_pdb", type=click.Path(exists=True), required=True,
              help="Reference protein PDB file.")
@click.option("--tests", "tests_path", required=True,
              help="Directory of test PDB files, or a TSV manifest with columns: name, pdb[, chain, group].")
@click.option("--ref-chain", "batch_chain", default="A", show_default=True,
              help="Chain ID for the reference protein.")
@click.option("--epitope", "epitope_path", type=click.Path(exists=True), default=None,
              help="TSV epitope file applied to every test protein in the batch.")
@_shared_options
def batch_cmd(
    ref_pdb, tests_path, batch_chain, epitope_path,
    mode, threshold, threshold_type, matrix_path, alpha,
    components, sasa_weighted, partial_zone, alignment_method,
    probe_radius, include_hetero, top_n, no_plots, output_dir,
):
    """Compare a reference protein against N test proteins."""
    t0 = time.time()

    matrix_path = _resolve_matrix(matrix_path)
    matrix = load_matrix(matrix_path)
    active_components = _parse_components(components)

    batch_dir = os.path.join(output_dir, "batch")
    os.makedirs(batch_dir, exist_ok=True)

    from surface_similarity.io.writers import setup_run_log
    handler = setup_run_log(output_dir)
    logging.getLogger().addHandler(handler)

    try:
        from surface_similarity.batch import load_variants, run_batch
        test_specs = load_variants(tests_path, default_chain=batch_chain)
        log.info("Loaded %d test protein(s) from %s", len(test_specs), tests_path)

        summary_df = run_batch(
            ref_pdb=ref_pdb,
            ref_chain=batch_chain,
            variants=test_specs,
            matrix=matrix,
            output_dir=output_dir,
            mode=mode,
            threshold=threshold,
            threshold_type=threshold_type,
            partial_zone=partial_zone,
            alpha=alpha,
            active_components=active_components,
            sasa_weighted=sasa_weighted,
            alignment_method=alignment_method,
            probe_radius=probe_radius,
            include_hetero=include_hetero,
            epitope_path=epitope_path,
            top_n=top_n,
            no_plots=no_plots,
        )

        elapsed = time.time() - t0
        log.info("Batch complete in %.2f s. %d test proteins processed.", elapsed, len(summary_df))
        click.echo(f"Batch complete — {len(summary_df)} test proteins. Results in: {output_dir}")

    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


# ---------------------------------------------------------------------------
# matrix-info command
# ---------------------------------------------------------------------------

@main.command("matrix-info")
@click.option("--matrix", "matrix_path", default=None, help="Path to surface_matrix.csv")
def matrix_info_cmd(matrix_path):
    """Print matrix statistics and validate invariants."""
    matrix_path = _resolve_matrix(matrix_path)
    click.echo(f"Loading matrix from: {matrix_path}")

    import numpy as np
    matrix = load_matrix(matrix_path)
    df = matrix.dataframe
    arr = df.values.astype(float)
    labels = matrix.labels
    aas = [l for l in labels if l != "b"]

    click.echo(f"\nMatrix size: {arr.shape}")
    off_diag = arr.copy()
    np.fill_diagonal(off_diag, np.nan)
    click.echo(f"Off-diagonal — min={np.nanmin(off_diag):.4f}  max={np.nanmax(off_diag):.4f}  mean={np.nanmean(off_diag):.4f}")
    click.echo(f"Symmetric: {np.allclose(arr, arr.T, atol=1e-6)}")
    click.echo(f"All M(a,a)==1.0: {all(abs(df.iloc[i,i] - 1.0) < 1e-6 for i in range(len(labels)))}")
    click.echo(f"All M(a,b)<=0:   {all(df.loc[aa, 'b'] <= 0 for aa in aas)}")

    click.echo("\nCharge-reversal pairs (M < -0.5):")
    for a in ["D", "E", "K", "R", "H"]:
        for b in ["D", "E", "K", "R", "H"]:
            if a != b and a in labels and b in labels and df.loc[a, b] < -0.5:
                click.echo(f"  M({a},{b}) = {df.loc[a, b]:.4f}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_matrix(matrix_path: Optional[str]) -> str:
    if matrix_path:
        return matrix_path
    pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidate = os.path.join(pkg_dir, "surface_matrix.csv")
    if os.path.exists(candidate):
        return candidate
    raise click.UsageError("surface_matrix.csv not found. Specify --matrix <path>.")


def _parse_components(components: str) -> set[str]:
    valid = {"cov", "q", "t"}
    parts = {c.strip().lower() for c in components.split(",")}
    unknown = parts - valid
    if unknown:
        raise click.BadParameter(f"Unknown components: {unknown}. Valid: {valid}")
    return parts


def _write_pair_outputs(
    result,
    output_dir: str,
    reference: str,
    test: str,
    mode: str,
    alpha: float,
    threshold: float,
    threshold_type: str,
    sasa_weighted: bool,
    no_plots: bool,
    top_n: int,
) -> None:
    from surface_similarity.io.writers import (
        write_summary_json,
        write_per_residue_csv,
        write_charge_map_csv,
    )
    from surface_similarity.viz.pair_plots import generate_pair_plots

    write_per_residue_csv(output_dir, result.per_residue_df)
    write_charge_map_csv(output_dir, result.charge_map_df)
    write_summary_json(
        output_dir,
        version="2.0",
        mode=mode,
        reference=os.path.basename(reference),
        test=os.path.basename(test),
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
            "alpha":          alpha,
            "threshold":      threshold,
            "threshold_type": threshold_type,
            "sasa_weighted":  sasa_weighted,
        },
    )
    if not no_plots:
        generate_pair_plots(result, output_dir, top_n)
