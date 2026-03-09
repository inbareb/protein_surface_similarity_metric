"""Tests for visualization — all expected PNG files exist and are non-empty."""
import os
import tempfile
import pytest


PAIR_PLOTS = [
    "per_residue_track.png",
    "top_divergent.png",
    "score_decomposition.png",
    "sasa_scatter.png",
    "charge_map.png",
]


def _run_pair(matrix, ref_pdb, test_pdb):
    from surface_similarity.pipeline import run_pair
    return run_pair(
        pdb1=ref_pdb,
        pdb2=test_pdb,
        chain1="A",
        chain2="A",
        matrix=matrix,
        mode="baseline",
        threshold=30.0,
        threshold_type="absolute",
        alpha=1.0,
        active_components={"cov", "q"},
        sasa_weighted=False,
        partial_zone=False,
        alignment_method="sequence",
        probe_radius=1.4,
        include_hetero=False,
        top_n=10,
    )


def test_pair_plots_exist_and_nonempty(matrix, cr_ref_pdb, cr_var_pdb):
    from surface_similarity.viz.pair_plots import generate_pair_plots
    with tempfile.TemporaryDirectory() as tmp:
        result = _run_pair(matrix, cr_ref_pdb, cr_var_pdb)
        generate_pair_plots(result, tmp, top_n=10)
        plots_dir = os.path.join(tmp, "plots")
        for fname in PAIR_PLOTS:
            fpath = os.path.join(plots_dir, fname)
            assert os.path.exists(fpath), f"Missing: {fname}"
            assert os.path.getsize(fpath) > 0, f"Empty: {fname}"


def test_identical_pair_plots_exist(matrix, identical_ref_pdb, identical_var_pdb):
    from surface_similarity.viz.pair_plots import generate_pair_plots
    with tempfile.TemporaryDirectory() as tmp:
        result = _run_pair(matrix, identical_ref_pdb, identical_var_pdb)
        generate_pair_plots(result, tmp, top_n=10)
        plots_dir = os.path.join(tmp, "plots")
        for fname in ["score_decomposition.png"]:
            fpath = os.path.join(plots_dir, fname)
            assert os.path.exists(fpath)
            assert os.path.getsize(fpath) > 0


def test_batch_plots_exist(matrix, fixtures_dir):
    from surface_similarity.batch import load_variants, run_batch
    manifest = os.path.join(fixtures_dir, "batch_manifest.tsv")
    specs = load_variants(manifest, default_chain="A", fixtures_dir=fixtures_dir)
    ref_pdb = os.path.join(fixtures_dir, "charge_reversal", "ref.pdb")

    with tempfile.TemporaryDirectory() as tmp:
        run_batch(
            ref_pdb=ref_pdb,
            ref_chain="A",
            variants=specs,
            matrix=matrix,
            output_dir=tmp,
            mode="baseline",
            threshold=30.0,
            threshold_type="absolute",
            alpha=1.0,
            active_components={"cov", "q"},
            sasa_weighted=False,
            partial_zone=False,
            alignment_method="sequence",
            probe_radius=1.4,
            include_hetero=False,
            top_n=10,
            no_plots=False,
        )

        batch_plots_dir = os.path.join(tmp, "batch", "plots")
        expected = [
            "batch_ranking.png",
            "batch_component_heatmap.png",
            "batch_per_residue_heatmap.png",
            "batch_top_divergent.png",
            "batch_charge_map.png",
        ]
        for fname in expected:
            fpath = os.path.join(batch_plots_dir, fname)
            assert os.path.exists(fpath), f"Missing batch plot: {fname}"
            assert os.path.getsize(fpath) > 0, f"Empty batch plot: {fname}"
