"""Tests for batch mode."""
import os
import tempfile
import pytest
import pandas as pd


FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def test_load_variants_from_manifest(fixtures_dir):
    from surface_similarity.batch import load_variants
    manifest = os.path.join(fixtures_dir, "batch_manifest.tsv")
    specs = load_variants(manifest, default_chain="A", fixtures_dir=fixtures_dir)
    assert len(specs) == 3
    assert specs[0].name == "variant_A"
    assert specs[1].name == "variant_B"


def test_load_variants_from_directory(fixtures_dir):
    from surface_similarity.batch import load_variants
    subdir = os.path.join(fixtures_dir, "identical_pair")
    specs = load_variants(subdir)
    assert len(specs) >= 1
    assert all(s.pdb.endswith(".pdb") for s in specs)


def test_batch_run_three_variants(matrix_path, fixtures_dir):
    """3-variant manifest → batch_summary.csv with 3 rows and correct ranks."""
    from surface_similarity.core.matrix import load_matrix
    from surface_similarity.batch import load_variants, run_batch

    matrix = load_matrix(matrix_path)
    manifest = os.path.join(fixtures_dir, "batch_manifest.tsv")
    specs = load_variants(manifest, default_chain="A", fixtures_dir=fixtures_dir)
    ref_pdb = os.path.join(fixtures_dir, "charge_reversal", "ref.pdb")

    with tempfile.TemporaryDirectory() as tmp:
        summary = run_batch(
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
            epitope_path=None,
            top_n=10,
            no_plots=True,
        )

        assert len(summary) == 3
        csv_path = os.path.join(tmp, "batch", "batch_summary.csv")
        assert os.path.exists(csv_path)
        df = pd.read_csv(csv_path)
        assert len(df) == 3
        assert "rank" in df.columns
        assert "S_global" in df.columns
        assert set(df["rank"].values) == {1, 2, 3}


def test_batch_per_variant_failure_is_non_fatal(matrix_path, fixtures_dir):
    """If one test PDB is missing, the rest should still process."""
    from surface_similarity.core.matrix import load_matrix
    from surface_similarity.batch import VariantSpec, run_batch

    matrix = load_matrix(matrix_path)
    ref_pdb = os.path.join(fixtures_dir, "charge_reversal", "ref.pdb")
    good_pdb = os.path.join(fixtures_dir, "identical_pair", "variant.pdb")

    specs = [
        VariantSpec(name="good", pdb=good_pdb, chain="A"),
        VariantSpec(name="bad",  pdb="/nonexistent/path.pdb", chain="A"),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        summary = run_batch(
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
            epitope_path=None,
            top_n=10,
            no_plots=True,
        )

        assert len(summary) == 2
        good_row = summary[summary["name"] == "good"]
        bad_row  = summary[summary["name"] == "bad"]
        assert pd.notna(good_row["S_global"].iloc[0])
        assert pd.isna(bad_row["S_global"].iloc[0])
