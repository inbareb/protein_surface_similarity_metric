"""Tests for sequence alignment."""
import pytest
from surface_similarity.io.alignment import align, AlignmentResult


def test_identical_sequences():
    result = align("KAE", "KAE")
    assert result.identity_pct == pytest.approx(100.0)
    assert result.n_gaps == 0
    assert result.length == 3
    assert result.method_used == "sequence"


def test_gap_in_variant():
    # ref longer → gap in variant
    result = align("KAEG", "KAE")
    assert result.n_gaps > 0
    assert "-" in result.aa_var or "-" in result.aa_ref


def test_alignment_result_fields():
    result = align("KAE", "EAK")
    assert len(result.aa_ref) == result.length
    assert len(result.aa_var) == result.length
    assert len(result.idx_ref) == result.length
    assert len(result.idx_var) == result.length


def test_gap_positions_have_none_index():
    result = align("KAEG", "KAE")
    none_count_ref = sum(1 for x in result.idx_ref if x is None)
    none_count_var = sum(1 for x in result.idx_var if x is None)
    assert none_count_ref + none_count_var > 0


def test_structure_method_without_tmalign():
    import shutil
    if shutil.which("TMalign"):
        pytest.skip("TMalign is installed; cannot test absence.")
    with pytest.raises(ValueError, match="TMalign"):
        align("KAE", "KAE", method="structure")


def test_auto_falls_back_to_sequence():
    # No PDB provided → must use sequence
    result = align("KAE", "EAK", method="auto")
    assert result.method_used == "sequence"


def test_single_aa():
    result = align("K", "E")
    assert result.length == 1
    assert result.aa_ref[0] == "K"
    assert result.aa_var[0] == "E"
