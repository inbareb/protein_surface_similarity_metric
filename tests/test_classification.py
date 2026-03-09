"""Tests for regime classification."""
import math
import pytest
from surface_similarity.core.classification import classify_regimes, compute_rsasa


def test_rsasa_basic():
    # K max = 211
    rsasa = compute_rsasa(211.0, "K")
    assert rsasa == pytest.approx(1.0)


def test_rsasa_partial():
    rsasa = compute_rsasa(105.5, "K")
    assert rsasa == pytest.approx(0.5)


def test_rsasa_unknown_aa():
    rsasa = compute_rsasa(50.0, "X")
    assert rsasa == 0.0


def test_regime_A_both_exposed():
    regimes, _ = classify_regimes(
        sasa_ref=[50.0], aa_ref=["K"],
        sasa_var=[50.0], aa_var=["E"],
        threshold=30.0, threshold_type="absolute",
    )
    assert regimes[0] == "A"


def test_regime_B_ref_only():
    regimes, _ = classify_regimes(
        sasa_ref=[50.0], aa_ref=["K"],
        sasa_var=[5.0], aa_var=["E"],
        threshold=30.0, threshold_type="absolute",
    )
    assert regimes[0] == "B"


def test_regime_C_var_only():
    regimes, _ = classify_regimes(
        sasa_ref=[5.0], aa_ref=["K"],
        sasa_var=[50.0], aa_var=["E"],
        threshold=30.0, threshold_type="absolute",
    )
    assert regimes[0] == "C"


def test_regime_buried_both():
    regimes, _ = classify_regimes(
        sasa_ref=[5.0], aa_ref=["K"],
        sasa_var=[5.0], aa_var=["E"],
        threshold=30.0, threshold_type="absolute",
    )
    assert regimes[0] == "buried"


def test_gap_treated_as_buried():
    regimes, _ = classify_regimes(
        sasa_ref=[float("nan")], aa_ref=["-"],
        sasa_var=[50.0], aa_var=["E"],
        threshold=30.0, threshold_type="absolute",
    )
    assert regimes[0] == "C"


def test_relative_threshold():
    # K: max SASA = 211; rSASA = 0.25 >= 0.20 → exposed
    regimes, _ = classify_regimes(
        sasa_ref=[52.75], aa_ref=["K"],  # 52.75/211 = 0.25
        sasa_var=[52.75], aa_var=["K"],
        threshold=0.20, threshold_type="relative",
    )
    assert regimes[0] == "A"


def test_partial_zone_weight():
    # rSASA in [0.10, 0.20) → partial weight 0.5
    # K: max=211; 0.15*211 = 31.65 → rSASA=0.15
    regimes, weights = classify_regimes(
        sasa_ref=[31.65], aa_ref=["K"],
        sasa_var=[31.65], aa_var=["K"],
        threshold=0.20, threshold_type="relative",
        partial_zone=True,
    )
    assert regimes[0] == "A"
    assert weights[0] == pytest.approx(0.5)


def test_multiple_positions():
    regimes, _ = classify_regimes(
        sasa_ref=[50.0, 5.0, 50.0, 5.0],
        aa_ref=["K", "K", "K", "K"],
        sasa_var=[50.0, 50.0, 5.0, 5.0],
        aa_var=["E", "E", "E", "E"],
        threshold=30.0, threshold_type="absolute",
    )
    assert regimes == ["A", "C", "B", "buried"]
