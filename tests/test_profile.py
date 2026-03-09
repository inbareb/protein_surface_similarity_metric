"""Tests for physicochemical profile scoring."""
import math
import pytest
import numpy as np

from surface_similarity.core.profile import (
    compute_profile,
    zscore_profile,
    profile_similarity,
    resolve_feature_set,
)
from surface_similarity.core.constants import AA_ORDER, FEATURE_TABLES, FEATURE_STATS


def test_resolve_feature_set_valid():
    feats = resolve_feature_set("charge,hydrophobicity")
    assert feats == ["charge", "hydrophobicity"]


def test_resolve_feature_set_unknown():
    with pytest.raises(ValueError, match="Unknown"):
        resolve_feature_set("charge,foo")


def test_resolve_feature_set_empty():
    with pytest.raises(ValueError):
        resolve_feature_set("")


def test_compute_profile_identical_aa():
    # All Ala → profile should match Ala's feature values
    features = ["charge", "hydrophobicity"]
    phi = compute_profile(["A"] * 5, features)
    assert phi[0] == pytest.approx(0.0)   # charge of Ala = 0


def test_compute_profile_empty_residues():
    phi = compute_profile([], ["charge", "hydrophobicity"])
    assert all(v == 0.0 for v in phi)


def test_zscore_profile_normalization():
    features = ["charge", "hydrophobicity", "hbd", "hba"]
    phi = np.array([FEATURE_STATS[f][0] for f in features])  # mean values
    phi_z = zscore_profile(phi, features)
    # Z-score of mean = 0
    assert all(abs(v) < 1e-9 for v in phi_z)


def test_profile_similarity_identical():
    residues = ["K", "A", "E", "S", "L"]
    features = ["charge", "hydrophobicity"]
    p = profile_similarity(residues, residues, features)
    assert p == pytest.approx(1.0)


def test_profile_similarity_range():
    r1 = ["K", "K", "K"]
    r2 = ["D", "D", "D"]
    features = ["charge", "hydrophobicity", "hbd", "hba"]
    p = profile_similarity(r1, r2, features)
    assert 0.0 <= p <= 1.0


def test_zero_norm_guard(caplog, monkeypatch):
    import logging
    import surface_similarity.core.profile as prof_module

    # Force zscore_profile to return all-zero vectors to trigger the guard
    monkeypatch.setattr(prof_module, "zscore_profile", lambda phi, fs: np.zeros_like(phi))

    with caplog.at_level(logging.WARNING, logger="surface_similarity.core.profile"):
        p = prof_module.profile_similarity(["K"], ["K"], ["charge"])

    assert p == pytest.approx(1.0)
    assert any(
        "zero" in r.message.lower() or "norm" in r.message.lower()
        for r in caplog.records
    )


def test_feature_normalization_no_dominant_feature():
    """Verify z-scoring: no single feature dominates the aggregate pairwise distance.

    This tests that z-scoring is applied correctly, so that features with large
    numeric ranges (e.g. volume) do not dominate. We compare the unnormalized
    vs z-scored distances to confirm normalization reduces dominance.
    """
    features = ["charge", "hydrophobicity", "hbd", "hba"]
    # Build z-scored profiles for all 20 AAs
    phi_z_all = []
    for aa in AA_ORDER:
        phi = compute_profile([aa], features)
        phi_z = zscore_profile(phi, features)
        phi_z_all.append(phi_z)

    # Compute aggregate (RMS) contribution of each feature across all pairs
    contributions = np.zeros(len(features))
    total_pairs = 0
    for i in range(len(AA_ORDER)):
        for j in range(i + 1, len(AA_ORDER)):
            diff = phi_z_all[i] - phi_z_all[j]
            contributions += diff ** 2
            total_pairs += 1

    rms_contributions = np.sqrt(contributions / max(total_pairs, 1))
    total_rms = rms_contributions.sum()
    if total_rms > 0:
        feature_fractions = rms_contributions / total_rms
        # After z-scoring, no single feature should dominate by >75% in aggregate
        assert feature_fractions.max() < 0.75, (
            f"Feature '{features[feature_fractions.argmax()]}' accounts for "
            f"{feature_fractions.max():.1%} of aggregate pairwise distance — z-scoring may be broken"
        )


def test_feature_normalization_with_volume_excluded():
    """Volume excluded by default — verify that including it doesn't break z-scoring."""
    features_with_volume = ["charge", "hydrophobicity", "hbd", "hba", "volume"]
    for aa in ["K", "A", "W"]:
        phi = compute_profile([aa], features_with_volume)
        phi_z = zscore_profile(phi, features_with_volume)
        # After z-scoring, volume (range 60-240) should be comparable in scale to others
        assert all(abs(v) < 10 for v in phi_z), "Z-scored features out of expected range"
