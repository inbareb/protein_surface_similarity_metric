"""Tests for scoring functions."""
import math
import pytest
import numpy as np

from surface_similarity.core.scoring import (
    per_residue_scores,
    positional_weights,
    cov_score,
    q_score,
    t_score,
    final_score,
    run_sanity_checks,
)


# ---------------------------------------------------------------------------
# per_residue_scores
# ---------------------------------------------------------------------------

def test_per_residue_regime_A(matrix):
    s = per_residue_scores(["K"], ["E"], ["A"], matrix)
    assert s[0] == pytest.approx(-0.9, abs=1e-4)


def test_per_residue_regime_B(matrix):
    s = per_residue_scores(["K"], ["-"], ["B"], matrix)
    assert s[0] == pytest.approx(-0.9, abs=1e-4)  # M(K, b)


def test_per_residue_regime_C(matrix):
    s = per_residue_scores(["-"], ["E"], ["C"], matrix)
    assert s[0] == pytest.approx(-0.9, abs=1e-4)  # M(E, b)


def test_per_residue_buried_is_nan(matrix):
    s = per_residue_scores(["K"], ["K"], ["buried"], matrix)
    assert math.isnan(s[0])


def test_per_residue_identical(matrix):
    s = per_residue_scores(["K", "A", "E"], ["K", "A", "E"], ["A", "A", "A"], matrix)
    assert all(v == pytest.approx(1.0) for v in s)


# ---------------------------------------------------------------------------
# positional_weights — uniform (default)
# ---------------------------------------------------------------------------

def test_weights_uniform_surface():
    """Default mode: all surface positions get weight 1.0."""
    w = positional_weights(["A", "B", "C"])
    assert w[0] == pytest.approx(1.0)
    assert w[1] == pytest.approx(1.0)
    assert w[2] == pytest.approx(1.0)


def test_weights_buried_is_zero():
    w = positional_weights(["buried"])
    assert w[0] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# positional_weights — SASA-proportional (opt-in)
# ---------------------------------------------------------------------------

def test_weights_sasa_regime_A():
    w = positional_weights(["A"], sasa_weighted=True,
                           sasa_ref=[100.0], sasa_test=[80.0], sasa_max=200.0)
    assert w[0] == pytest.approx(80.0 / 200.0)  # min(100, 80) / 200


def test_weights_sasa_regime_B():
    w = positional_weights(["B"], sasa_weighted=True,
                           sasa_ref=[100.0], sasa_test=[10.0], sasa_max=200.0)
    assert w[0] == pytest.approx(100.0 / 200.0)


def test_weights_sasa_regime_C():
    w = positional_weights(["C"], sasa_weighted=True,
                           sasa_ref=[10.0], sasa_test=[80.0], sasa_max=200.0)
    assert w[0] == pytest.approx(80.0 / 200.0)


def test_weights_sasa_buried_is_zero():
    w = positional_weights(["buried"], sasa_weighted=True,
                           sasa_ref=[50.0], sasa_test=[50.0], sasa_max=200.0)
    assert w[0] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# COV
# ---------------------------------------------------------------------------

def test_cov_baseline():
    regimes = ["A", "A", "B", "C", "buried"]
    assert cov_score(regimes, "baseline") == pytest.approx(2 / 3)


def test_cov_symmetric():
    regimes = ["A", "A", "B", "C", "buried"]
    assert cov_score(regimes, "symmetric") == pytest.approx(2 / 4)


def test_cov_all_A():
    regimes = ["A", "A", "A"]
    assert cov_score(regimes, "baseline") == pytest.approx(1.0)


def test_cov_empty():
    assert cov_score([], "baseline") == 0.0


# ---------------------------------------------------------------------------
# Q and T
# ---------------------------------------------------------------------------

def test_q_identical(matrix):
    s_i = np.array([1.0, 1.0, 1.0])
    regimes = ["A", "A", "A"]
    w = np.array([1.0, 1.0, 1.0])
    assert q_score(s_i, w, regimes) == pytest.approx(1.0)


def test_q_empty_A():
    s_i = np.array([float("nan")])
    regimes = ["buried"]
    w = np.array([0.0])
    assert q_score(s_i, w, regimes) == pytest.approx(0.0)


def test_t_no_B_positions():
    s_i = np.array([1.0, 1.0])
    regimes = ["A", "A"]
    w = np.array([1.0, 1.0])
    assert t_score(s_i, w, regimes, "baseline") == pytest.approx(1.0)


def test_t_with_B_positions(matrix):
    # B position with M(K, b) = -0.9; uniform weights (1.0 each)
    s_i = np.array([-0.9, 1.0])
    regimes = ["B", "A"]
    w = np.array([1.0, 1.0])
    # baseline: T_raw = (1 / |R_ref|=2) * (1.0 * -0.9) = -0.45
    # T_norm = 1 + (-0.45) = 0.55
    t = t_score(s_i, w, regimes, "baseline")
    assert t == pytest.approx(0.55, abs=1e-4)


# ---------------------------------------------------------------------------
# final_score — new formula: S = COV_eff * (alpha*Q + (1-alpha)*T)
# ---------------------------------------------------------------------------

def test_identical_pair_score_one():
    """Perfect COV, Q, T → S = 1.0."""
    s = final_score(1.0, 1.0, 1.0)
    assert s == pytest.approx(1.0)


def test_alpha_out_of_range():
    with pytest.raises(ValueError, match="α"):
        final_score(1.0, 1.0, 1.0, alpha=1.5)


def test_cov_zero_gives_zero():
    """No shared surface → S = 0 regardless of Q and T."""
    s = final_score(0.0, 1.0, 1.0)
    assert s == pytest.approx(0.0)


def test_components_q_only():
    """active_components={'q'}: S = Q_norm (no COV penalty)."""
    s = final_score(0.5, 0.8, 1.0, active_components={"q"})
    assert s == pytest.approx(0.8)


def test_components_cov_q():
    """Default: S = COV * Q."""
    s = final_score(0.8, 0.6, 1.0, active_components={"cov", "q"})
    assert s == pytest.approx(0.8 * 0.6)


def test_components_cov_q_t():
    """S = COV * (alpha*Q + (1-alpha)*T)."""
    s = final_score(1.0, 0.6, 0.8, alpha=0.5, active_components={"cov", "q", "t"})
    expected = 1.0 * (0.5 * 0.6 + 0.5 * 0.8)
    assert s == pytest.approx(expected)


def test_score_clipped_to_zero_one():
    s = final_score(0.0, 0.0, 0.0)
    assert 0.0 <= s <= 1.0


# ---------------------------------------------------------------------------
# sanity checks
# ---------------------------------------------------------------------------

def test_sanity_checks_pass(matrix):
    s_i = np.array([1.0, 0.5, float("nan")])
    regimes = ["A", "A", "buried"]
    w = np.array([1.0, 1.0, 0.0])
    run_sanity_checks(s_i, 0.9, 0.95, regimes, w)


def test_sanity_buried_nan(caplog, matrix):
    import logging
    s_i = np.array([1.0, 0.5])
    regimes = ["A", "buried"]
    w = np.array([1.0, 0.0])
    with caplog.at_level(logging.WARNING):
        run_sanity_checks(s_i, 0.9, 0.95, regimes, w)
    assert any("buried" in r.message.lower() for r in caplog.records)
