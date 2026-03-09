"""Tests for surface substitution matrix loading and validation."""
import os
import textwrap
import tempfile
import pytest
import pandas as pd
import numpy as np

from surface_similarity.core.matrix import load_matrix, SurfaceMatrix


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_load_valid_matrix(matrix_path):
    m = load_matrix(matrix_path)
    assert isinstance(m, SurfaceMatrix)
    assert "b" in m.labels
    assert len(m.labels) == 21


def test_diagonal_is_one(matrix_path):
    m = load_matrix(matrix_path)
    df = m.dataframe
    for aa in df.index:
        assert abs(df.loc[aa, aa] - 1.0) < 1e-6, f"M({aa},{aa}) != 1.0"


def test_symmetric(matrix_path):
    m = load_matrix(matrix_path)
    arr = m.dataframe.values.astype(float)
    assert np.allclose(arr, arr.T, atol=1e-6)


def test_buried_col_non_positive(matrix_path):
    m = load_matrix(matrix_path)
    df = m.dataframe
    aas = [l for l in df.index if l != "b"]
    for aa in aas:
        assert df.loc[aa, "b"] <= 0, f"M({aa},b) = {df.loc[aa,'b']} > 0"


def test_all_entries_in_range(matrix_path):
    m = load_matrix(matrix_path)
    arr = m.dataframe.values.astype(float)
    assert arr.min() >= -1.0 - 1e-9
    assert arr.max() <= 1.0 + 1e-9


def test_lookup(matrix_path):
    m = load_matrix(matrix_path)
    assert m.lookup("K", "E") == pytest.approx(-0.9, abs=1e-4)
    assert m.lookup("K", "K") == pytest.approx(1.0, abs=1e-6)
    assert m.lookup("K", "b") <= 0


# ---------------------------------------------------------------------------
# Invariant violations → ValueError
# ---------------------------------------------------------------------------

def _write_bad_matrix(content: str) -> str:
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False)
    f.write(content)
    f.close()
    return f.name


def test_symmetry_violation_raises():
    AAs = ["A", "C", "b"]
    data = {aa: {b: (1.0 if aa == b else -0.3) for b in AAs} for aa in AAs}
    data["A"]["C"] = -0.3
    data["C"]["A"] = 0.5   # break symmetry
    data["A"]["b"] = -0.4
    data["C"]["b"] = -0.4
    data["b"]["A"] = -0.4
    data["b"]["C"] = -0.4
    df = pd.DataFrame(data).T
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        df.to_csv(f.name)
        path = f.name
    with pytest.raises(ValueError, match="symmetric"):
        load_matrix(path)
    os.unlink(path)


def test_positive_buried_raises():
    AAs = ["A", "C", "b"]
    data = {aa: {b: (1.0 if aa == b else -0.3) for b in AAs} for aa in AAs}
    data["A"]["b"] = 0.1   # positive M(A,b) — should raise
    data["b"]["A"] = 0.1
    df = pd.DataFrame(data).T
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        df.to_csv(f.name)
        path = f.name
    with pytest.raises(ValueError, match="buried"):
        load_matrix(path)
    os.unlink(path)


def test_out_of_range_raises():
    AAs = ["A", "C", "b"]
    data = {aa: {b: (1.0 if aa == b else -0.3) for b in AAs} for aa in AAs}
    data["A"]["C"] = 1.5   # out of range
    data["C"]["A"] = 1.5
    df = pd.DataFrame(data).T
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        df.to_csv(f.name)
        path = f.name
    with pytest.raises(ValueError, match="range"):
        load_matrix(path)
    os.unlink(path)
