"""Shared pytest fixtures."""
import os
import pytest

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
MATRIX_PATH = os.path.join(os.path.dirname(__file__), "..", "surface_matrix.csv")


@pytest.fixture
def matrix_path():
    return os.path.abspath(MATRIX_PATH)


@pytest.fixture
def matrix(matrix_path):
    from surface_similarity.core.matrix import load_matrix
    return load_matrix(matrix_path)


@pytest.fixture
def fixtures_dir():
    return FIXTURES


@pytest.fixture
def identical_ref_pdb(fixtures_dir):
    return os.path.join(fixtures_dir, "identical_pair", "ref.pdb")


@pytest.fixture
def identical_var_pdb(fixtures_dir):
    return os.path.join(fixtures_dir, "identical_pair", "variant.pdb")


@pytest.fixture
def cr_ref_pdb(fixtures_dir):
    return os.path.join(fixtures_dir, "charge_reversal", "ref.pdb")


@pytest.fixture
def cr_var_pdb(fixtures_dir):
    return os.path.join(fixtures_dir, "charge_reversal", "variant.pdb")
