"""Tests for output writers."""
import json
import os
import tempfile
import pytest
import pandas as pd

from surface_similarity.io.writers import (
    write_summary_json,
    write_per_residue_csv,
    write_charge_map_csv,
    write_batch_csv,
)

REQUIRED_CSV_COLS = {
    "position", "residue_number_ref", "residue_number_test",
    "aa_ref", "aa_test", "sasa_ref", "sasa_test",
    "rsasa_ref", "rsasa_test", "regime", "weight", "s_i",
    "weighted_contribution", "charge_ref", "charge_test", "charge_change",
    "glycosylation_risk", "in_epitope",
}


def _make_per_residue_df():
    return pd.DataFrame([{
        "position": 0,
        "residue_number_ref": 1,
        "residue_number_test": 1,
        "aa_ref": "K",
        "aa_test": "E",
        "sasa_ref": 85.0,
        "sasa_test": 70.0,
        "rsasa_ref": 0.40,
        "rsasa_test": 0.38,
        "regime": "A",
        "weight": 1.0,
        "s_i": -0.9,
        "weighted_contribution": -0.9,
        "charge_ref": 1.0,
        "charge_test": -1.0,
        "charge_change": -2.0,
        "glycosylation_risk": False,
        "in_epitope": False,
    }])


def test_write_per_residue_csv_columns():
    df = _make_per_residue_df()
    with tempfile.TemporaryDirectory() as tmp:
        write_per_residue_csv(tmp, df)
        out = pd.read_csv(os.path.join(tmp, "per_residue_scores.csv"))
        assert REQUIRED_CSV_COLS.issubset(set(out.columns))


def test_write_summary_json_schema():
    with tempfile.TemporaryDirectory() as tmp:
        write_summary_json(
            tmp,
            version="2.0",
            mode="baseline",
            reference="ref.pdb",
            test="test.pdb",
            s_global=0.81,
            s_epitope=0.74,
            cov=0.92,
            q_norm=0.87,
            t_norm=0.96,
            active_components=["cov", "q"],
            surface_counts={"R_ref": 87, "R_test": 84, "A_shared": 80,
                            "B_ref_only": 7, "C_test_only": 4},
            top_divergent=[],
            charge_summary={"ref_net_surface_charge": 3.1, "test_net_surface_charge": 0.8,
                            "charge_difference": -2.3, "charge_reversals": []},
            parameters={"alpha": 1.0, "threshold": 30.0,
                        "threshold_type": "absolute", "sasa_weighted": False},
        )
        path = os.path.join(tmp, "summary.json")
        assert os.path.exists(path)
        with open(path) as f:
            data = json.load(f)
        assert data["version"] == "2.0"
        assert "test" in data
        assert "S_global" in data["scores"]
        assert "P" not in data["scores"]
        assert "surface_residue_counts" in data
        assert "charge_map_summary" in data


def test_write_batch_csv():
    df = pd.DataFrame([
        {"rank": 1, "name": "t1", "S_global": 0.9, "COV": 0.95},
        {"rank": 2, "name": "t2", "S_global": 0.7, "COV": 0.80},
    ])
    with tempfile.TemporaryDirectory() as tmp:
        write_batch_csv(tmp, df)
        out = pd.read_csv(os.path.join(tmp, "batch_summary.csv"))
        assert len(out) == 2
        assert "S_global" in out.columns


def test_write_charge_map_csv():
    df = pd.DataFrame([{
        "position": 0, "residue_number_ref": 1, "aa_ref": "K", "aa_test": "E",
        "charge_ref": 1.0, "charge_test": -1.0, "charge_change": -2.0,
        "sasa_ref": 85.0, "regime": "A",
    }])
    with tempfile.TemporaryDirectory() as tmp:
        write_charge_map_csv(tmp, df)
        out = pd.read_csv(os.path.join(tmp, "charge_map.csv"))
        assert "charge_ref" in out.columns
        assert "charge_test" in out.columns
