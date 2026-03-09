"""Pre-computed SASA table parser.

Expected TSV columns: residue_number, chain_id, amino_acid, sasa
No scientific logic — pure I/O.
"""

from __future__ import annotations

import pandas as pd


def read_sasa_table(path: str) -> dict[tuple[int, str], float]:
    """Parse a pre-computed SASA TSV and return a lookup dict.

    Returns
    -------
    dict keyed by (residue_number: int, chain_id: str) → sasa (float, Å²)
    """
    df = pd.read_csv(path, sep="\t")
    required = {"residue_number", "chain_id", "amino_acid", "sasa"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"SASA table missing columns: {missing}. Found: {list(df.columns)}")

    result: dict[tuple[int, str], float] = {}
    for _, row in df.iterrows():
        key = (int(row["residue_number"]), str(row["chain_id"]))
        result[key] = float(row["sasa"])
    return result
