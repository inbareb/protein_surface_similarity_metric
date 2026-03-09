"""Surface substitution matrix loader and validator.

The matrix is a 21×21 CSV (20 AAs + buried pseudo-residue 'b').
All scientific logic here is pure — no file system side effects.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class SurfaceMatrix:
    """Loaded, validated surface substitution matrix."""

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df
        self._labels = list(df.index)

    # ------------------------------------------------------------------
    def lookup(self, a: str, b: str) -> float:
        """Return M(a, b).  'b' can be the buried pseudo-residue."""
        return float(self._df.loc[a, b])

    @property
    def labels(self) -> list[str]:
        return self._labels

    @property
    def dataframe(self) -> pd.DataFrame:
        return self._df


def load_matrix(path: str) -> SurfaceMatrix:
    """Load and validate the surface substitution matrix CSV.

    Raises ValueError on any invariant violation:
      - M(a,a) == 1.0 for all a
      - All entries in [-1, 1]
      - M is symmetric
      - All M(a, 'b') <= 0
    """
    df = pd.read_csv(path, index_col=0)
    df.index = [str(x).strip() for x in df.index]
    df.columns = [str(x).strip() for x in df.columns]

    labels = list(df.index)

    if list(df.columns) != labels:
        raise ValueError("Matrix row and column labels do not match.")

    arr = df.values.astype(float)

    # Invariant 1: diagonal == 1.0
    diag = np.diag(arr)
    if not np.allclose(diag, 1.0, atol=1e-6):
        bad = [labels[i] for i, v in enumerate(diag) if abs(v - 1.0) > 1e-6]
        raise ValueError(f"M(a,a) != 1.0 for: {bad}")

    # Invariant 2: all entries in [-1, 1]
    if arr.min() < -1.0 - 1e-9 or arr.max() > 1.0 + 1e-9:
        raise ValueError(
            f"Matrix entries out of [-1,1] range: min={arr.min():.4f}, max={arr.max():.4f}"
        )

    # Invariant 3: symmetric
    if not np.allclose(arr, arr.T, atol=1e-6):
        raise ValueError("Matrix is not symmetric.")

    # Invariant 4: all M(a, 'b') <= 0
    if "b" not in labels:
        raise ValueError("Buried pseudo-residue 'b' column/row missing from matrix.")
    aas = [l for l in labels if l != "b"]
    for aa in aas:
        val = float(df.loc[aa, "b"])
        if val > 1e-9:
            raise ValueError(
                f"M({aa!r}, 'b') = {val:.4f} > 0; all buried penalties must be <= 0."
            )

    return SurfaceMatrix(df)
