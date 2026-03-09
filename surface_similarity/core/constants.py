"""All hardcoded lookup tables and normalization statistics.

No I/O or scientific computation here — pure data declarations.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# One-letter code ordering (canonical, used throughout the package)
# ---------------------------------------------------------------------------
AA_ORDER = [
    "A", "C", "D", "E", "F", "G", "H", "I", "K", "L",
    "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y",
]

# ---------------------------------------------------------------------------
# Non-standard residue mappings (MSE -> MET, etc.)
# ---------------------------------------------------------------------------
NONSTANDARD_MAP: dict[str, str] = {
    "MSE": "MET",
    "SEC": "CYS",
    "PYL": "LYS",
    "HYP": "PRO",
    "LLP": "LYS",
    "MLY": "LYS",
    "TPO": "THR",
    "SEP": "SER",
    "PTR": "TYR",
    "CSO": "CYS",
    "CSS": "CYS",
    "OCS": "CYS",
    "CME": "CYS",
    "NEP": "HIS",
    "HIC": "HIS",
    "ALY": "LYS",
    "M3L": "LYS",
}

# Three-letter to one-letter conversion
THREE_TO_ONE: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D",
    "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

ONE_TO_THREE: dict[str, str] = {v: k for k, v in THREE_TO_ONE.items()}

# ---------------------------------------------------------------------------
# Formal charge at pH 7.0
# ---------------------------------------------------------------------------
FORMAL_CHARGE: dict[str, float] = {
    "A": 0.0, "C": 0.0, "D": -1.0, "E": -1.0, "F": 0.0,
    "G": 0.0, "H": 0.1, "I": 0.0, "K": 1.0, "L": 0.0,
    "M": 0.0, "N": 0.0, "P": 0.0, "Q": 0.0, "R": 1.0,
    "S": 0.0, "T": 0.0, "V": 0.0, "W": 0.0, "Y": 0.0,
}

# ---------------------------------------------------------------------------
# Wimley-White hydrophobicity (kcal/mol)
# ---------------------------------------------------------------------------
HYDROPHOBICITY: dict[str, float] = {
    "A": -0.17, "R": -0.81, "N": -0.42, "D": -1.23, "C":  0.24,
    "Q": -0.58, "E": -2.02, "G": -0.01, "H": -0.17, "I":  0.31,
    "L":  0.56, "K": -0.99, "M":  0.23, "F":  1.13, "P": -0.45,
    "S": -0.13, "T": -0.14, "W":  1.85, "Y":  0.94, "V": -0.07,
}

# ---------------------------------------------------------------------------
# H-bond donors (Lipinski-style, side-chain only, backbone excluded)
# ---------------------------------------------------------------------------
HBD: dict[str, int] = {
    "A": 0, "R": 5, "N": 2, "D": 0, "C": 1,
    "Q": 2, "E": 0, "G": 0, "H": 2, "I": 0,
    "L": 0, "K": 3, "M": 0, "F": 0, "P": 0,
    "S": 1, "T": 1, "W": 2, "Y": 1, "V": 0,
}

# ---------------------------------------------------------------------------
# H-bond acceptors (Lipinski-style, side-chain only, backbone excluded)
# ---------------------------------------------------------------------------
HBA: dict[str, int] = {
    "A": 0, "R": 0, "N": 2, "D": 4, "C": 0,
    "Q": 2, "E": 4, "G": 0, "H": 2, "I": 0,
    "L": 0, "K": 0, "M": 1, "F": 0, "P": 1,
    "S": 2, "T": 2, "W": 0, "Y": 1, "V": 0,
}

# ---------------------------------------------------------------------------
# Side-chain volume Å³ (Pontius et al.)
# ---------------------------------------------------------------------------
VOLUME: dict[str, float] = {
    "A":  88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
    "Q": 143.8, "E": 138.4, "G":  60.1, "H": 153.2, "I": 166.7,
    "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
    "S":  89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0,
}

# ---------------------------------------------------------------------------
# Maximum SASA for rSASA normalization (Å², Miller et al. 1987)
# ---------------------------------------------------------------------------
MAX_SASA_MILLER: dict[str, float] = {
    "A": 113.0, "R": 241.0, "N": 158.0, "D": 151.0, "C": 140.0,
    "Q": 189.0, "E": 183.0, "G":  85.0, "H": 194.0, "I": 182.0,
    "L": 180.0, "K": 211.0, "M": 204.0, "F": 218.0, "P": 143.0,
    "S": 122.0, "T": 146.0, "W": 259.0, "Y": 229.0, "V": 160.0,
}

# ---------------------------------------------------------------------------
# Feature tables mapped by feature key (for profile.py)
# ---------------------------------------------------------------------------
FEATURE_TABLES: dict[str, dict[str, float]] = {
    "charge":        {aa: FORMAL_CHARGE[aa] for aa in AA_ORDER},
    "hydrophobicity":{aa: HYDROPHOBICITY[aa] for aa in AA_ORDER},
    "hbd":           {aa: float(HBD[aa]) for aa in AA_ORDER},
    "hba":           {aa: float(HBA[aa]) for aa in AA_ORDER},
    "volume":        {aa: VOLUME[aa] for aa in AA_ORDER},
}

VALID_FEATURES = frozenset(FEATURE_TABLES.keys())

# ---------------------------------------------------------------------------
# Per-feature z-score normalization statistics (μ, σ) computed across all
# 20 standard amino acids.  Hard-coded to avoid runtime dependency.
# ---------------------------------------------------------------------------
import statistics as _stats

def _compute_stats(table: dict[str, float]) -> tuple[float, float]:
    vals = [table[aa] for aa in AA_ORDER]
    mu = sum(vals) / len(vals)
    sigma = _stats.pstdev(vals)  # population std
    return mu, sigma


FEATURE_STATS: dict[str, tuple[float, float]] = {
    feat: _compute_stats(FEATURE_TABLES[feat]) for feat in FEATURE_TABLES
}
