"""Sequence and structure alignment wrappers.

- Sequence: Bio.Align.PairwiseAligner (BioPython >= 1.80; never pairwise2)
- Structure: TM-align external binary (auto-detected; non-fatal fallback)

No scientific logic — pure I/O.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Optional

from Bio.Align import PairwiseAligner, substitution_matrices

log = logging.getLogger(__name__)


@dataclass
class AlignmentResult:
    """Aligned position pairs and statistics."""
    # Parallel lists of per-alignment-column data
    aa_ref: list[str]          # one-letter; '-' for gap
    aa_var: list[str]
    idx_ref: list[Optional[int]]  # original residue index (None = gap)
    idx_var: list[Optional[int]]
    length: int
    n_identical: int
    n_gaps: int
    identity_pct: float
    method_used: str           # 'sequence' or 'structure'


def align(
    seq_ref: str,
    seq_var: str,
    method: str = "auto",
    pdb1: Optional[str] = None,
    pdb2: Optional[str] = None,
    chain1: str = "A",
    chain2: str = "A",
) -> AlignmentResult:
    """Align two sequences/structures.

    Parameters
    ----------
    seq_ref, seq_var : one-letter sequence strings (no gaps)
    method           : 'auto' | 'sequence' | 'structure'
    pdb1, pdb2       : PDB paths required when method='structure' or 'auto'
    chain1, chain2   : chain IDs for TM-align

    'auto' uses structure alignment if TM-align binary found and PDBs provided,
    otherwise falls back to sequence alignment (never a hard error).
    'structure' raises ValueError if TM-align is absent.
    """
    if method == "structure":
        if shutil.which("TMalign") is None:
            raise ValueError(
                "method='structure' requested but 'TMalign' binary not found in PATH. "
                "Install TM-align or use method='auto'."
            )
        return _tmalign(pdb1, pdb2, chain1, chain2, seq_ref, seq_var)

    if method == "auto":
        tmalign_bin = shutil.which("TMalign")
        if tmalign_bin and pdb1 and pdb2:
            try:
                return _tmalign(pdb1, pdb2, chain1, chain2, seq_ref, seq_var)
            except Exception as e:
                log.warning("TM-align failed (%s); falling back to sequence alignment.", e)

    return _sequence_align(seq_ref, seq_var)


# ---------------------------------------------------------------------------
# Sequence alignment (PairwiseAligner)
# ---------------------------------------------------------------------------

def _sequence_align(seq_ref: str, seq_var: str) -> AlignmentResult:
    aligner = PairwiseAligner()
    try:
        blosum62 = substitution_matrices.load("BLOSUM62")
        aligner.substitution_matrix = blosum62
    except Exception:
        pass  # fall through with default scoring
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    aligner.mode = "global"

    alignments = aligner.align(seq_ref, seq_var)
    best = next(iter(alignments))

    aligned_ref = str(best[0])
    aligned_var = str(best[1])

    return _parse_aligned_strings(aligned_ref, aligned_var, "sequence")


def _parse_aligned_strings(
    aligned_ref: str,
    aligned_var: str,
    method: str,
) -> AlignmentResult:
    aa_ref: list[str] = []
    aa_var: list[str] = []
    idx_ref: list[Optional[int]] = []
    idx_var: list[Optional[int]] = []

    ri = vi = 0
    for cr, cv in zip(aligned_ref, aligned_var):
        aa_ref.append(cr)
        aa_var.append(cv)
        if cr != "-":
            idx_ref.append(ri)
            ri += 1
        else:
            idx_ref.append(None)
        if cv != "-":
            idx_var.append(vi)
            vi += 1
        else:
            idx_var.append(None)

    length = len(aa_ref)
    n_identical = sum(1 for a, b in zip(aa_ref, aa_var) if a == b and a != "-")
    n_gaps = sum(1 for a, b in zip(aa_ref, aa_var) if a == "-" or b == "-")
    aligned_positions = length - n_gaps
    identity_pct = (n_identical / aligned_positions * 100) if aligned_positions > 0 else 0.0

    log.info(
        "Alignment (%s): length=%d, identity=%.1f%%, gaps=%d",
        method, length, identity_pct, n_gaps,
    )
    return AlignmentResult(
        aa_ref=aa_ref,
        aa_var=aa_var,
        idx_ref=idx_ref,
        idx_var=idx_var,
        length=length,
        n_identical=n_identical,
        n_gaps=n_gaps,
        identity_pct=identity_pct,
        method_used=method,
    )


# ---------------------------------------------------------------------------
# Structure alignment (TM-align)
# ---------------------------------------------------------------------------

def _tmalign(
    pdb1: str,
    pdb2: str,
    chain1: str,
    chain2: str,
    seq_ref: str,
    seq_var: str,
) -> AlignmentResult:
    with tempfile.TemporaryDirectory() as tmpdir:
        result = subprocess.run(
            ["TMalign", pdb1, pdb2, "-outfmt", "2"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0:
            raise RuntimeError(f"TMalign failed: {result.stderr}")

        aligned_ref, aligned_var = _parse_tmalign_output(result.stdout)
        if not aligned_ref:
            raise RuntimeError("Could not parse TM-align output.")

        log.info("TM-align succeeded; structure-based alignment used.")
        return _parse_aligned_strings(aligned_ref, aligned_var, "structure")


def _parse_tmalign_output(stdout: str) -> tuple[str, str]:
    """Extract aligned sequences from TM-align -outfmt 2 output."""
    lines = stdout.splitlines()
    # Format: three consecutive sequence lines — seq1, match, seq2
    seqs = []
    for line in lines:
        stripped = line.strip()
        if stripped and all(c in "ABCDEFGHIKLMNPQRSTVWYabcdefghiklmnpqrstvwy-" for c in stripped):
            seqs.append(stripped)
        if len(seqs) == 3:
            break
    if len(seqs) >= 2:
        return seqs[0].upper(), seqs[2].upper() if len(seqs) > 2 else seqs[1].upper()
    return "", ""
