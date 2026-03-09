"""N-glycosylation sequon detection.

Detects Asn-X-Ser/Thr sequons (X ≠ Pro) in the sequence.
Flags surface Asn residues within such sequons.
Does not alter any scores.
"""

from __future__ import annotations

import logging
from typing import Optional

from surface_similarity.io.pdb_reader import ResidueRecord

log = logging.getLogger(__name__)


def detect_sequons(
    residues: list[ResidueRecord],
    surface_set: set[int],
) -> set[int]:
    """Detect N-glycosylation sequons and return indices of at-risk Asn positions.

    Parameters
    ----------
    residues    : ordered list of ResidueRecord for the chain
    surface_set : set of residue indices (0-based in the residues list) that
                  are surface-exposed

    Returns
    -------
    Set of 0-based residue indices where glycosylation_risk = True:
      - Asn at position i
      - Position i is surface-exposed
      - residues[i+1].aa_one != 'P'  (X ≠ Pro)
      - residues[i+2].aa_one in {'S','T'}
    """
    at_risk: set[int] = set()
    n = len(residues)

    for i in range(n - 2):
        aa_i   = residues[i].aa_one
        aa_i1  = residues[i + 1].aa_one
        aa_i2  = residues[i + 2].aa_one

        if aa_i == "N" and aa_i1 != "P" and aa_i2 in ("S", "T"):
            if i in surface_set:
                at_risk.add(i)
                log.warning(
                    "Glycosylation risk: surface Asn at residue %d%s (sequon %s-%s-%s).",
                    residues[i].residue_number,
                    residues[i].insertion_code,
                    aa_i, aa_i1, aa_i2,
                )

    return at_risk
