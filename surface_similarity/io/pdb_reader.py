"""PDB parsing, chain extraction, and residue record construction.

No scientific logic here — pure I/O.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Optional

from Bio.PDB import PDBParser
from Bio.PDB.Residue import Residue as BioResidue

from surface_similarity.core.constants import (
    NONSTANDARD_MAP,
    THREE_TO_ONE,
)

log = logging.getLogger(__name__)


@dataclass
class ResidueRecord:
    """One residue extracted from a PDB chain."""
    residue_number: int
    insertion_code: str
    chain_id: str
    aa_three: str                    # three-letter code (standardized)
    aa_one: str                      # one-letter code
    is_nonstandard: bool = False
    original_three: str = ""         # original code before remapping


def read_chain(
    pdb_path: str,
    chain_id: Optional[str] = None,
    include_hetero: bool = False,
) -> list[ResidueRecord]:
    """Parse a PDB file and return residues for the specified chain.

    Parameters
    ----------
    pdb_path     : path to PDB file
    chain_id     : chain to extract; if None, uses the first chain
    include_hetero : if True, include HETATM residues

    Returns
    -------
    List of ResidueRecord, ordered by residue number / insertion code.
    Non-standard residues are mapped via NONSTANDARD_MAP with a per-residue
    warning logged. Unmappable residues are treated as gaps (aa_one = '-').
    """
    parser = PDBParser(QUIET=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structure = parser.get_structure("protein", pdb_path)

    model = structure[0]

    if chain_id is None:
        chain_id = next(iter(model)).id
        log.debug("No chain_id specified; using first chain '%s'.", chain_id)

    if chain_id not in model:
        raise ValueError(
            f"Chain '{chain_id}' not found in '{pdb_path}'. "
            f"Available chains: {[c.id for c in model.get_chains()]}"
        )

    chain = model[chain_id]
    records: list[ResidueRecord] = []

    for res in chain.get_residues():
        hetflag, resseq, icode = res.id

        # Skip water and other HETATMs unless requested
        if hetflag.strip() and not include_hetero:
            continue
        # Skip HETATM residues even when include_hetero=False
        if hetflag.strip() == "W":
            continue

        resname = res.resname.strip()
        original = resname
        is_ns = False

        # Remap non-standard
        if resname not in THREE_TO_ONE:
            if resname in NONSTANDARD_MAP:
                mapped_three = NONSTANDARD_MAP[resname]
                log.warning(
                    "Non-standard residue %s at %s%d%s → mapped to %s.",
                    resname, chain_id, resseq, icode.strip(), mapped_three,
                )
                resname = mapped_three
                is_ns = True
            else:
                log.warning(
                    "Unmappable residue %s at %s%d%s → treated as gap.",
                    resname, chain_id, resseq, icode.strip(),
                )
                aa_one = "-"
                records.append(ResidueRecord(
                    residue_number=resseq,
                    insertion_code=icode.strip(),
                    chain_id=chain_id,
                    aa_three=resname,
                    aa_one="-",
                    is_nonstandard=True,
                    original_three=original,
                ))
                continue

        aa_one = THREE_TO_ONE[resname]
        records.append(ResidueRecord(
            residue_number=resseq,
            insertion_code=icode.strip(),
            chain_id=chain_id,
            aa_three=resname,
            aa_one=aa_one,
            is_nonstandard=is_ns,
            original_three=original,
        ))

    return records
