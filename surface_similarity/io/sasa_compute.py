"""SASA computation: FreeSASA primary, BioPython ShrakeRupley fallback.

No scientific logic — pure I/O wrapper.
"""

from __future__ import annotations

import logging
from typing import Optional

log = logging.getLogger(__name__)


def compute_sasa(
    pdb_path: str,
    chain_id: str,
    probe_radius: float = 1.4,
    include_hetero: bool = False,
) -> dict[tuple[int, str], float]:
    """Compute per-residue SASA for a PDB chain.

    Tries FreeSASA first; falls back to BioPython ShrakeRupley if unavailable.
    Logs which engine was used.

    Returns
    -------
    dict keyed by (residue_number: int, insertion_code: str) → SASA (Å²)
    """
    try:
        return _compute_freesasa(pdb_path, chain_id, probe_radius, include_hetero)
    except Exception as e:
        log.warning("FreeSASA failed (%s); falling back to BioPython ShrakeRupley.", e)
        return _compute_shrake_rupley(pdb_path, chain_id, probe_radius, include_hetero)


def _compute_freesasa(
    pdb_path: str,
    chain_id: str,
    probe_radius: float,
    include_hetero: bool,
) -> dict[tuple[int, str], float]:
    import freesasa

    params = freesasa.Parameters()
    params.setProbeRadius(probe_radius)

    structure = freesasa.Structure(pdb_path)
    result = freesasa.calc(structure, params)

    sasa_map: dict[tuple[int, str], float] = {}
    n = structure.nAtoms()
    for i in range(n):
        res_name = structure.residueName(i).strip()
        res_num_str = structure.residueNumber(i).strip()
        ch = structure.chainLabel(i).strip()
        if ch != chain_id:
            continue

        # Parse residue number and insertion code
        icode = ""
        res_num_clean = res_num_str
        if res_num_str and not res_num_str[-1].isdigit():
            icode = res_num_str[-1]
            res_num_clean = res_num_str[:-1]
        try:
            resnum = int(res_num_clean)
        except ValueError:
            continue

        atom_sasa = result.atomArea(i)
        key = (resnum, icode)
        sasa_map[key] = sasa_map.get(key, 0.0) + atom_sasa

    log.info("SASA computed using FreeSASA (probe_radius=%.2f Å).", probe_radius)
    return sasa_map


def _compute_shrake_rupley(
    pdb_path: str,
    chain_id: str,
    probe_radius: float,
    include_hetero: bool,
) -> dict[tuple[int, str], float]:
    import warnings
    from Bio.PDB import PDBParser
    from Bio.PDB.SASA import ShrakeRupley

    parser = PDBParser(QUIET=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structure = parser.get_structure("protein", pdb_path)

    sr = ShrakeRupley(probe_radius=probe_radius)
    sr.compute(structure, level="R")

    model = structure[0]
    if chain_id not in model:
        raise ValueError(f"Chain '{chain_id}' not found in '{pdb_path}'.")

    chain = model[chain_id]
    sasa_map: dict[tuple[int, str], float] = {}

    for res in chain.get_residues():
        hetflag, resseq, icode = res.id
        if hetflag.strip() and not include_hetero:
            continue
        if hetflag.strip() == "W":
            continue
        key = (resseq, icode.strip())
        sasa_map[key] = float(res.sasa)

    log.info("SASA computed using BioPython ShrakeRupley (probe_radius=%.2f Å).", probe_radius)
    return sasa_map
