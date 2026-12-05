"""One-call summaries that combine the individual analyses into tables."""

from __future__ import annotations

import numpy as np

from .backbone import backbone_dihedrals, extract_backbone, ramachandran_region
from .contacts import contact_map, relative_contact_order
from .geometry import radius_of_gyration
from .sasa import residue_sasa
from .secondary import assign_dssp, to_three_state
from .structure import THREE_TO_ONE, Structure

# Kyte & Doolittle (1982) hydropathy: positive = hydrophobic.
KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4,
    "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8,
    "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}  # fmt: skip

# Average residue masses (Da) in a chain, i.e. amino acid minus water.
RESIDUE_MASS = {
    "A": 71.08, "R": 156.19, "N": 114.10, "D": 115.09, "C": 103.14, "E": 129.12,
    "Q": 128.13, "G": 57.05, "H": 137.14, "I": 113.16, "L": 113.16, "K": 128.17,
    "M": 131.19, "F": 147.18, "P": 97.12, "S": 87.08, "T": 101.10, "W": 186.21,
    "Y": 163.18, "V": 99.13,
}  # fmt: skip


def residue_table(structure: Structure, *, sasa: bool = True):
    """A pandas DataFrame with one row per amino-acid residue.

    Columns: chain, resseq, icode, resname, aa, phi, psi, omega, chi1, rama_region,
    ss (DSSP, 8 classes), ss3 (helix/strand/coil), bfactor (CA), and optionally
    sasa / rel_sasa.
    """
    import pandas as pd

    bb = extract_backbone(structure)
    ang = backbone_dihedrals(bb)
    ss = assign_dssp(bb)
    ca = structure.ca()
    table = pd.DataFrame(
        {
            "chain": bb.chain,
            "resseq": bb.resseq,
            "icode": bb.icode,
            "resname": bb.resname,
            "aa": [THREE_TO_ONE.get(r, "X") for r in bb.resname],
            "phi": ang["phi"],
            "psi": ang["psi"],
            "omega": ang["omega"],
            "chi1": ang["chi1"],
            "rama_region": ramachandran_region(ang["phi"], ang["psi"]),
            "ss": list(ss),
            "ss3": list(to_three_state(ss)),
            "bfactor": ca.bfactor if len(ca) == len(bb) else np.nan,
        }
    )
    table["label"] = bb.labels
    if sasa:
        res = residue_sasa(structure)
        if len(res["sasa"]) == len(table):
            table["sasa"] = res["sasa"]
            table["rel_sasa"] = res["relative"]
    return table


def summary(structure: Structure) -> dict:
    """Headline numbers for a structure (one model)."""
    prot = structure.subset(structure.is_protein() & ~structure.is_hydrogen())
    seqs = structure.sequences()
    ss = assign_dssp(structure)
    n_res = len(ss)
    ligands = structure.subset(structure.is_ligand())
    lig_names = sorted({f"{r}" for r in ligands.resname})
    mass = sum(RESIDUE_MASS.get(a, 110.0) for seq in seqs.values() for a in seq)
    mass += 18.02 * len(seqs)  # one water per chain for the free termini
    ca = structure.ca()
    cmap = contact_map(structure, 8.0) if 0 < n_res <= 3000 else None
    return {
        "id": structure.header.get("id", ""),
        "title": structure.header.get("title", ""),
        "method": structure.header.get("method", ""),
        "resolution": structure.header.get("resolution"),
        "chains": list(seqs),
        "n_residues": n_res,
        "n_atoms": len(structure),
        "n_waters": structure.subset(structure.is_water()).n_residues,
        "ligands": lig_names,
        "mass_kda": mass / 1000,
        "radius_of_gyration": radius_of_gyration(prot.coords, prot.element) if len(prot) else 0,
        "helix_fraction": ss.count("H") / n_res if n_res else 0,
        "strand_fraction": ss.count("E") / n_res if n_res else 0,
        "three_state_fractions": {
            k: to_three_state(ss).count(k) / n_res if n_res else 0 for k in "HEC"
        },
        "relative_contact_order": relative_contact_order(cmap, 3) if cmap is not None else None,
        "mean_bfactor": float(ca.bfactor.mean()) if len(ca) else None,
    }
