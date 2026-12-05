"""Backbone extraction and backbone torsion angles (phi, psi, omega) plus side-chain chi1.

The protein backbone is the repeating N–CA–C(=O) unit. Because the peptide bond C–N is
planar, the conformation of the backbone is almost entirely described by two rotations per
residue:

* **phi (φ)**: rotation about N–CA, defined by atoms C(i-1), N(i), CA(i), C(i)
* **psi (ψ)**: rotation about CA–C, defined by atoms N(i), CA(i), C(i), N(i+1)

**omega (ω)** is the peptide bond itself, CA(i-1), C(i-1), N(i), CA(i), and is ~180° (trans)
except for rare cis peptides, mostly before proline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import dihedral
from .structure import Structure

PEPTIDE_BOND_MAX = 2.0  # Å: a C(i-1)–N(i) distance above this means a chain break

# Atom that defines chi1 (N–CA–CB–X) for each residue type.
CHI1_ATOM = {
    "ARG": "CG", "ASN": "CG", "ASP": "CG", "CYS": "SG", "GLN": "CG", "GLU": "CG",
    "HIS": "CG", "ILE": "CG1", "LEU": "CG", "LYS": "CG", "MET": "CG", "MSE": "CG",
    "PHE": "CG", "PRO": "CG", "SER": "OG", "THR": "OG1", "TRP": "CG", "TYR": "CG",
    "VAL": "CG1",
}  # fmt: skip


@dataclass
class Backbone:
    """Backbone atoms of every amino-acid residue, in order (NaN where an atom is missing)."""

    chain: np.ndarray
    resseq: np.ndarray
    icode: np.ndarray
    resname: np.ndarray
    N: np.ndarray
    CA: np.ndarray
    C: np.ndarray
    O: np.ndarray  # noqa: E741 (the oxygen atom really is called O)
    CB: np.ndarray
    chi1_atom: np.ndarray
    connected: np.ndarray  # connected[i]: residue i is peptide-bonded to residue i-1

    def __len__(self) -> int:
        return len(self.CA)

    @property
    def labels(self) -> list[str]:
        """Human-readable residue labels such as ``A:LEU42``."""
        return [
            f"{c}:{r}{n}{i}"
            for c, r, n, i in zip(self.chain, self.resname, self.resseq, self.icode)
        ]

    def segments(self) -> list[tuple[int, int]]:
        """(start, stop) index ranges of continuous, unbroken stretches of chain."""
        starts = np.flatnonzero(~self.connected)
        stops = np.r_[starts[1:], len(self)]
        return list(zip(starts.tolist(), stops.tolist()))


def extract_backbone(structure: Structure) -> Backbone:
    """Collect N, CA, C, O (and CB) coordinates per amino-acid residue with a CA atom."""
    s = structure.subset(structure.is_protein() & ~structure.is_hydrogen())
    nan = np.full(3, np.nan)
    rows: dict[str, list] = {k: [] for k in ("chain", "resseq", "icode", "resname")}
    atoms: dict[str, list] = {k: [] for k in ("N", "CA", "C", "O", "CB", "X")}
    starts = s.residue_starts()
    stops = np.r_[starts[1:], len(s)]
    for a, b in zip(starts, stops):
        names = s.name[a:b].tolist()
        if "CA" not in names:
            continue
        lookup = dict(zip(names, s.coords[a:b]))
        resname = s.resname[a]
        rows["chain"].append(s.chain[a])
        rows["resseq"].append(int(s.resseq[a]))
        rows["icode"].append(s.icode[a])
        rows["resname"].append(resname)
        for key in ("N", "CA", "C", "O", "CB"):
            atoms[key].append(lookup.get(key, nan))
        # terminal oxygen is sometimes only present as OXT
        if "O" not in lookup and "OXT" in lookup:
            atoms["O"][-1] = lookup["OXT"]
        atoms["X"].append(lookup.get(CHI1_ATOM.get(resname, ""), nan))
    n = len(rows["chain"])
    arr = {k: np.array(v, dtype=float).reshape(n, 3) for k, v in atoms.items()}
    chain = np.array(rows["chain"], dtype=object)
    connected = np.zeros(n, dtype=bool)
    if n > 1:
        same_chain = chain[1:] == chain[:-1]
        with np.errstate(invalid="ignore"):
            bond = np.linalg.norm(arr["N"][1:] - arr["C"][:-1], axis=1)
        connected[1:] = same_chain & (bond < PEPTIDE_BOND_MAX)
    return Backbone(
        chain=chain,
        resseq=np.array(rows["resseq"], dtype=int),
        icode=np.array(rows["icode"], dtype=object),
        resname=np.array(rows["resname"], dtype=object),
        N=arr["N"], CA=arr["CA"], C=arr["C"], O=arr["O"], CB=arr["CB"],
        chi1_atom=arr["X"],
        connected=connected,
    )  # fmt: skip


def backbone_dihedrals(bb: Backbone | Structure) -> dict[str, np.ndarray]:
    """phi, psi, omega and chi1 for every residue, in degrees (NaN where undefined).

    phi is undefined for the first residue of every chain segment and psi for the last one.
    """
    if isinstance(bb, Structure):
        bb = extract_backbone(bb)
    n = len(bb)
    phi = np.full(n, np.nan)
    psi = np.full(n, np.nan)
    omega = np.full(n, np.nan)
    c = np.flatnonzero(bb.connected)  # residues bonded to the previous one
    if len(c):
        phi[c] = dihedral(bb.C[c - 1], bb.N[c], bb.CA[c], bb.C[c])
        psi[c - 1] = dihedral(bb.N[c - 1], bb.CA[c - 1], bb.C[c - 1], bb.N[c])
        omega[c] = dihedral(bb.CA[c - 1], bb.C[c - 1], bb.N[c], bb.CA[c])
    with np.errstate(invalid="ignore"):
        chi1 = dihedral(bb.N, bb.CA, bb.CB, bb.chi1_atom) if n else np.zeros(0)
    return {"phi": phi, "psi": psi, "omega": omega, "chi1": chi1}


# Rough rectangular regions of the Ramachandran plot. Real validation tools (MolProbity)
# use contours estimated from thousands of high-resolution structures; these boxes are a
# simple, transparent approximation that is good enough for colouring and counting.
RAMA_REGIONS = {
    "alpha_R": "right-handed helix (αR)",
    "beta": "extended strand / PPII (β)",
    "alpha_L": "left-handed helix (αL)",
    "other": "other",
}


def ramachandran_region(phi, psi) -> np.ndarray:
    """Classify (phi, psi) pairs into the coarse regions of :data:`RAMA_REGIONS`."""
    phi = np.atleast_1d(np.asarray(phi, float))
    psi = np.atleast_1d(np.asarray(psi, float))
    out = np.full(phi.shape, "other", dtype=object)
    beta = (phi >= -180) & (phi <= -45) & ((psi >= 90) | (psi <= -150))
    alpha_r = (phi >= -160) & (phi <= -20) & (psi >= -120) & (psi <= 50)
    alpha_l = (phi >= 20) & (phi <= 120) & (psi >= -20) & (psi <= 100)
    out[beta] = "beta"
    out[alpha_r] = "alpha_R"
    out[alpha_l] = "alpha_L"
    out[np.isnan(phi) | np.isnan(psi)] = "undefined"
    return out


def cis_peptides(bb: Backbone | Structure, tolerance: float = 30.0) -> list[str]:
    """Labels of residues preceded by a cis peptide bond (|omega| < tolerance)."""
    if isinstance(bb, Structure):
        bb = extract_backbone(bb)
    omega = backbone_dihedrals(bb)["omega"]
    with np.errstate(invalid="ignore"):
        hits = np.flatnonzero(np.abs(omega) < tolerance)
    labels = bb.labels
    return [labels[i] for i in hits]
