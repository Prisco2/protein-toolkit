"""Solvent-accessible surface area (SASA) with the Shrake–Rupley algorithm (1973).

Imagine rolling a water molecule (a 1.4 Å sphere) over the protein. The surface traced by
its centre is the solvent-accessible surface. Shrake & Rupley estimate it numerically:

1. place many evenly spread points on a sphere of radius (atom radius + 1.4 Å) around
   every atom;
2. a point is *accessible* if it is not inside the expanded sphere of any neighbour;
3. the atom's SASA is the sphere area times the fraction of accessible points.

Dividing a residue's SASA by its maximum possible value (the residue in an extended
Gly-X-Gly tripeptide) gives the **relative SASA**: residues below ~20 % are usually called
buried, the rest exposed.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .structure import Structure

PROBE_RADIUS = 1.4  # Å, radius of a water molecule

# van der Waals radii (Å), Bondi (1964); hydrogens are ignored by default.
VDW_RADIUS = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "Se": 1.90, "H": 1.10, "P": 1.80}

# Maximum SASA (Å²) of each residue type, theoretical values from Tien et al. (2013).
MAX_ASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
    "MSE": 224.0,
}  # fmt: skip


def sphere_points(n: int = 200) -> np.ndarray:
    """``n`` nearly uniform points on the unit sphere (golden-section spiral)."""
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    r = np.sqrt(1 - z * z)
    theta = np.pi * (3 - np.sqrt(5)) * k
    return np.column_stack([r * np.cos(theta), r * np.sin(theta), z])


def atom_sasa(coords, radii, *, probe: float = PROBE_RADIUS, n_points: int = 200) -> np.ndarray:
    """SASA (Å²) of every atom, given coordinates and van der Waals radii."""
    xyz = np.asarray(coords, float)
    rad = np.asarray(radii, float) + probe
    pts = sphere_points(n_points)
    tree = cKDTree(xyz)
    neighbours = tree.query_ball_point(xyz, r=rad + rad.max())
    out = np.zeros(len(xyz))
    for i, nb in enumerate(neighbours):
        nb = np.array([j for j in nb if j != i], dtype=int)
        surf = xyz[i] + rad[i] * pts
        if len(nb):
            d2 = ((surf[:, None, :] - xyz[nb][None, :, :]) ** 2).sum(axis=2)
            buried = (d2 < rad[nb][None, :] ** 2).any(axis=1)
            free = n_points - buried.sum()
        else:
            free = n_points
        out[i] = 4 * np.pi * rad[i] ** 2 * free / n_points
    return out


def residue_sasa(
    structure: Structure,
    *,
    include_hetero: bool = False,
    probe: float = PROBE_RADIUS,
    n_points: int = 200,
) -> dict[str, np.ndarray]:
    """Absolute and relative SASA per amino-acid residue (only residues with a CA atom).

    Waters and hydrogens are removed first. Ligands are ignored unless
    ``include_hetero=True``, in which case they also shield the residues they touch.
    """
    s = structure.subset(~structure.is_water() & ~structure.is_hydrogen())
    if not include_hetero:
        s = s.subset(s.is_protein())
    radii = np.array([VDW_RADIUS.get(e, 1.8) for e in s.element])
    per_atom = atom_sasa(s.coords, radii, probe=probe, n_points=n_points)
    prot = s.is_protein()
    starts = s.residue_starts()
    stops = np.r_[starts[1:], len(s)]
    absolute, relative = [], []
    for a, b in zip(starts, stops):
        if not prot[a] or "CA" not in s.name[a:b].tolist():
            continue
        area = float(per_atom[a:b].sum())
        absolute.append(area)
        relative.append(area / MAX_ASA.get(s.resname[a], 200.0))
    return {"sasa": np.array(absolute), "relative": np.array(relative)}
