"""Basic 3D geometry on atomic coordinates (all distances in Ångström, angles in degrees).

Every function accepts single points of shape ``(3,)`` or stacks of points ``(n, 3)`` and is
vectorised with numpy, so computing a thousand dihedrals costs the same code as one.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

# Standard atomic masses (g/mol) for the elements found in biomolecules.
ATOMIC_MASS = {
    "H": 1.008, "D": 2.014, "C": 12.011, "N": 14.007, "O": 15.999, "P": 30.974,
    "S": 32.06, "Se": 78.971, "Fe": 55.845, "Zn": 65.38, "Mg": 24.305, "Ca": 40.078,
    "Na": 22.990, "K": 39.098, "Cl": 35.45, "Mn": 54.938, "Cu": 63.546,
}  # fmt: skip


def distance(a, b) -> np.ndarray:
    """Euclidean distance between points ``a`` and ``b``.

    >>> distance([0, 0, 0], [3, 4, 0])
    np.float64(5.0)
    """
    return np.linalg.norm(np.asarray(b, float) - np.asarray(a, float), axis=-1)


def angle(a, b, c) -> np.ndarray:
    """Angle a-b-c at vertex ``b`` in degrees.

    >>> float(angle([1, 0, 0], [0, 0, 0], [0, 1, 0]))
    90.0
    """
    a, b, c = (np.asarray(p, float) for p in (a, b, c))
    v1, v2 = a - b, c - b
    cos = np.sum(v1 * v2, axis=-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def dihedral(p0, p1, p2, p3) -> np.ndarray:
    """Torsion (dihedral) angle defined by four points, in degrees, range (-180, 180].

    It is the angle between the plane (p0, p1, p2) and the plane (p1, p2, p3), looking down
    the p1 -> p2 bond. The sign follows the IUPAC convention: positive is clockwise.

    >>> round(float(dihedral([1, 0, 0], [0, 0, 0], [0, 0, 1], [0, 1, 1])), 6)
    90.0
    """
    p0, p1, p2, p3 = (np.asarray(p, float) for p in (p0, p1, p2, p3))
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    # project b0 and b2 onto the plane perpendicular to b1
    v = b0 - np.sum(b0 * b1n, axis=-1, keepdims=True) * b1n
    w = b2 - np.sum(b2 * b1n, axis=-1, keepdims=True) * b1n
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1n, v) * w, axis=-1)
    return np.degrees(np.arctan2(y, x))


def distance_matrix(a, b=None) -> np.ndarray:
    """All pairwise distances between two sets of points (or within one set)."""
    a = np.asarray(a, float)
    return cdist(a, a if b is None else np.asarray(b, float))


def masses(elements) -> np.ndarray:
    return np.array([ATOMIC_MASS.get(e, 12.011) for e in elements])


def center_of_mass(coords, elements=None) -> np.ndarray:
    """Mass-weighted centre (plain centroid when ``elements`` is None)."""
    coords = np.asarray(coords, float)
    w = np.ones(len(coords)) if elements is None else masses(elements)
    return (coords * w[:, None]).sum(axis=0) / w.sum()


def radius_of_gyration(coords, elements=None) -> float:
    """Radius of gyration: RMS distance of the atoms from their centre of mass.

    A compact globular protein of N residues has Rg ≈ 2.2 · N^0.38 Å; unfolded chains are
    much larger, so Rg is a quick compactness check.
    """
    coords = np.asarray(coords, float)
    w = np.ones(len(coords)) if elements is None else masses(elements)
    com = center_of_mass(coords, elements)
    return float(np.sqrt((w * np.sum((coords - com) ** 2, axis=1)).sum() / w.sum()))


def principal_axes(coords) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (descending) and eigenvectors (columns) of the gyration tensor.

    The ratios of the eigenvalues describe the overall shape (sphere vs rod vs disc).
    """
    x = np.asarray(coords, float)
    x = x - x.mean(axis=0)
    gyr = x.T @ x / len(x)
    vals, vecs = np.linalg.eigh(gyr)
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order]
