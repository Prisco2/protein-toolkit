"""Residue–residue distance and contact maps.

A **contact map** is an N×N matrix that says which residues are close in space. Helices show
up as a thick band next to the diagonal, antiparallel β-sheets as lines perpendicular to the
diagonal and parallel sheets as lines parallel to it. Contact maps are what modern structure
predictors (AlphaFold's "distogram") learn to predict.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .geometry import distance_matrix
from .structure import Structure


def _protein_residues(structure: Structure) -> Structure:
    return structure.subset(structure.is_protein() & ~structure.is_hydrogen())


def residue_distance_matrix(structure: Structure, mode: str = "CA") -> np.ndarray:
    """Distances between residues (Å).

    ``mode="CA"`` uses alpha carbons, ``"CB"`` uses beta carbons (CA for glycine), and
    ``"min"`` uses the closest pair of heavy atoms between the two residues.
    """
    s = _protein_residues(structure)
    if mode in ("CA", "CB"):
        ca = s.select(name="CA")
        if mode == "CA":
            return distance_matrix(ca.coords)
        coords = []
        for start, stop in _residue_ranges(s):
            names = s.name[start:stop].tolist()
            if "CA" not in names:
                continue
            key = "CB" if "CB" in names else "CA"
            coords.append(s.coords[start + names.index(key)])
        return distance_matrix(np.array(coords))
    if mode == "min":
        ranges = [(a, b) for a, b in _residue_ranges(s) if "CA" in s.name[a:b].tolist()]
        owner = np.full(len(s), -1)
        for k, (a, b) in enumerate(ranges):
            owner[a:b] = k
        keep = owner >= 0
        xyz, owner = s.coords[keep], owner[keep]
        n = len(ranges)
        out = np.full((n, n), np.inf)
        tree = cKDTree(xyz)
        pairs = tree.sparse_distance_matrix(tree, max_distance=12.0, output_type="coo_matrix")
        ri, rj = owner[pairs.row], owner[pairs.col]
        np.minimum.at(out, (ri, rj), pairs.data)
        # residues further than 12 Å apart: fall back to CA distances (only used for display)
        ca = distance_matrix(np.array([s.coords[a + s.name[a:b].tolist().index("CA")]
                                       for a, b in ranges]))  # fmt: skip
        far = ~np.isfinite(out)
        out[far] = ca[far]
        np.fill_diagonal(out, 0.0)
        return out
    raise ValueError("mode must be 'CA', 'CB' or 'min'")


def _residue_ranges(s: Structure) -> list[tuple[int, int]]:
    starts = s.residue_starts()
    stops = np.r_[starts[1:], len(s)]
    return list(zip(starts.tolist(), stops.tolist()))


def contact_map(
    structure: Structure, cutoff: float = 8.0, mode: str = "CA", min_separation: int = 0
) -> np.ndarray:
    """Boolean contact map: residues closer than ``cutoff`` Å.

    The usual definitions are CA–CA (or CB–CB) < 8 Å, or any heavy atoms < 4–5 Å (``"min"``).
    ``min_separation`` hides contacts between residues fewer than that many positions apart
    in sequence (which are trivially close).
    """
    d = residue_distance_matrix(structure, mode)
    cmap = d < cutoff
    if min_separation:
        idx = np.arange(len(d))
        cmap &= np.abs(idx[:, None] - idx[None, :]) >= min_separation
    return cmap


def relative_contact_order(cmap: np.ndarray, min_separation: int = 1) -> float:
    """Relative contact order (Plaxco, Simons & Baker 1998).

    The average sequence separation of contacting residues divided by chain length. Proteins
    with many long-range contacts (high contact order, typical of β-sheets) tend to fold
    more slowly than mostly-local helical proteins.
    """
    n = len(cmap)
    i, j = np.nonzero(np.triu(cmap, k=min_separation))
    if len(i) == 0:
        return 0.0
    return float(np.mean(j - i) / n)


def contact_list(structure: Structure, cutoff: float = 4.5, min_separation: int = 3) -> list:
    """Pairs of residue labels whose closest heavy atoms are within ``cutoff`` Å."""
    from .backbone import extract_backbone

    labels = extract_backbone(structure).labels
    cmap = contact_map(structure, cutoff, mode="min", min_separation=min_separation)
    i, j = np.nonzero(np.triu(cmap, k=1))
    return [(labels[a], labels[b]) for a, b in zip(i, j)]


def interface_residues(structure: Structure, chain_a: str, chain_b: str, cutoff: float = 5.0):
    """Residues of ``chain_a`` and ``chain_b`` with heavy atoms within ``cutoff`` Å of the other.

    This is how protein–protein interfaces (e.g. the two halves of a dimer) are usually
    defined.
    """
    s = _protein_residues(structure)
    a = s.select(chain=chain_a)
    b = s.select(chain=chain_b)
    if not len(a) or not len(b):
        return [], []
    ta, tb = cKDTree(a.coords), cKDTree(b.coords)
    near = ta.query_ball_tree(tb, r=cutoff)
    hit_a = np.array([len(x) > 0 for x in near])
    hit_b = np.zeros(len(b), dtype=bool)
    for x in near:
        hit_b[x] = True

    def labels(sub: Structure, mask: np.ndarray) -> list[str]:
        seen = dict.fromkeys(
            f"{c}:{r}{n}{i}"
            for c, r, n, i in zip(sub.chain[mask], sub.resname[mask], sub.resseq[mask],
                                  sub.icode[mask])
        )  # fmt: skip
        return list(seen)

    return labels(a, hit_a), labels(b, hit_b)
