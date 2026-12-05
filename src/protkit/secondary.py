"""Secondary-structure assignment with the DSSP algorithm (Kabsch & Sander, 1983).

DSSP does not look at phi/psi angles. It finds **backbone hydrogen bonds** and recognises
the patterns they form:

1. Place the amide hydrogen of every residue (not in the file for X-ray structures) 1 Å from
   N, opposite the previous residue's C=O bond.
2. Score every C=O ··· H–N pair with an electrostatic energy

   E = 0.084 · 332 · (1/r_ON + 1/r_CH − 1/r_OH − 1/r_CN)  kcal/mol

   and call it a hydrogen bond when E < −0.5 kcal/mol.
3. An **n-turn** at residue i is an H-bond from C=O(i) to N–H(i+n). Two consecutive 4-turns
   make an α-helix (H), 3-turns a 3₁₀-helix (G), 5-turns a π-helix (I).
4. A **bridge** is a pair of residues on two strands joined by an H-bond ladder (parallel or
   antiparallel). Runs of bridges form β-ladders, and residues in them are a strand (E); an
   isolated bridge is B.
5. Leftover turns are T, and residues where the chain bends by more than 70° are S.

Codes: H α-helix · G 3₁₀-helix · I π-helix · E strand · B bridge · T turn · S bend · - coil.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .backbone import Backbone, extract_backbone
from .geometry import angle
from .structure import Structure

HBOND_CUTOFF = -0.5  # kcal/mol
_Q = 0.084 * 332.0  # partial charges (0.42e, 0.20e) times the electrostatic constant
_MIN_CA_DISTANCE = 9.0  # Å, pairs further apart cannot be H-bonded
_MIN_DISTANCE = 0.5  # Å, closer than this gives the minimal energy below
_MIN_ENERGY = -9.9

SS_CODES = {
    "H": "α-helix",
    "G": "3₁₀-helix",
    "I": "π-helix",
    "E": "β-strand",
    "B": "isolated β-bridge",
    "T": "turn",
    "S": "bend",
    "-": "coil",
}

THREE_STATE = {"H": "H", "G": "H", "I": "H", "E": "E", "B": "E"}


def to_three_state(ss: str) -> str:
    """Reduce the 8 DSSP classes to helix (H), strand (E) and coil (C)."""
    return "".join(THREE_STATE.get(c, "C") for c in ss)


def amide_hydrogens(bb: Backbone) -> np.ndarray:
    """Position the backbone H of each residue from the previous residue's C=O direction."""
    h = bb.N.copy()  # chain starts: DSSP puts the H on top of N
    c = np.flatnonzero(bb.connected)
    co = bb.C[c - 1] - bb.O[c - 1]
    h[c] = bb.N[c] + co / np.linalg.norm(co, axis=1, keepdims=True)
    return h


def hbond_energy_matrix(bb: Backbone) -> np.ndarray:
    """E[d, a]: energy (kcal/mol) of the H-bond N–H(d) ··· O=C(a); 0 where not computed."""
    n = len(bb)
    h = amide_hydrogens(bb)
    with np.errstate(invalid="ignore", divide="ignore"):
        r_on = cdist(bb.N, bb.O)
        r_ch = cdist(h, bb.C)
        r_oh = cdist(h, bb.O)
        r_cn = cdist(bb.N, bb.C)
        e = _Q * (1 / r_on + 1 / r_ch - 1 / r_oh - 1 / r_cn)
    too_close = (
        (r_on < _MIN_DISTANCE)
        | (r_ch < _MIN_DISTANCE)
        | (r_oh < _MIN_DISTANCE)
        | (r_cn < _MIN_DISTANCE)
    )
    e = np.where(too_close, _MIN_ENERGY, e)
    ca_d = cdist(bb.CA, bb.CA)
    ok = ca_d < _MIN_CA_DISTANCE
    ok &= ~np.eye(n, dtype=bool)
    ok[np.arange(n - 1), np.arange(1, n)] &= False  # NH(i) -> CO(i+1) is impossible
    ok &= (bb.resname != "PRO")[:, None]  # proline has no amide hydrogen
    e = np.where(ok & np.isfinite(e), e, 0.0)
    return np.round(e, 3)


def hbond_matrix(bb: Backbone) -> np.ndarray:
    """hb[i, j] is True when C=O of residue i accepts an H-bond from N–H of residue j."""
    return (hbond_energy_matrix(bb) < HBOND_CUTOFF).T


def _no_break(seg: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    n = len(seg)
    valid = (i >= 0) & (j < n)
    out = np.zeros(np.broadcast(i, j).shape, dtype=bool)
    ii = np.clip(i, 0, n - 1)
    jj = np.clip(j, 0, n - 1)
    out[...] = valid & (seg[ii] == seg[jj])
    return out


def _ladders(bridges: list[tuple[int, int, str]], seg: np.ndarray) -> list[dict]:
    """Group bridges into ladders, then join ladders separated by a β-bulge."""
    ladders: list[dict] = []
    for i, j, kind in bridges:
        for lad in ladders:
            if lad["type"] != kind or i != lad["i"][-1] + 1:
                continue
            if kind == "p" and j == lad["j"][-1] + 1 or kind == "a" and j == lad["j"][-1] - 1:
                lad["i"].append(i)
                lad["j"].append(j)
                break
        else:
            ladders.append({"type": kind, "i": [i], "j": [j]})
    # β-bulges: a gap of at most 1 residue on one strand and at most 4 on the other
    merged = True
    while merged:
        merged = False
        for a in range(len(ladders)):
            for b in range(a + 1, len(ladders)):
                la, lb = ladders[a], ladders[b]
                if la["type"] != lb["type"]:
                    continue
                if min(lb["i"]) < min(la["i"]):
                    la, lb = lb, la
                gi = min(lb["i"]) - max(la["i"])
                if la["type"] == "p":
                    gj = min(lb["j"]) - max(la["j"])
                else:
                    gj = min(la["j"]) - max(lb["j"])
                if gi <= 0 or gj <= 0:
                    continue
                if not ((gi < 6 and gj < 3) or (gi < 3 and gj < 6)):
                    continue
                if seg[max(la["i"])] != seg[min(lb["i"])]:
                    continue
                la["i"] += lb["i"]
                la["j"] += lb["j"]
                la["bulge"] = True
                ladders.remove(lb)
                merged = True
                break
            if merged:
                break
    return ladders


def assign_dssp(structure: Structure | Backbone) -> str:
    """DSSP secondary structure, one character per residue (see :data:`SS_CODES`)."""
    bb = structure if isinstance(structure, Backbone) else extract_backbone(structure)
    n = len(bb)
    ss = np.full(n, "-", dtype="<U1")
    if n < 3:
        return "".join(ss)
    seg = np.cumsum(~bb.connected)
    hb = hbond_matrix(bb)
    idx = np.arange(n)

    # ---- β-bridges and ladders (assigned first; α-helices may overwrite them later)
    pad = np.zeros((n + 2, n + 2), dtype=bool)
    pad[1:-1, 1:-1] = hb

    def h(di: int, dj: int, transpose: bool = False) -> np.ndarray:
        # matrix M[i, j] = hb[i+di, j+dj]  (or hb[j+dj, i+di] when transpose)
        if transpose:
            return pad[1 + dj : n + 1 + dj, 1 + di : n + 1 + di].T
        return pad[1 + di : n + 1 + di, 1 + dj : n + 1 + dj]

    # hb[a, b] means CO(a) -> NH(b). Bridge definitions from the DSSP paper:
    par = (h(-1, 0) & h(1, 0, transpose=True)) | (h(0, -1, transpose=True) & h(0, 1))
    #       Hbond(i-1, j) and Hbond(j, i+1)        Hbond(j-1, i) and Hbond(i, j+1)
    anti = (h(0, 0) & h(0, 0, transpose=True)) | (h(-1, 1) & h(1, -1, transpose=True))
    #       Hbond(i, j) and Hbond(j, i)            Hbond(i-1, j+1) and Hbond(j-1, i+1)
    ok_i = _no_break(seg, idx - 1, idx + 1)
    allowed = np.triu(np.ones((n, n), dtype=bool), k=3) & ok_i[:, None] & ok_i[None, :]
    bridges = [(int(i), int(j), "p") for i, j in np.argwhere(par & allowed)]
    bridges += [(int(i), int(j), "a") for i, j in np.argwhere(anti & allowed)]
    bridges.sort()
    for lad in _ladders(bridges, seg):
        code = "E" if len(lad["i"]) > 1 or lad.get("bulge") else "B"
        for lo, hi in ((min(lad["i"]), max(lad["i"])), (min(lad["j"]), max(lad["j"]))):
            for k in range(lo, hi + 1):
                if ss[k] != "E":
                    ss[k] = code

    # ---- helices from consecutive n-turns
    starts = {}
    for stride in (3, 4, 5):
        i = idx[: n - stride]
        turn = np.zeros(n, dtype=bool)
        turn[i] = hb[i, i + stride] & _no_break(seg, i, i + stride)
        starts[stride] = turn

    def helix(stride: int, code: str, allowed_over: str) -> None:
        t = starts[stride]
        for i in range(1, n - stride + 1):
            if t[i] and t[i - 1]:
                block = slice(i, i + stride)
                if all(c in allowed_over for c in ss[block]):
                    ss[block] = code

    helix(4, "H", "-HGIEBTS")  # α-helix wins over everything
    helix(3, "G", "-G")
    helix(5, "I", "-I")

    # ---- turns and bends for whatever is still coil
    for i in range(n):
        if ss[i] != "-":
            continue
        if any(starts[k][i - l] for k in (3, 4, 5) for l in range(1, k) if i - l >= 0):
            ss[i] = "T"
    if n >= 5:
        i = idx[2:-2]
        with np.errstate(invalid="ignore"):
            kappa = 180.0 - angle(bb.CA[i - 2], bb.CA[i], bb.CA[i + 2])
        bend = (kappa > 70) & _no_break(seg, i - 2, i + 2)
        for k in i[bend]:
            if ss[k] == "-":
                ss[k] = "S"
    return "".join(ss)


def ss_segments(ss: str) -> list[tuple[str, int, int]]:
    """Runs of identical codes: ``[(code, start, stop), ...]`` with ``stop`` exclusive."""
    out = []
    start = 0
    for k in range(1, len(ss) + 1):
        if k == len(ss) or ss[k] != ss[start]:
            out.append((ss[start], start, k))
            start = k
    return out
