"""Comparing structures: sequence alignment, optimal superposition (Kabsch) and RMSD/TM-score.

To compare two structures we need to know **which atoms correspond** (here: the CA atoms of
residues matched by a sequence alignment) and then find the **rotation and translation** that
brings one onto the other as closely as possible. The Kabsch algorithm solves that second
problem exactly, using a singular value decomposition (SVD).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources

import numpy as np

from .structure import THREE_TO_ONE, Structure


# ====================================================================== superposition
def rmsd(a, b) -> float:
    """Root-mean-square deviation between two equally long coordinate sets (no fitting).

    >>> rmsd([[0, 0, 0], [1, 0, 0]], [[0, 0, 1], [1, 0, 1]])
    1.0
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def kabsch(mobile, target, weights=None) -> tuple[np.ndarray, np.ndarray]:
    """Optimal rotation R and translation t so that ``mobile @ R.T + t`` best fits ``target``.

    Steps:
      1. move both point clouds so their centroids are at the origin;
      2. build the 3x3 covariance matrix H = Pᵀ Q;
      3. take its SVD, H = U S Vᵀ; the best rotation is R = V D Uᵀ, where D flips the sign
         of the last axis if needed so R is a proper rotation (no mirror image).
    """
    p = np.asarray(mobile, float)
    q = np.asarray(target, float)
    if p.shape != q.shape or p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"need two (n, 3) arrays of equal shape, got {p.shape} and {q.shape}")
    w = np.ones(len(p)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    pc = (w[:, None] * p).sum(axis=0)
    qc = (w[:, None] * q).sum(axis=0)
    h = ((p - pc) * w[:, None]).T @ (q - qc)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    t = qc - pc @ r.T
    return r, t


def superpose(mobile, target, *, cycles: int = 0, cutoff: float = 2.0):
    """Fit ``mobile`` onto ``target``. Returns ``(fitted, rmsd, rotation, translation, used)``.

    With ``cycles > 0`` the fit is refined like PyMOL's ``align``: pairs further apart than
    ``cutoff`` times the current RMSD are dropped and the fit is repeated, giving the RMSD of
    the conserved core (flexible loops and tails are left out). Pairs closer than 0.5 Å are
    always kept.
    ``used`` is the boolean mask of the pairs in the final fit.
    """
    p = np.asarray(mobile, float)
    q = np.asarray(target, float)
    used = np.ones(len(p), dtype=bool)
    r, t = kabsch(p, q)
    for _ in range(cycles):
        d = np.linalg.norm(p @ r.T + t - q, axis=1)
        new = d < max(cutoff * rmsd(p[used] @ r.T + t, q[used]), 0.5)  # never drop < 0.5 Å
        if new.sum() < 3 or np.array_equal(new, used):
            break
        used = new
        r, t = kabsch(p[used], q[used])
    fitted = p @ r.T + t
    return fitted, rmsd(fitted[used], q[used]), r, t, used


def tm_score(mobile, target, *, n_target: int | None = None, iterations: int = 20) -> float:
    """TM-score (Zhang & Skolnick 2004) for already matched CA pairs.

    Unlike RMSD, TM-score is between 0 and 1, does not depend much on protein length and
    is not dominated by a few badly matching loops: > 0.5 usually means the same fold, < 0.2
    is what unrelated proteins give. It needs its own superposition (the one maximising the
    score); this function approximates it by repeatedly re-fitting on the close pairs.
    """
    p = np.asarray(mobile, float)
    q = np.asarray(target, float)
    n_t = n_target or len(q)
    d0 = max(1.24 * np.cbrt(max(n_t - 15, 1)) - 1.8, 0.5)
    best = 0.0
    for cut in (d0, d0 + 1, d0 + 2, 4.0, 8.0):
        mask = np.ones(len(p), dtype=bool)
        for _ in range(iterations):
            if mask.sum() < 3:
                break
            r, t = kabsch(p[mask], q[mask])
            d = np.linalg.norm(p @ r.T + t - q, axis=1)
            best = max(best, float(np.sum(1 / (1 + (d / d0) ** 2)) / n_t))
            new = d < cut
            if np.array_equal(new, mask):
                break
            mask = new
    return best


# ====================================================================== sequence alignment
@lru_cache(maxsize=1)
def blosum62() -> dict[tuple[str, str], int]:
    text = (resources.files("protkit") / "data" / "blosum62.txt").read_text()
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    cols = lines[0].split()
    table = {}
    for ln in lines[1:]:
        row, *vals = ln.split()
        for c, v in zip(cols, vals):
            table[row, c] = int(v)
    return table


def _score(a: str, b: str) -> int:
    return blosum62().get((a, b), 1 if a == b else -1)


@dataclass
class Alignment:
    seq_a: str  # aligned sequences, with "-" for gaps
    seq_b: str
    score: float
    pairs: list[tuple[int, int]] = field(repr=False)  # (index in a, index in b) of matches

    @property
    def identity(self) -> float:
        """Fraction of aligned (non-gap) positions with the same amino acid."""
        if not self.pairs:
            return 0.0
        same = sum(1 for x, y in zip(self.seq_a, self.seq_b) if x == y and x != "-")
        return same / len(self.pairs)

    def pretty(self, width: int = 60) -> str:
        mid = "".join(
            "|" if x == y and x != "-" else (":" if x != "-" and y != "-" and _score(x, y) > 0
                                             else " ")
            for x, y in zip(self.seq_a, self.seq_b)
        )  # fmt: skip
        blocks = []
        for k in range(0, len(mid), width):
            blocks.append("\n".join(s[k : k + width] for s in (self.seq_a, mid, self.seq_b)))
        return "\n\n".join(blocks)


def align_sequences(a: str, b: str, gap_open: float = -10, gap_extend: float = -0.5) -> Alignment:
    """Global alignment (Needleman–Wunsch with affine gaps, Gotoh) scored with BLOSUM62.

    Gaps at the ends of either sequence are free, so a short domain aligns cleanly inside
    a longer construct.

    >>> aln = align_sequences("HEAGAWGHEE", "PAWHEAE")
    >>> len(aln.pairs) > 0
    True
    """
    n, m = len(a), len(b)
    neg = -1e9
    # Three score matrices: M ends in a match, X in a gap in b, Y in a gap in a.
    # T* remember which matrix (0=M, 1=X, 2=Y) each best score came from, for the traceback.
    M = np.full((n + 1, m + 1), neg)
    X = np.full((n + 1, m + 1), neg)
    Y = np.full((n + 1, m + 1), neg)
    TM = np.zeros((n + 1, m + 1), dtype=np.int8)
    TX = np.ones((n + 1, m + 1), dtype=np.int8)
    TY = np.full((n + 1, m + 1), 2, dtype=np.int8)
    M[0, 0] = 0.0
    X[1:, 0] = 0.0  # free leading gaps
    Y[0, 1:] = 0.0
    sub = np.array([[_score(x, y) for y in b] for x in a], dtype=float).reshape(n, m)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            prev = (M[i - 1, j - 1], X[i - 1, j - 1], Y[i - 1, j - 1])
            k = int(np.argmax(prev))
            M[i, j], TM[i, j] = sub[i - 1, j - 1] + prev[k], k
            o, e = (0.0, 0.0) if j == m else (gap_open, gap_extend)  # free trailing gaps
            cand = (M[i - 1, j] + o, X[i - 1, j] + e, Y[i - 1, j] + o)
            k = int(np.argmax(cand))
            X[i, j], TX[i, j] = cand[k], k
            o, e = (0.0, 0.0) if i == n else (gap_open, gap_extend)
            cand = (M[i, j - 1] + o, X[i, j - 1] + o, Y[i, j - 1] + e)
            k = int(np.argmax(cand))
            Y[i, j], TY[i, j] = cand[k], k
    finals = (M[n, m], X[n, m], Y[n, m])
    state = int(np.argmax(finals))
    score = float(finals[state])
    i, j = n, m
    out_a, out_b, pairs = [], [], []
    while i > 0 or j > 0:
        if i == 0:
            state = 2
        elif j == 0:
            state = 1
        if state == 0:
            out_a.append(a[i - 1])
            out_b.append(b[j - 1])
            pairs.append((i - 1, j - 1))
            state = TM[i, j]
            i, j = i - 1, j - 1
        elif state == 1:
            out_a.append(a[i - 1])
            out_b.append("-")
            state = TX[i, j]
            i -= 1
        else:
            out_a.append("-")
            out_b.append(b[j - 1])
            state = TY[i, j]
            j -= 1
    return Alignment("".join(out_a[::-1]), "".join(out_b[::-1]), score, pairs[::-1])


# ====================================================================== high level
@dataclass
class Comparison:
    """Result of :func:`compare`. Coordinates of ``fitted`` are in the target's frame."""

    alignment: Alignment
    rmsd: float  # CA RMSD over all matched residues after fitting
    core_rmsd: float  # CA RMSD after outlier rejection
    n_core: int
    tm_score: float
    rotation: np.ndarray
    translation: np.ndarray
    per_residue: np.ndarray  # CA deviation (Å) for every matched pair
    labels_mobile: list[str]
    labels_target: list[str]
    fitted: Structure  # whole mobile structure, moved onto the target

    @property
    def n_aligned(self) -> int:
        return len(self.per_residue)


def _ca_table(s: Structure) -> tuple[np.ndarray, str, list[str]]:
    ca = s.ca()
    seq = "".join(THREE_TO_ONE.get(r, "X") for r in ca.resname)
    labels = [f"{c}:{r}{n}{i}" for c, r, n, i in zip(ca.chain, ca.resname, ca.resseq, ca.icode)]
    return ca.coords, seq, labels


def compare(
    mobile: Structure,
    target: Structure,
    *,
    match: str = "sequence",
    cycles: int = 5,
    cutoff: float = 2.0,
) -> Comparison:
    """Superpose ``mobile`` onto ``target`` using their CA atoms.

    ``match="sequence"`` pairs residues through a BLOSUM62 sequence alignment (works for
    homologues and different constructs); ``match="numbering"`` pairs residues with the same
    chain-independent residue number and insertion code (e.g. NMR models of one protein).
    """
    xa, sa, la = _ca_table(mobile)
    xb, sb, lb = _ca_table(target)
    if match == "numbering":
        ka = [lbl.split(":", 1)[1] for lbl in la]
        kb = {lbl.split(":", 1)[1]: k for k, lbl in enumerate(lb)}
        pairs = [(i, kb[key]) for i, key in enumerate(ka) if key in kb]
        aln = Alignment(sa, sb, float(len(pairs)), pairs)
    elif match == "sequence":
        aln = align_sequences(sa, sb)
        pairs = aln.pairs
    else:
        raise ValueError("match must be 'sequence' or 'numbering'")
    if len(pairs) < 3:
        raise ValueError("fewer than 3 matched residues: cannot superpose")
    ia, ib = map(np.array, zip(*pairs))
    p, q = xa[ia], xb[ib]
    fitted_all, rms_all, _, _, _ = superpose(p, q)
    _, core, r, t, used = superpose(p, q, cycles=cycles, cutoff=cutoff)
    # report per-residue deviations in the frame of the full fit
    dev = np.linalg.norm(fitted_all - q, axis=1)
    r_all, t_all = kabsch(p, q)
    return Comparison(
        alignment=aln,
        rmsd=rms_all,
        core_rmsd=core,
        n_core=int(used.sum()),
        tm_score=tm_score(p, q, n_target=len(xb)),
        rotation=r_all,
        translation=t_all,
        per_residue=dev,
        labels_mobile=[la[i] for i in ia],
        labels_target=[lb[i] for i in ib],
        fitted=mobile.transformed(r_all, t_all),
    )
