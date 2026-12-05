"""The :class:`Structure` container: one model of a macromolecule, stored as numpy arrays.

Every atom is one row. Instead of a tree of Python objects (structure -> chain -> residue
-> atom), the atoms live in flat numpy arrays ("columns"), which makes selections and
geometry fast and easy to vectorise::

    >>> import numpy as np
    >>> s = Structure.from_atoms(
    ...     names=["N", "CA", "C", "O"], resnames=["GLY"] * 4, chains=["A"] * 4,
    ...     resseqs=[1] * 4, coords=np.eye(4, 3))
    >>> len(s), s.n_residues, s.sequence()
    (4, 1, 'G')
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Three-letter -> one-letter codes. Common modified residues map to their parent amino acid
# (e.g. selenomethionine MSE, used for X-ray phasing, is reported as M).
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # modified / ambiguous residues
    "MSE": "M", "SEC": "U", "PYL": "O", "HSD": "H", "HSE": "H", "HSP": "H",
    "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C", "SEP": "S", "TPO": "T",
    "PTR": "Y", "MLY": "K", "ASX": "B", "GLX": "Z", "UNK": "X",
}  # fmt: skip

ONE_TO_THREE = {v: k for k, v in list(THREE_TO_ONE.items())[:20]}

WATER_NAMES = {"HOH", "WAT", "H2O", "DOD", "TIP3", "SOL"}

_COLUMNS = (
    "record", "serial", "name", "altloc", "resname", "chain", "resseq", "icode",
    "coords", "occupancy", "bfactor", "element",
)  # fmt: skip


_IONS = {"ZN", "FE", "MG", "MN", "CL", "BR", "NA", "CA", "K", "CU", "CO", "NI", "CD", "SE"}


def _guess_element(name: str, resname: str = "") -> str:
    """Guess the element from an atom name when the file does not give it.

    Single-atom ions are named after themselves (residue ``ZN``, atom ``ZN``); everything
    else in a protein is named starting with its element letter (``CA`` = alpha carbon).
    """
    if name == resname and name.upper() in _IONS:
        return name.upper()
    letters = "".join(ch for ch in name if ch.isalpha())
    return letters[0].upper() if letters else "X"


@dataclass
class Structure:
    """One model of a structure. All per-atom arrays have the same length."""

    record: np.ndarray  # "ATOM" or "HETATM"
    serial: np.ndarray  # atom serial number
    name: np.ndarray  # atom name, e.g. "CA"
    altloc: np.ndarray  # alternate location indicator ("" if none)
    resname: np.ndarray  # residue name, e.g. "ALA"
    chain: np.ndarray  # chain identifier
    resseq: np.ndarray  # residue sequence number (int)
    icode: np.ndarray  # insertion code ("" if none)
    coords: np.ndarray  # (n_atoms, 3) Cartesian coordinates in Ångström
    occupancy: np.ndarray
    bfactor: np.ndarray  # temperature (B) factor; pLDDT for AlphaFold models
    element: np.ndarray
    header: dict = field(default_factory=dict)  # id, title, method, resolution, ...
    model: int = 1

    def __post_init__(self) -> None:
        self.coords = np.asarray(self.coords, dtype=float).reshape(-1, 3)
        n = len(self.coords)
        for col in _COLUMNS:
            arr = np.asarray(getattr(self, col))
            if len(arr) != n:
                raise ValueError(f"column {col!r} has length {len(arr)}, expected {n}")
            setattr(self, col, arr)
        self.resseq = self.resseq.astype(int)
        self._residue_index: np.ndarray | None = None

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_atoms(
        cls,
        names,
        resnames,
        chains,
        resseqs,
        coords,
        *,
        elements=None,
        bfactors=None,
        record="ATOM",
        header: dict | None = None,
    ) -> Structure:
        """Build a structure from minimal per-atom information (handy for tests)."""
        n = len(names)
        names = np.asarray(names, dtype=object)
        if elements is None:
            elements = [_guess_element(nm, rn) for nm, rn in zip(names, resnames)]
        return cls(
            record=np.full(n, record, dtype=object),
            serial=np.arange(1, n + 1),
            name=names,
            altloc=np.full(n, "", dtype=object),
            resname=np.asarray(resnames, dtype=object),
            chain=np.asarray(chains, dtype=object),
            resseq=np.asarray(resseqs, dtype=int),
            icode=np.full(n, "", dtype=object),
            coords=np.asarray(coords, dtype=float),
            occupancy=np.ones(n),
            bfactor=np.zeros(n) if bfactors is None else np.asarray(bfactors, dtype=float),
            element=np.asarray(elements, dtype=object),
            header=dict(header or {}),
        )

    # ------------------------------------------------------------------ basics
    def __len__(self) -> int:
        return len(self.coords)

    def __repr__(self) -> str:
        pid = self.header.get("id", "")
        label = f"{pid} " if pid else ""
        return (
            f"<Structure {label}model={self.model}: {len(self)} atoms, "
            f"{self.n_residues} residues, chains={''.join(self.chains)}>"
        )

    @property
    def chains(self) -> list[str]:
        """Chain identifiers in the order they appear."""
        return list(dict.fromkeys(self.chain.tolist()))

    @property
    def residue_index(self) -> np.ndarray:
        """For every atom, the index (0, 1, 2, ...) of the residue it belongs to."""
        if self._residue_index is None:
            if len(self) == 0:
                self._residue_index = np.zeros(0, dtype=int)
            else:
                key = np.array(
                    [f"{c}|{r}|{i}" for c, r, i in zip(self.chain, self.resseq, self.icode)]
                )
                new = np.ones(len(self), dtype=bool)
                new[1:] = key[1:] != key[:-1]
                self._residue_index = np.cumsum(new) - 1
        return self._residue_index

    @property
    def n_residues(self) -> int:
        return int(self.residue_index[-1] + 1) if len(self) else 0

    def residue_starts(self) -> np.ndarray:
        """Index of the first atom of every residue."""
        idx = self.residue_index
        return np.flatnonzero(np.r_[True, idx[1:] != idx[:-1]]) if len(self) else idx

    def residues(self) -> list[dict]:
        """One small record (chain, resseq, icode, resname) per residue."""
        return [
            {
                "chain": self.chain[i],
                "resseq": int(self.resseq[i]),
                "icode": self.icode[i],
                "resname": self.resname[i],
            }
            for i in self.residue_starts()
        ]

    # ------------------------------------------------------------------ selections
    def subset(self, mask) -> Structure:
        """New structure with only the atoms where ``mask`` is True (or the given indices)."""
        mask = np.asarray(mask)
        kwargs = {col: getattr(self, col)[mask] for col in _COLUMNS}
        return Structure(**kwargs, header=self.header, model=self.model)

    def is_protein(self) -> np.ndarray:
        """Mask of atoms belonging to amino-acid residues (standard or modified)."""
        return np.isin(self.resname, list(THREE_TO_ONE))

    def is_water(self) -> np.ndarray:
        return np.isin(self.resname, list(WATER_NAMES))

    def is_hydrogen(self) -> np.ndarray:
        return np.isin(self.element, ["H", "D"])

    def is_ligand(self) -> np.ndarray:
        """HETATM groups that are neither water nor amino acids (ligands, ions, ...)."""
        return (self.record == "HETATM") & ~self.is_protein() & ~self.is_water()

    def select(
        self,
        *,
        chain: str | list[str] | None = None,
        name: str | list[str] | None = None,
        resname: str | list[str] | None = None,
        protein: bool | None = None,
        heavy: bool = False,
    ) -> Structure:
        """Simple selections, combined with AND, for example::

        s.select(chain="A", name="CA")       # alpha carbons of chain A
        s.select(protein=True, heavy=True)   # protein atoms without hydrogens
        """
        mask = np.ones(len(self), dtype=bool)
        for col, value in (("chain", chain), ("name", name), ("resname", resname)):
            if value is not None:
                values = [value] if isinstance(value, str) else list(value)
                mask &= np.isin(getattr(self, col), values)
        if protein is not None:
            mask &= self.is_protein() if protein else ~self.is_protein()
        if heavy:
            mask &= ~self.is_hydrogen()
        return self.subset(mask)

    def ca(self) -> Structure:
        """Alpha-carbon atoms of amino-acid residues (one per residue)."""
        return self.select(name="CA", protein=True)

    # ------------------------------------------------------------------ sequence
    def sequence(self, chain: str | None = None) -> str:
        """One-letter amino-acid sequence of the residues present in the coordinates."""
        s = self if chain is None else self.select(chain=chain)
        s = s.subset(s.is_protein())
        return "".join(THREE_TO_ONE.get(s.resname[i], "X") for i in s.residue_starts())

    def sequences(self) -> dict[str, str]:
        """Sequence of every chain that contains amino acids."""
        out = {c: self.sequence(c) for c in self.chains}
        return {c: seq for c, seq in out.items() if seq}

    # ------------------------------------------------------------------ transforms
    def copy(self) -> Structure:
        new = self.subset(np.ones(len(self), dtype=bool))
        new.coords = self.coords.copy()
        return new

    def transformed(self, rotation: np.ndarray, translation: np.ndarray) -> Structure:
        """Copy with coordinates ``x @ rotation.T + translation``."""
        new = self.copy()
        new.coords = self.coords @ np.asarray(rotation).T + np.asarray(translation)
        return new
