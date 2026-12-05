"""Reading and writing structure files: PDB and mmCIF (optionally gzip-compressed).

The two formats hold the same information:

* **PDB** is the classic fixed-column text format: every atom is one 80-character line,
  and each field sits in fixed columns (x is always columns 31-38, and so on).
* **mmCIF** (PDBx/mmCIF) is the modern, extensible replacement used by the Protein Data
  Bank since 2014. Atoms are a whitespace-separated table (``loop_``) whose columns are
  named by tags such as ``_atom_site.Cartn_x``. Very large structures only exist as mmCIF.
"""

from __future__ import annotations

import gzip
import re
import urllib.request
from collections.abc import Iterable
from importlib import resources
from pathlib import Path

import numpy as np

from .structure import Structure, _guess_element

RCSB_URL = "https://files.rcsb.org/download/{id}.{ext}"

EXAMPLES = {
    "1A8O": "HIV-1 capsid C-terminal domain (X-ray, all-alpha)",
    "2RBG": "Hypothetical protein ST0493, homodimer (X-ray, alpha/beta)",
    "2EQQ": "Growth-blocking peptide (solution NMR, 20 models)",
}


# ====================================================================== helpers
def _empty_columns() -> dict[str, list]:
    keys = (
        "model", "record", "serial", "name", "altloc", "resname", "chain", "resseq",
        "icode", "x", "y", "z", "occupancy", "bfactor", "element",
    )  # fmt: skip
    return {k: [] for k in keys}


def _columns_to_models(cols: dict[str, list], header: dict, altloc: str) -> list[Structure]:
    """Turn parsed columns (all models together) into one Structure per model."""
    if not cols["serial"]:
        return []
    arr = {k: np.array(v, dtype=object) for k, v in cols.items()}
    coords = np.column_stack([np.asarray(arr[c], dtype=float) for c in "xyz"])
    models = np.asarray(arr["model"], dtype=int)
    out = []
    for m in dict.fromkeys(models.tolist()):
        mask = models == m
        s = Structure(
            record=arr["record"][mask],
            serial=np.asarray(arr["serial"][mask], dtype=int),
            name=arr["name"][mask],
            altloc=arr["altloc"][mask],
            resname=arr["resname"][mask],
            chain=arr["chain"][mask],
            resseq=np.asarray(arr["resseq"][mask], dtype=int),
            icode=arr["icode"][mask],
            coords=coords[mask],
            occupancy=np.asarray(arr["occupancy"][mask], dtype=float),
            bfactor=np.asarray(arr["bfactor"][mask], dtype=float),
            element=arr["element"][mask],
            header=dict(header),
            model=m,
        )
        out.append(resolve_altlocs(s) if altloc == "best" else s)
    return out


def resolve_altlocs(s: Structure) -> Structure:
    """Keep one conformation where atoms have alternate locations.

    Crystal structures sometimes model a flexible side chain in two places ("A" and "B",
    each with partial occupancy). For geometry we keep, for every atom, the alternate with
    the highest occupancy (the first one on ties).
    """
    has_alt = s.altloc != ""
    if not has_alt.any():
        return s
    keep = ~has_alt
    best: dict[tuple, int] = {}
    for i in np.flatnonzero(has_alt):
        key = (s.chain[i], s.resseq[i], s.icode[i], s.name[i])
        j = best.get(key)
        if j is None or s.occupancy[i] > s.occupancy[j]:
            best[key] = i
    keep[list(best.values())] = True
    out = s.subset(keep)
    out.altloc = np.full(len(out), "", dtype=object)
    return out


def _open_text(path: str | Path) -> str:
    path = Path(path)
    data = path.read_bytes()
    if data[:2] == b"\x1f\x8b":  # gzip magic number
        data = gzip.decompress(data)
    return data.decode("utf-8", errors="replace")


# ====================================================================== PDB format
def parse_pdb(text: str, *, altloc: str = "best") -> list[Structure]:
    """Parse PDB-format text into a list of models (one Structure per MODEL).

    ``altloc="best"`` keeps a single conformation per atom; ``"all"`` keeps every alternate.
    """
    cols = _empty_columns()
    header: dict = {"helices": [], "strands": []}
    model = 1
    title_parts = []
    for line in text.splitlines():
        rec = line[:6].strip()
        if rec in ("ATOM", "HETATM"):
            line = line.ljust(80)
            name_raw = line[12:16]
            resname = line[17:20].strip()
            element = line[76:78].strip()
            if not element:
                element = _guess_element(name_raw.strip(), resname)
            cols["model"].append(model)
            cols["record"].append(rec)
            cols["serial"].append(int(line[6:11]) if line[6:11].strip().isdigit() else 0)
            cols["name"].append(name_raw.strip())
            cols["altloc"].append(line[16].strip())
            cols["resname"].append(resname)
            cols["chain"].append(line[21].strip())
            cols["resseq"].append(int(line[22:26]))
            cols["icode"].append(line[26].strip())
            cols["x"].append(float(line[30:38]))
            cols["y"].append(float(line[38:46]))
            cols["z"].append(float(line[46:54]))
            occ = line[54:60].strip()
            bf = line[60:66].strip()
            cols["occupancy"].append(float(occ) if occ else 1.0)
            cols["bfactor"].append(float(bf) if bf else 0.0)
            cols["element"].append(element.capitalize() if len(element) == 2 else element)
        elif rec == "MODEL":
            fields = line.split()
            model = int(fields[1]) if len(fields) > 1 else model + 1
        elif rec == "HEADER":
            header["id"] = line[62:66].strip()
            header["classification"] = line[10:50].strip()
        elif rec == "TITLE":
            title_parts.append(line[10:80].strip())
        elif rec == "EXPDTA":
            header["method"] = line[10:80].strip()
        elif rec == "REMARK" and line[9:10] == "2" and "RESOLUTION." in line:
            m = re.search(r"RESOLUTION\.\s+([\d.]+)", line)
            if m:
                header["resolution"] = float(m.group(1))
        elif rec == "HELIX":
            header["helices"].append(
                (line[19].strip(), int(line[21:25]), line[31].strip(), int(line[33:37]))
            )
        elif rec == "SHEET":
            header["strands"].append(
                (line[21].strip(), int(line[22:26]), line[32].strip(), int(line[33:37]))
            )
    if title_parts:
        header["title"] = " ".join(title_parts)
    # Element symbols like "SE" or "ZN" are stored upper case in PDB; normalise to "Se".
    for i, el in enumerate(cols["element"]):
        cols["element"][i] = el[0].upper() + el[1:].lower() if el else "X"
    return _columns_to_models(cols, header, altloc)


def _fmt_atom_name(name: str, element: str) -> str:
    # PDB convention: 1-letter elements start in column 14, so names are padded on the left.
    if len(name) >= 4 or len(element) == 2:
        return f"{name:<4}"
    return f" {name:<3}"


def to_pdb_string(structures: Structure | Iterable[Structure]) -> str:
    """Write one or more models as PDB text."""
    models = [structures] if isinstance(structures, Structure) else list(structures)
    lines = []
    multi = len(models) > 1
    for k, s in enumerate(models, start=1):
        if multi:
            lines.append(f"MODEL     {k:>4}")
        for i in range(len(s)):
            x, y, z = s.coords[i]
            lines.append(
                f"{s.record[i]:<6}{int(s.serial[i]) % 100000:>5} "
                f"{_fmt_atom_name(s.name[i], s.element[i])}{s.altloc[i] or ' ':1}"
                f"{s.resname[i]:>3} {(s.chain[i] or ' ')[:1]:1}{int(s.resseq[i]):>4}"
                f"{s.icode[i] or ' ':1}   {x:8.3f}{y:8.3f}{z:8.3f}"
                f"{s.occupancy[i]:6.2f}{s.bfactor[i]:6.2f}          {s.element[i].upper():>2}"
            )
        if multi:
            lines.append("ENDMDL")
    lines.append("END")
    return "\n".join(lines) + "\n"


def write_pdb(structures: Structure | Iterable[Structure], path: str | Path) -> None:
    Path(path).write_text(to_pdb_string(structures))


# ====================================================================== mmCIF format
_CIF_TOKEN = re.compile(r"""'(.*?)'(?=\s|$)|"(.*?)"(?=\s|$)|(\S+)""")


def _cif_tokens(text: str):
    """Split mmCIF text into tokens, honouring quotes and ;-delimited text fields."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(";"):
            block = [line[1:]]
            i += 1
            while i < len(lines) and not lines[i].startswith(";"):
                block.append(lines[i])
                i += 1
            yield "\n".join(block).strip()
            i += 1
            continue
        if line.startswith("#"):
            i += 1
            continue
        for m in _CIF_TOKEN.finditer(line):
            if m.group(3) is not None and m.group(3).startswith("#"):
                break  # comment to end of line
            yield next(g for g in m.groups() if g is not None)
        i += 1


def parse_cif_categories(text: str) -> dict[str, dict[str, list[str]]]:
    """Generic mmCIF reader: ``{category: {item: [values...]}}``.

    Both ``loop_`` tables and single ``_tag value`` pairs end up as lists of values.
    """
    data: dict[str, dict[str, list[str]]] = {}
    tokens = list(_cif_tokens(text))
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok.lower() == "loop_":
            i += 1
            tags = []
            while i < n and tokens[i].startswith("_"):
                tags.append(tokens[i])
                i += 1
            values = []
            while (
                i < n
                and not tokens[i].startswith("_")
                and tokens[i].lower() != "loop_"
                and not tokens[i].startswith("data_")
            ):
                values.append(tokens[i])
                i += 1
            ncol = len(tags)
            for c, tag in enumerate(tags):
                cat, _, item = tag[1:].partition(".")
                data.setdefault(cat, {})[item] = values[c::ncol]
        elif tok.startswith("_") and i + 1 < n:
            cat, _, item = tok[1:].partition(".")
            data.setdefault(cat, {})[item] = [tokens[i + 1]]
            i += 2
        else:
            i += 1
    return data


def parse_mmcif(text: str, *, altloc: str = "best") -> list[Structure]:
    """Parse mmCIF text into a list of models.

    Author numbering (``auth_seq_id``, ``auth_asym_id``) is used so residue numbers and chain
    names match the PDB-format file and the literature.
    """
    cats = parse_cif_categories(text)
    site = cats.get("atom_site")
    if not site:
        return []

    def col(*names, default=None):
        for nm in names:
            if nm in site:
                return site[nm]
        n = len(site["Cartn_x"])
        return [default] * n

    def clean(v: str) -> str:
        return "" if v in (".", "?") else v

    cols = _empty_columns()
    cols["model"] = [int(v) for v in col("pdbx_PDB_model_num", default="1")]
    cols["record"] = col("group_PDB", default="ATOM")
    cols["serial"] = [int(v) if v.isdigit() else 0 for v in col("id", default="0")]
    cols["name"] = [v.strip('"') for v in col("auth_atom_id", "label_atom_id")]
    cols["altloc"] = [clean(v) for v in col("label_alt_id", default=".")]
    cols["resname"] = col("auth_comp_id", "label_comp_id")
    cols["chain"] = col("auth_asym_id", "label_asym_id")
    seq = col("auth_seq_id", "label_seq_id")
    cols["resseq"] = [int(v) if clean(v) else 0 for v in seq]
    cols["icode"] = [clean(v) for v in col("pdbx_PDB_ins_code", default="?")]
    cols["x"], cols["y"], cols["z"] = site["Cartn_x"], site["Cartn_y"], site["Cartn_z"]
    cols["occupancy"] = [float(v) if clean(v) else 1.0 for v in col("occupancy", default="1")]
    cols["bfactor"] = [float(v) if clean(v) else 0.0 for v in col("B_iso_or_equiv", default="0")]
    cols["element"] = [
        (v[0].upper() + v[1:].lower()) if clean(v) else _guess_element(nm, rn)
        for v, nm, rn in zip(col("type_symbol", default="?"), cols["name"], cols["resname"])
    ]

    header: dict = {"helices": [], "strands": []}
    for key, cat, item in (
        ("id", "entry", "id"),
        ("title", "struct", "title"),
        ("method", "exptl", "method"),
        ("resolution", "refine", "ls_d_res_high"),
    ):
        val = cats.get(cat, {}).get(item, [None])[0]
        if val and clean(val):
            header[key] = float(val) if key == "resolution" else val
    conf = cats.get("struct_conf", {})
    for c1, r1, c2, r2 in zip(
        conf.get("beg_auth_asym_id", []), conf.get("beg_auth_seq_id", []),
        conf.get("end_auth_asym_id", []), conf.get("end_auth_seq_id", []),
    ):  # fmt: skip
        header["helices"].append((c1, int(r1), c2, int(r2)))
    rng = cats.get("struct_sheet_range", {})
    for c1, r1, c2, r2 in zip(
        rng.get("beg_auth_asym_id", []), rng.get("beg_auth_seq_id", []),
        rng.get("end_auth_asym_id", []), rng.get("end_auth_seq_id", []),
    ):  # fmt: skip
        header["strands"].append((c1, int(r1), c2, int(r2)))
    return _columns_to_models(cols, header, altloc)


# ====================================================================== high-level API
def _detect_format(text: str) -> str:
    head = text.lstrip()[:2000]
    if head.startswith("data_") or "_atom_site." in text[:200000]:
        return "cif"
    return "pdb"


def parse_models(text: str, fmt: str | None = None, *, altloc: str = "best") -> list[Structure]:
    """Parse text in either format (auto-detected when ``fmt`` is None)."""
    fmt = fmt or _detect_format(text)
    parser = parse_mmcif if fmt in ("cif", "mmcif") else parse_pdb
    models = parser(text, altloc=altloc)
    if not models:
        raise ValueError("no atoms found: is this a PDB or mmCIF file?")
    return models


def read_models(path: str | Path, *, altloc: str = "best") -> list[Structure]:
    """Read every model in a PDB/mmCIF file (``.gz`` allowed)."""
    path = Path(path)
    suffixes = [s.lower() for s in path.suffixes]
    fmt = "cif" if ".cif" in suffixes or ".mmcif" in suffixes else None
    return parse_models(_open_text(path), fmt, altloc=altloc)


def read_structure(path: str | Path, model: int = 0, *, altloc: str = "best") -> Structure:
    """Read one model (the first by default) from a PDB or mmCIF file."""
    return read_models(path, altloc=altloc)[model]


def fetch_pdb_text(pdb_id: str, fmt: str = "pdb", timeout: float = 30) -> str:
    """Download a file from the RCSB Protein Data Bank (needs internet)."""
    pdb_id = pdb_id.strip().upper()
    if not re.fullmatch(r"[0-9][A-Z0-9]{3}", pdb_id):
        raise ValueError(f"{pdb_id!r} is not a 4-character PDB ID")
    url = RCSB_URL.format(id=pdb_id, ext="cif" if fmt in ("cif", "mmcif") else "pdb")
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (fixed https URL)
        return resp.read().decode("utf-8", errors="replace")


def fetch_models(pdb_id: str, fmt: str = "cif") -> list[Structure]:
    """Download and parse an entry from the PDB (mmCIF by default: works for every entry)."""
    return parse_models(fetch_pdb_text(pdb_id, fmt), "cif" if fmt in ("cif", "mmcif") else "pdb")


def example_path(name: str, fmt: str = "pdb") -> Path:
    """Path of a bundled example file, e.g. ``example_path("1A8O")``."""
    ref = resources.files("protkit") / "data" / f"{name.upper()}.{fmt}.gz"
    return Path(str(ref))


def load_example(name: str, model: int = 0, fmt: str = "pdb") -> Structure:
    """Load a bundled example structure (see ``protkit.io.EXAMPLES``)."""
    return read_structure(example_path(name, fmt), model=model)
