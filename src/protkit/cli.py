"""Command-line interface.

Examples::

    protkit info 1A8O              # a bundled example, a file path, or a PDB ID to download
    protkit dssp my_protein.pdb
    protkit table my_protein.cif -o residues.csv
    protkit compare model.pdb crystal.pdb
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from . import io
from .analysis import residue_table, summary
from .secondary import assign_dssp
from .superpose import compare


def load(source: str, model: int = 0):
    """A file path, the name of a bundled example, or a PDB ID to fetch."""
    if Path(source).exists():
        return io.read_structure(source, model=model)
    if source.upper() in io.EXAMPLES:
        return io.load_example(source, model=model)
    if re.fullmatch(r"[0-9][A-Za-z0-9]{3}", source):
        return io.fetch_models(source)[model]
    raise SystemExit(f"error: {source!r} is not a file, an example or a PDB ID")


def _info(args) -> None:
    s = load(args.source, args.model)
    info = summary(s)
    print(f"{info['id'] or args.source}: {info['title']}")
    if info["method"]:
        res = f", {info['resolution']:.2f} Å" if info["resolution"] else ""
        print(f"  method        {info['method'].lower()}{res}")
    print(f"  chains        {', '.join(info['chains'])}")
    print(f"  residues      {info['n_residues']}  (atoms: {info['n_atoms']})")
    print(f"  mass          {info['mass_kda']:.1f} kDa")
    print(f"  Rg            {info['radius_of_gyration']:.1f} Å")
    f = info["three_state_fractions"]
    print(f"  helix/strand  {f['H']:.0%} / {f['E']:.0%}")
    if info["ligands"]:
        print(f"  ligands       {', '.join(info['ligands'])}")
    for chain, seq in s.sequences().items():
        print(f"  chain {chain} ({len(seq)} aa): {seq}")


def _dssp(args) -> None:
    s = load(args.source, args.model)
    for chain, seq in s.sequences().items():
        ss = assign_dssp(s.select(chain=chain))
        print(f">{chain}\n{seq}\n{ss}")


def _table(args) -> None:
    t = residue_table(load(args.source, args.model))
    if args.output:
        t.to_csv(args.output, index=False)
        print(f"wrote {len(t)} residues to {args.output}")
    else:
        print(t.to_string(index=False, float_format=lambda x: f"{x:.1f}"))


def _compare(args) -> None:
    a = load(args.mobile)
    b = load(args.target)
    if args.chain_mobile:
        a = a.select(chain=args.chain_mobile)
    if args.chain_target:
        b = b.select(chain=args.chain_target)
    c = compare(a, b, match=args.match)
    print(c.alignment.pretty())
    print(f"\naligned residues  {c.n_aligned}   sequence identity {c.alignment.identity:.0%}")
    print(f"CA RMSD           {c.rmsd:.2f} Å (all)   {c.core_rmsd:.2f} Å "
          f"(core, {c.n_core} residues)")  # fmt: skip
    print(f"TM-score          {c.tm_score:.3f}")
    if args.output:
        io.write_pdb(c.fitted, args.output)
        print(f"superposed mobile structure written to {args.output}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="protkit", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn, helptext in (
        ("info", _info, "summary of a structure"),
        ("dssp", _dssp, "DSSP secondary structure per chain"),
        ("table", _table, "per-residue table (angles, SS, SASA)"),
    ):
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("source", help="file, example name (1A8O, 2RBG, 2EQQ) or PDB ID")
        sp.add_argument("--model", type=int, default=0, help="model index (NMR), default 0")
        if name == "table":
            sp.add_argument("-o", "--output", help="write CSV here instead of printing")
        sp.set_defaults(func=fn)
    sp = sub.add_parser("compare", help="superpose two structures, report RMSD and TM-score")
    sp.add_argument("mobile")
    sp.add_argument("target")
    sp.add_argument("--chain-mobile")
    sp.add_argument("--chain-target")
    sp.add_argument("--match", choices=["sequence", "numbering"], default="sequence")
    sp.add_argument("-o", "--output", help="write the superposed mobile structure (PDB)")
    sp.set_defaults(func=_compare)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":  # pragma: no cover
    main(sys.argv[1:])
