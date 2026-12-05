import gzip

import numpy as np
import pytest

import protkit as pk
from protkit.io import parse_mmcif, parse_pdb, resolve_altlocs


def test_pdb_header_and_counts(capsid):
    assert capsid.header["id"] == "1A8O"
    assert capsid.header["resolution"] == pytest.approx(1.70)
    assert "X-RAY" in capsid.header["method"]
    assert len(capsid.header["helices"]) == 5
    assert capsid.chains == ["A"]
    assert capsid.ca().n_residues == 70


def test_selenomethionine_is_read_as_methionine(capsid):
    # MSE is a HETATM record, but it is part of the protein chain
    assert "MSE" in set(capsid.resname)
    assert capsid.sequence().startswith("MDIRQGPKEP")
    assert capsid.sequence().count("M") >= 4


def test_pdb_and_mmcif_give_the_same_atoms(capsid):
    cif = pk.load_example("1A8O", fmt="cif")
    assert len(cif) == len(capsid)
    np.testing.assert_allclose(cif.coords, capsid.coords)
    assert (cif.name == capsid.name).all()
    assert (cif.resseq == capsid.resseq).all()
    assert cif.header["resolution"] == pytest.approx(1.70)
    assert cif.header["helices"][0] == ("A", 161, "A", 175)


def test_multiple_models(nmr_models):
    assert len(nmr_models) == 20
    assert [m.model for m in nmr_models[:3]] == [1, 2, 3]
    assert all(len(m) == len(nmr_models[0]) for m in nmr_models)
    assert not np.allclose(nmr_models[0].coords, nmr_models[1].coords)


def test_two_chains(dimer):
    assert dimer.chains[:2] == ["A", "B"]
    seqs = dimer.sequences()
    assert seqs["A"] == seqs["B"]
    assert "SO4" in set(dimer.subset(dimer.is_ligand()).resname)


def test_round_trip_through_pdb_text(dimer):
    again = pk.parse_models(pk.to_pdb_string(dimer))[0]
    assert len(again) == len(dimer)
    np.testing.assert_allclose(again.coords, dimer.coords, atol=1e-3)
    assert (again.element == dimer.element).all()
    assert (again.name == dimer.name).all()


def test_round_trip_multi_model(nmr_models, tmp_path):
    path = tmp_path / "ens.pdb"
    pk.write_pdb(nmr_models[:3], path)
    back = pk.read_models(path)
    assert len(back) == 3
    np.testing.assert_allclose(back[2].coords, nmr_models[2].coords, atol=1e-3)


def test_gzip_and_plain_files_read_the_same(tmp_path):
    raw = gzip.decompress(pk.example_path("1A8O").read_bytes())
    (tmp_path / "x.pdb").write_bytes(raw)
    a = pk.read_structure(tmp_path / "x.pdb")
    b = pk.read_structure(pk.example_path("1A8O"))
    np.testing.assert_allclose(a.coords, b.coords)


ALTLOC_PDB = """\
ATOM      1  N   SER A   1       0.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA  SER A   1       1.458   0.000   0.000  1.00 10.00           C
ATOM      3  OG ASER A   1       2.000   1.000   0.000  0.30 10.00           O
ATOM      4  OG BSER A   1       2.000  -1.000   0.000  0.70 10.00           O
END
"""


def test_altlocs_keep_highest_occupancy():
    s = parse_pdb(ALTLOC_PDB)[0]
    assert len(s) == 3
    og = s.select(name="OG")
    assert og.coords[0, 1] == pytest.approx(-1.0)  # the B conformer (occupancy 0.7)
    every = parse_pdb(ALTLOC_PDB, altloc="all")[0]
    assert len(every) == 4
    assert len(resolve_altlocs(every)) == 3


def test_mmcif_quoted_values_and_text_fields():
    text = """data_TEST
_struct.title
;A multi-line
title
;
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 C "C1'" . G A 5 ? 1.0 2.0 3.0 1.0 20.0 1
ATOM 2 N 'N9' . G A 5 ? 4.0 5.0 6.0 1.0 20.0 1
#
"""
    s = parse_mmcif(text)[0]
    assert list(s.name) == ["C1'", "N9"]
    assert s.header["title"] == "A multi-line\ntitle"
    np.testing.assert_allclose(s.coords[1], [4, 5, 6])


def test_rejects_non_structure_text():
    with pytest.raises(ValueError):
        pk.parse_models("hello world\n")


def test_fetch_validates_id():
    with pytest.raises(ValueError):
        pk.fetch_models("not-an-id")
