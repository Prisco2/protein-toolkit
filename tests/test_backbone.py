import numpy as np
import pytest

import protkit as pk
from protkit.backbone import extract_backbone


def test_backbone_has_one_entry_per_residue(dimer):
    bb = extract_backbone(dimer)
    assert len(bb) == 248
    assert not np.isnan(bb.CA).any()
    # one segment per chain: no missing residues inside the chains of 2RBG
    assert len(bb.segments()) == 2


def test_phi_psi_match_biopython(dimer):
    # reference values from Bio.PDB.Polypeptide.get_phi_psi_list() for chain A, residues 13-16
    table = pk.residue_table(dimer.select(chain="A"), sasa=False).set_index("resseq")
    ref = {13: (-71.03, 156.39), 14: (-52.94, -36.23), 15: (-68.65, -11.21),
           16: (-99.81, -7.74)}  # fmt: skip
    for resseq, (phi, psi) in ref.items():
        assert table.loc[resseq, "phi"] == pytest.approx(phi, abs=0.01)
        assert table.loc[resseq, "psi"] == pytest.approx(psi, abs=0.01)


def test_chain_ends_have_undefined_angles(dimer):
    ang = pk.backbone_dihedrals(dimer)
    bb = extract_backbone(dimer)
    starts = [a for a, _ in bb.segments()]
    stops = [b - 1 for _, b in bb.segments()]
    assert np.isnan(ang["phi"][starts]).all()
    assert np.isnan(ang["psi"][stops]).all()
    assert np.isnan(ang["omega"][starts]).all()


def test_peptide_bonds_are_trans(dimer):
    omega = pk.backbone_dihedrals(dimer)["omega"]
    omega = omega[~np.isnan(omega)]
    assert (np.abs(omega) > 150).mean() > 0.97
    assert pk.cis_peptides(dimer) == []


def test_helix_residues_sit_in_the_alpha_region(capsid):
    t = pk.residue_table(capsid, sasa=False)
    helix = t[t.ss == "H"]
    assert helix.phi.median() == pytest.approx(-63, abs=8)
    assert helix.psi.median() == pytest.approx(-42, abs=8)
    assert (helix.rama_region == "alpha_R").mean() > 0.95


def test_ramachandran_regions():
    regions = pk.ramachandran_region([-60, -120, 60, 60, np.nan], [-45, 130, 45, -150, 0])
    assert list(regions) == ["alpha_R", "beta", "alpha_L", "other", "undefined"]


def test_chain_break_is_detected():
    # two glycines 10 Å apart: not bonded, so phi/psi across the gap are undefined
    names = ["N", "CA", "C", "O"] * 2
    coords = np.array(
        [
            [0, 0, 0],
            [1.46, 0, 0],
            [2.0, 1.4, 0],
            [1.5, 2.4, 0],
            [12, 0, 0],
            [13.46, 0, 0],
            [14, 1.4, 0],
            [13.5, 2.4, 0],
        ],
        float,
    )
    s = pk.Structure.from_atoms(names, ["GLY"] * 8, ["A"] * 8, [1] * 4 + [2] * 4, coords)
    bb = extract_backbone(s)
    assert list(bb.connected) == [False, False]
    assert np.isnan(pk.backbone_dihedrals(bb)["phi"]).all()
