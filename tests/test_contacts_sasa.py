import numpy as np
import pytest

import protkit as pk
from protkit.sasa import atom_sasa, sphere_points


def test_distance_matrix_is_symmetric(capsid):
    for mode in ("CA", "CB", "min"):
        d = pk.residue_distance_matrix(capsid, mode)
        assert d.shape == (70, 70)
        np.testing.assert_allclose(d, d.T)
        assert np.all(np.diag(d) == 0)


def test_closest_atoms_are_closer_than_alpha_carbons(capsid):
    ca = pk.residue_distance_matrix(capsid, "CA")
    mn = pk.residue_distance_matrix(capsid, "min")
    assert np.all(mn <= ca + 1e-9)


def test_neighbouring_residues_are_in_contact(capsid):
    cmap = pk.contact_map(capsid, 8.0)
    assert all(cmap[i, i + 1] for i in range(69))  # consecutive CA are 3.8 Å apart
    no_local = pk.contact_map(capsid, 8.0, min_separation=3)
    assert not no_local[10, 11] and not no_local[10, 12]


def test_contact_order_sheets_vs_helices(capsid, dimer):
    rco_helical = pk.relative_contact_order(pk.contact_map(capsid, 8.0), 3)
    rco_mixed = pk.relative_contact_order(pk.contact_map(dimer.select(chain="A"), 8.0), 3)
    assert 0 < rco_helical < rco_mixed


def test_dimer_interface(dimer):
    a, b = pk.interface_residues(dimer, "A", "B")
    assert 5 < len(a) < 60 and 5 < len(b) < 60
    assert all(x.startswith("A:") for x in a)


def test_sphere_points_are_on_the_unit_sphere():
    pts = sphere_points(500)
    np.testing.assert_allclose(np.linalg.norm(pts, axis=1), 1.0)
    np.testing.assert_allclose(pts.mean(axis=0), 0, atol=0.01)


def test_isolated_atom_sasa_is_a_sphere():
    area = atom_sasa([[0, 0, 0]], [1.7])[0]
    assert area == pytest.approx(4 * np.pi * (1.7 + 1.4) ** 2)


def test_two_overlapping_atoms_bury_each_other():
    one = atom_sasa([[0, 0, 0]], [1.7], n_points=2000)[0]
    two = atom_sasa([[0, 0, 0], [2.0, 0, 0]], [1.7, 1.7], n_points=2000)
    # exact: each loses a spherical cap of height r - d/2
    r = 3.1
    expected = one - 2 * np.pi * r * (r - 1.0)
    np.testing.assert_allclose(two, expected, rtol=0.01)


def test_sasa_matches_biopython_total(dimer):
    # Bio.PDB.SASA.ShrakeRupley(n_points=960) on protein atoms of 2RBG gives 13442 Å²
    total = pk.residue_sasa(dimer, n_points=960)["sasa"].sum()
    assert total == pytest.approx(13442, rel=0.005)


def test_hydrophobic_residues_are_more_buried(dimer):
    t = pk.residue_table(dimer)
    hyd = t.resname.isin(["LEU", "ILE", "VAL", "PHE", "MET"])
    charged = t.resname.isin(["LYS", "GLU", "ASP", "ARG"])
    assert t.rel_sasa[hyd].mean() < 0.6 * t.rel_sasa[charged].mean()
