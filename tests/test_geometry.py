import numpy as np
import pytest

import protkit as pk
from protkit.geometry import principal_axes


def test_distance_and_angle():
    assert pk.distance([0, 0, 0], [1, 2, 2]) == pytest.approx(3.0)
    assert pk.angle([1, 0, 0], [0, 0, 0], [1, 1, 0]) == pytest.approx(45.0)


@pytest.mark.parametrize("target", [-179.0, -120.0, -60.0, 0.0, 45.0, 90.0, 150.0, 180.0])
def test_dihedral_recovers_constructed_angle(target):
    t = np.radians(target)
    p0 = [1, 0, 0]
    p1 = [0, 0, 0]
    p2 = [0, 0, 1.5]
    p3 = [np.cos(t), np.sin(t), 1.5]
    got = float(pk.dihedral(p0, p1, p2, p3))
    assert abs((got - target + 180) % 360 - 180) < 1e-9


def test_dihedral_is_vectorised():
    pts = np.random.default_rng(0).normal(size=(4, 50, 3))
    many = pk.dihedral(*pts)
    single = [float(pk.dihedral(*pts[:, k])) for k in range(50)]
    np.testing.assert_allclose(many, single)


def test_dihedral_invariant_to_rotation():
    rng = np.random.default_rng(1)
    pts = rng.normal(size=(4, 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    assert pk.dihedral(*pts) == pytest.approx(float(pk.dihedral(*(pts @ q.T))))


def test_radius_of_gyration_of_a_cube():
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    assert pk.radius_of_gyration(corners) == pytest.approx(np.sqrt(3))
    np.testing.assert_allclose(pk.center_of_mass(corners + 5), [5, 5, 5])


def test_globular_protein_is_compact(capsid):
    # empirical scaling for folded proteins: Rg ≈ 2.2 N^0.38 Å
    ca = capsid.ca()
    expected = 2.2 * ca.n_residues**0.38
    assert pk.radius_of_gyration(ca.coords) == pytest.approx(expected, rel=0.25)


def test_principal_axes_of_a_rod():
    rod = np.column_stack([np.linspace(0, 10, 50), np.zeros(50), np.zeros(50)])
    vals, vecs = principal_axes(rod)
    assert vals[0] > 100 * max(vals[1], 1e-12)
    assert abs(vecs[0, 0]) == pytest.approx(1.0)
