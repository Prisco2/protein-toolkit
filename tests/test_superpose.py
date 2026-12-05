import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import protkit as pk


def random_rotation(seed):
    return Rotation.random(random_state=seed).as_matrix()


@pytest.mark.parametrize("seed", range(5))
def test_kabsch_recovers_a_known_motion(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(30, 3)) * 10
    r_true = random_rotation(seed)
    t_true = rng.normal(size=3) * 20
    y = x @ r_true.T + t_true
    r, t = pk.kabsch(x, y)
    np.testing.assert_allclose(r, r_true, atol=1e-10)
    np.testing.assert_allclose(t, t_true, atol=1e-8)
    assert np.linalg.det(r) == pytest.approx(1.0)


def test_kabsch_never_returns_a_mirror_image():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(20, 3))
    mirrored = x * np.array([-1, 1, 1])
    r, _ = pk.kabsch(x, mirrored)
    assert np.linalg.det(r) == pytest.approx(1.0)


def test_kabsch_agrees_with_scipy():
    rng = np.random.default_rng(7)
    a = rng.normal(size=(40, 3))
    b = a @ random_rotation(1).T + rng.normal(scale=0.3, size=(40, 3))
    fitted, rms, *_ = pk.superpose(a, b)
    rot, _ = Rotation.align_vectors(b - b.mean(0), a - a.mean(0))
    ref = (a - a.mean(0)) @ rot.as_matrix().T + b.mean(0)
    np.testing.assert_allclose(fitted, ref, atol=1e-8)
    assert rms == pytest.approx(pk.rmsd(ref, b))


def test_rmsd_of_identical_and_shifted_sets():
    x = np.random.default_rng(0).normal(size=(10, 3))
    assert pk.rmsd(x, x) == 0
    assert pk.rmsd(x, x + [3, 4, 0]) == pytest.approx(5.0)


def test_outlier_rejection_finds_the_rigid_core():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(50, 3)) * 8
    y = x @ random_rotation(2).T
    y[:5] += rng.normal(scale=10, size=(5, 3))  # five floppy residues
    _, rms_all, *_ = pk.superpose(x, y)
    _, rms_core, _, _, used = pk.superpose(x, y, cycles=5)
    assert rms_core < 1e-6 < rms_all
    assert used.sum() == 45


def test_tm_score_limits():
    x = np.random.default_rng(1).normal(size=(80, 3)) * 10
    assert pk.tm_score(x, x @ random_rotation(4).T) == pytest.approx(1.0)
    noise = np.random.default_rng(2).normal(size=(80, 3)) * 10
    assert pk.tm_score(x, noise) < 0.3


def test_alignment_matches_biopython_score():
    # Biopython PairwiseAligner (BLOSUM62, open -10, extend -0.5, free end gaps) gives 15 and 104
    assert pk.align_sequences("HEAGAWGHEE", "PAWHEAE").score == 15
    aln = pk.align_sequences("MKTAYIAKQRQISFVKSHFSRQ", "KTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ")
    assert aln.score == 104
    assert aln.identity == 1.0
    assert aln.pairs[0] == (1, 0)


def test_dimer_chains_are_nearly_identical(dimer):
    res = pk.compare(dimer.select(chain="A"), dimer.select(chain="B"))
    assert res.n_aligned == 124
    assert res.alignment.identity == 1.0
    assert res.rmsd < 1.0
    assert res.tm_score > 0.95
    # the fitted copy of chain A lies on chain B
    moved = res.fitted.ca().coords
    assert pk.rmsd(moved, dimer.select(chain="B").ca().coords) == pytest.approx(res.rmsd)


def test_nmr_models_by_numbering(nmr_models):
    res = pk.compare(nmr_models[1], nmr_models[0], match="numbering")
    assert res.n_aligned == 28
    assert res.core_rmsd < res.rmsd
    # flexible termini deviate more than the middle of the peptide
    dev = res.per_residue
    assert dev[[0, 1, -2, -1]].mean() > dev[8:20].mean()


def test_unrelated_proteins_have_low_tm_score(capsid, dimer):
    res = pk.compare(capsid, dimer.select(chain="A"))
    assert res.tm_score < 0.35
