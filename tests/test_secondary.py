"""DSSP results are compared with the reference implementation in mdtraj (DSSP 2.x port)."""

import numpy as np
import pytest

import protkit as pk
from protkit.backbone import extract_backbone
from protkit.secondary import hbond_energy_matrix, ss_segments, to_three_state

REF_2RBG = (
    "--SEEEEEE--GGGHHHHHHHHHHHHHHHT-SEEEEEEE-SS-HHHHHHHTHHHHHHTTTSEEEEEEE-GGGHHHHHHHHTT----"
    "EEEEEE-GGGHHHHHHHHHTS-HHHHTTEEEEESTT----SEEEEEE--GGGHHHHHHHHHHHHHHHT-SEEEEEEE-SS-HHHHHH"
    "HTHHHHHTTTTSEEEEEEE-GGGHHHHHHHGGG----EEEEEE-GGGHHHHHHHHHTS-HHHHHTEEEEESTT--"
)
REF_1A8O = "------TTS-HHHHHHHHHHHHHTTT--HHHHHHHHHTHHHHTS-HHHHHHHHTT-TT--HHHHHHHT--"
REF_2EQQ = "--SS---STTEEE-TT--EEESS--S--"


@pytest.mark.parametrize("name, ref", [("2RBG", REF_2RBG), ("1A8O", REF_1A8O), ("2EQQ", REF_2EQQ)])
def test_dssp_matches_reference(name, ref):
    assert pk.assign_dssp(pk.load_example(name)) == ref


def test_dssp_agrees_with_author_annotation(capsid):
    """The depositors' HELIX records and our DSSP helices should mostly overlap."""
    t = pk.residue_table(capsid, sasa=False)
    author = np.zeros(len(t), dtype=bool)
    for c1, r1, _, r2 in capsid.header["helices"]:
        author |= (t.chain == c1).to_numpy() & t.resseq.between(r1, r2).to_numpy()
    ours = t.ss3.to_numpy() == "H"
    assert (author == ours).mean() > 0.85


def test_hbond_energy_of_ideal_helix_is_negative(capsid):
    bb = extract_backbone(capsid)
    e = hbond_energy_matrix(bb)
    ss = pk.assign_dssp(bb)
    # in an alpha-helix, N-H(i+4) donates to C=O(i)
    i = ss.index("HHHHHHHH")
    assert e[i + 4, i] < -1.0


def test_three_state_and_segments():
    assert to_three_state("HGIEBTS-") == "HHHEECCC"
    assert ss_segments("HHH--EE") == [("H", 0, 3), ("-", 3, 5), ("E", 5, 7)]


def test_tiny_inputs_do_not_crash():
    s = pk.Structure.from_atoms(["N", "CA", "C", "O"], ["ALA"] * 4, ["A"] * 4, [1] * 4,
                                np.eye(4, 3))  # fmt: skip
    assert pk.assign_dssp(s) == "-"
