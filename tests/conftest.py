import pytest

import protkit as pk


@pytest.fixture(scope="session")
def capsid():
    """1A8O: HIV-1 capsid C-terminal domain, X-ray, all-alpha, 70 residues."""
    return pk.load_example("1A8O")


@pytest.fixture(scope="session")
def dimer():
    """2RBG: alpha/beta homodimer, X-ray, two identical chains A and B."""
    return pk.load_example("2RBG")


@pytest.fixture(scope="session")
def nmr_models():
    """2EQQ: 20-model NMR ensemble of a 28-residue peptide."""
    return pk.read_models(pk.example_path("2EQQ"))
