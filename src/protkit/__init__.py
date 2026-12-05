"""protkit: a small, readable toolkit for protein 3D structures.

>>> import protkit as pk
>>> s = pk.load_example("1A8O")
>>> s.sequence()[:10]
'MDIRQGPKEP'
>>> pk.assign_dssp(s)[:12]
'------TTS-HH'
"""

from .analysis import residue_table, summary
from .backbone import backbone_dihedrals, cis_peptides, extract_backbone, ramachandran_region
from .contacts import (
    contact_list,
    contact_map,
    interface_residues,
    relative_contact_order,
    residue_distance_matrix,
)
from .geometry import angle, center_of_mass, dihedral, distance, radius_of_gyration
from .io import (
    EXAMPLES,
    example_path,
    fetch_models,
    load_example,
    parse_models,
    read_models,
    read_structure,
    to_pdb_string,
    write_pdb,
)
from .sasa import residue_sasa
from .secondary import assign_dssp, to_three_state
from .structure import Structure
from .superpose import align_sequences, compare, kabsch, rmsd, superpose, tm_score

__version__ = "0.1.0"

__all__ = [
    "EXAMPLES", "Structure", "align_sequences", "angle", "assign_dssp", "backbone_dihedrals",
    "center_of_mass", "cis_peptides", "compare", "contact_list", "contact_map", "dihedral",
    "distance", "example_path", "extract_backbone", "fetch_models", "interface_residues",
    "kabsch", "load_example", "parse_models", "radius_of_gyration", "ramachandran_region",
    "read_models", "read_structure", "relative_contact_order", "residue_distance_matrix",
    "residue_sasa", "residue_table", "rmsd", "summary", "superpose", "tm_score",
    "to_pdb_string", "to_three_state", "write_pdb",
]  # fmt: skip
