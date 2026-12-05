# protkit: protein structure toolkit

[![tests](https://github.com/Prisco2/protein-toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/Prisco2/protein-toolkit/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A small, readable Python toolkit and interactive app for working with **protein 3D
structures**. It reads PDB and mmCIF files and computes the standard structural
bioinformatics analyses: backbone torsion angles and the Ramachandran plot, **DSSP**
secondary structure, contact maps, solvent-accessible surface area, and **Kabsch
superposition** with RMSD and TM-score.

Everything is implemented from scratch with numpy and scipy, so each algorithm can be read in
a few dozen lines. The test suite checks the results against established tools: DSSP agrees
with the reference implementation (via mdtraj) on 99.7–100 % of residues, backbone angles match
Biopython to 0.001°, and surface areas match Biopython's Shrake–Rupley to within 0.2 %.

![Streamlit app](docs/images/app_screenshot.png)

## Features

- **Parsing:** PDB and mmCIF (PDBx), gzip-compressed or not, multiple models (NMR ensembles),
  alternate locations, modified residues such as selenomethionine, header metadata
  (title, method, resolution, deposited helices/sheets). Download any entry by its PDB ID.
- **Geometry:** distances, angles, dihedrals (vectorised), centre of mass, radius of gyration,
  principal axes.
- **Backbone:** φ/ψ/ω and χ1 angles, chain-break detection, Ramachandran regions, cis peptides.
- **Secondary structure:** the DSSP algorithm (Kabsch & Sander 1983): H-bond energies,
  α/3₁₀/π helices, β-ladders with bulges, turns and bends.
- **Contacts:** CA, CB or closest-atom distance maps, contact maps, relative contact order,
  protein–protein interface residues.
- **Surface:** Shrake–Rupley SASA per atom and per residue, relative accessibility.
- **Comparison:** BLOSUM62 sequence alignment (Needleman–Wunsch with affine gaps), Kabsch
  superposition, RMSD, iterative core RMSD, TM-score, NMR ensemble fluctuation (RMSF).
- **Interactive app** (Streamlit + Plotly + 3Dmol.js, dark "lab" theme): 3D studio, Ramachandran plot, contact
  map, surface analysis and structure comparison, with CSV/PDB downloads.
- **Command line:** `protkit info | dssp | table | compare`.
- **Walkthrough notebook** that explains each idea step by step.

## Quick start

```bash
git clone https://github.com/Prisco2/protein-toolkit.git
cd protein-toolkit
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[app,dev]"

streamlit run app/streamlit_app.py   # interactive explorer
pytest                               # run the tests
jupyter lab examples/protein_walkthrough.ipynb
```

Three example structures ship with the package, so everything works offline:

| ID | Protein | Why it is included |
|----|---------|--------------------|
| 1A8O | HIV-1 capsid C-terminal domain | small all-α X-ray structure; also bundled as mmCIF |
| 2RBG | Hypothetical protein ST0493 (homodimer) | α/β fold, two identical chains to compare |
| 2EQQ | Growth-blocking peptide | NMR ensemble of 20 models |

## Using the library

```python
import protkit as pk

s = pk.load_example("2RBG")          # or pk.read_structure("file.pdb"), pk.fetch_models("1UBQ")[0]
print(s)                              # <Structure 2RBG model=1: 2381 atoms, 565 residues, chains=AB>
s.sequences()                         # {'A': 'YKNILTLISV...', 'B': ...}

pk.assign_dssp(s.select(chain="A"))   # '--SEEEEEE--GGGHHHHHHHHHHHHHHHT-SEEEEEEE-...'
table = pk.residue_table(s)           # pandas DataFrame: phi, psi, omega, chi1, ss, sasa, ...
pk.summary(s)                         # mass, Rg, helix/strand fractions, ligands, ...

d = pk.residue_distance_matrix(s, "CA")
cmap = pk.contact_map(s, cutoff=8.0)

res = pk.compare(s.select(chain="A"), s.select(chain="B"))
res.rmsd, res.tm_score                # (0.63, 0.978)
pk.write_pdb(res.fitted, "A_on_B.pdb")
```

Or from the terminal:

```console
$ protkit info 1A8O
$ protkit dssp 2RBG
$ protkit table my_protein.cif -o residues.csv
$ protkit compare model.pdb crystal.pdb -o model_superposed.pdb
```

## The science, briefly

### Structure files

Experimental structures are deposited in the [Protein Data Bank](https://www.rcsb.org). A
file lists every atom with its name, residue, chain and x, y, z coordinates in Ångström
(1 Å = 0.1 nm), plus the **B-factor**, which says how "smeared" the atom is in the crystal
(high = mobile or poorly defined). In AlphaFold models that column holds the pLDDT
confidence instead. The old **PDB format** uses fixed columns; **mmCIF** is the modern,
tag-based format (`_atom_site.Cartn_x ...`) that every entry is available in.

### Backbone torsion angles and the Ramachandran plot

The peptide bond is planar, so a protein's backbone conformation is set almost entirely by two
rotations per residue: **φ** (about N–CA) and **ψ** (about CA–C). A dihedral angle between
four atoms p₀…p₃ is the angle between the planes (p₀, p₁, p₂) and (p₁, p₂, p₃):

$$\phi = \operatorname{atan2}\big((\hat b_1 \times v)\cdot w,\; v \cdot w\big)$$

where $b_1 = p_2 - p_1$, and $v$, $w$ are the bonds $p_0 - p_1$ and $p_3 - p_2$ projected onto
the plane perpendicular to $b_1$. Steric clashes forbid most (φ, ψ) pairs, which is why the
**Ramachandran plot** shows clusters for right-handed α-helices (φ ≈ −60°, ψ ≈ −45°) and
β-strands (φ ≈ −120°, ψ ≈ +130°). Glycine, without a side chain, can go almost anywhere.
The third torsion, **ω**, is the peptide bond itself and is ~180° (trans) apart from rare cis
bonds, usually before proline.

![Ramachandran and contact map](docs/images/rama_contacts.png)

### Secondary structure with DSSP

DSSP does not use φ/ψ at all. It places the amide hydrogen (1 Å from N, opposite the previous
C=O) and scores each C=O···H–N pair with an electrostatic energy

$$E = 0.084 \cdot 332 \left(\frac{1}{r_{ON}} + \frac{1}{r_{CH}} - \frac{1}{r_{OH}} - \frac{1}{r_{CN}}\right)\ \text{kcal/mol},$$

calling it a hydrogen bond when $E < -0.5$. Two consecutive i → i+4 bonds make an
**α-helix** (H); i → i+3 gives a **3₁₀-helix** (G) and i → i+5 a **π-helix** (I). Pairs of
bonds between distant residues form **bridges**; runs of bridges form β-ladders, whose
residues are **strands** (E). Remaining turns are T and sharp bends S.

![Secondary structure and B-factors](docs/images/ss_bfactor.png)

### Contact maps

A contact map marks residue pairs closer than a cutoff (usually CA–CA < 8 Å). Helices appear
as a thick band along the diagonal, antiparallel sheets as lines perpendicular to it and
parallel sheets as lines parallel to it. The **relative contact order**, the mean sequence
separation of contacting residues divided by length, correlates with folding speed
(Plaxco et al. 1998).

### Solvent-accessible surface area

Roll a 1.4 Å water sphere over the protein: the surface traced by its centre is the
**solvent-accessible surface**. The Shrake–Rupley algorithm puts evenly spaced points on each
atom's sphere of radius $r_{vdW} + 1.4$ Å and counts the points not inside any neighbour's
sphere. Dividing a residue's area by its maximum (Tien et al. 2013) gives the relative SASA;
below ~20 % a residue is called buried. Hydrophobic residues are mostly buried, which the app
shows directly.

### Superposition, RMSD and TM-score

To compare two structures, residues are first paired (by a BLOSUM62 sequence alignment or by
residue number), then the **Kabsch algorithm** finds the rotation $R$ that minimises

$$\text{RMSD} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} \lVert R\,p_i + t - q_i \rVert^2}.$$

After centring both point sets, take the SVD of the covariance matrix $H = P^\top Q = U S V^\top$;
then $R = V\,\mathrm{diag}(1, 1, d)\,U^\top$ with $d = \operatorname{sign}\det(V U^\top)$, which
prevents a mirror image. RMSD is dominated by the worst-matching loops, so the toolkit also
reports a **core RMSD** (iteratively dropping outliers, like PyMOL's `align`) and the
**TM-score** (Zhang & Skolnick 2004), which lies between 0 and 1 and is above 0.5 for proteins
with the same fold.

![NMR ensemble](docs/images/nmr_ensemble.png)

## Project layout

```
src/protkit/
  structure.py   Structure class: atoms as numpy arrays, selections, sequences
  io.py          PDB / mmCIF reading and writing, PDB downloads, bundled examples
  geometry.py    distances, angles, dihedrals, radius of gyration
  backbone.py    backbone extraction, phi/psi/omega/chi1, Ramachandran regions
  secondary.py   DSSP
  contacts.py    distance and contact maps, contact order, interfaces
  sasa.py        Shrake–Rupley solvent accessibility
  superpose.py   sequence alignment, Kabsch, RMSD, TM-score, compare()
  analysis.py    per-residue table and summary
  viewer.py      3Dmol.js HTML views     plotting.py  matplotlib figures
  cli.py         command line            data/        example structures, BLOSUM62
app/streamlit_app.py      interactive explorer
examples/                 walkthrough notebook
tests/                    pytest suite (validated against Biopython and mdtraj results)
scripts/make_figures.py   regenerates the README figures
```

## Notes and limitations

- DSSP follows the published algorithm and the classic DSSP 2.x conventions; newer DSSP 4
  releases add polyproline (P) assignment, which is not included.
- The Ramachandran regions are simple rectangles for colouring and counting, not the
  validation contours used by MolProbity.
- The TM-score uses an iterative search for the best superposition, so it can be slightly
  lower than the value from the TM-score program.
- The 3D viewer loads 3Dmol.js from a CDN. For offline use, download `3Dmol-min.js` and set
  `PROTKIT_3DMOL_JS=/path/to/3Dmol-min.js`.

## References

- Kabsch W, Sander C (1983). Dictionary of protein secondary structure. *Biopolymers* 22:2577.
- Kabsch W (1976). A solution for the best rotation to relate two sets of vectors. *Acta Cryst A* 32:922.
- Shrake A, Rupley JA (1973). Environment and exposure to solvent of protein atoms. *J Mol Biol* 79:351.
- Zhang Y, Skolnick J (2004). Scoring function for automated assessment of protein structure template quality. *Proteins* 57:702.
- Plaxco KW, Simons KT, Baker D (1998). Contact order, transition state placement and the refolding rates of single domain proteins. *J Mol Biol* 277:985.
- Tien MZ et al. (2013). Maximum allowed solvent accessibilities of residues in proteins. *PLoS ONE* 8:e80635.
- Henikoff S, Henikoff JG (1992). Amino acid substitution matrices from protein blocks. *PNAS* 89:10915.

Example structures are from the RCSB Protein Data Bank (data released under CC0).

## License

MIT, see [LICENSE](LICENSE).
