"""Regenerate the figures used in the README: python scripts/make_figures.py"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import protkit as pk  # noqa: E402
from protkit.colors import CATEGORICAL  # noqa: E402
from protkit.plotting import (  # noqa: E402
    plot_contact_map,
    plot_per_residue,
    plot_ramachandran,
    plot_ss_track,
)

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "figure.dpi": 110})

dimer = pk.load_example("2RBG")
chain_a = dimer.select(chain="A")
table = pk.residue_table(chain_a)
ss = "".join(table.ss)

# 1. Ramachandran + contact map side by side
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
plot_ramachandran(table.phi, table.psi, axes[0], resnames=table.resname,
                  title="Ramachandran plot, 2RBG chain A")  # fmt: skip
plot_contact_map(pk.residue_distance_matrix(chain_a), axes[1], cutoff=8, ss=ss,
                 title="CA distance / contact map")  # fmt: skip
fig.tight_layout()
fig.savefig(OUT / "rama_contacts.png", bbox_inches="tight")

# 2. Secondary structure + flexibility
fig, axes = plt.subplots(2, 1, figsize=(11, 4.2), height_ratios=[1, 2.4], sharex=True)
plot_ss_track(ss, axes[0], title="DSSP secondary structure, 2RBG chain A")
plot_per_residue(table.bfactor, axes[1], ylabel="CA B-factor (Å²)", ss=ss,
                 title="Flexibility (B-factor) with helices / strands shaded")  # fmt: skip
axes[0].set_xlabel("")
fig.tight_layout()
fig.savefig(OUT / "ss_bfactor.png", bbox_inches="tight")

# 3. NMR ensemble: superpose every model onto the first and plot the spread
models = pk.read_models(pk.example_path("2EQQ"))
ref = models[0].ca().coords
fitted = [pk.superpose(m.ca().coords, ref)[0] for m in models]
mean = np.mean(fitted, axis=0)
rmsf = np.sqrt(np.mean([np.sum((x - mean) ** 2, axis=1) for x in fitted], axis=0))
ss_nmr = pk.assign_dssp(models[0])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), width_ratios=[1.2, 1])
plot_per_residue(rmsf, axes[0], ylabel="RMSF (Å)", ss=ss_nmr,
                 title="2EQQ NMR ensemble: per-residue fluctuation")  # fmt: skip
for x in fitted:
    axes[1].plot(x[:, 0], x[:, 1], color=CATEGORICAL[0], alpha=0.25, lw=1)
axes[1].plot(mean[:, 0], mean[:, 1], color=CATEGORICAL[1], lw=2.5, label="mean structure")
axes[1].set(title="20 models after Kabsch superposition (CA trace, x–y)", xlabel="x (Å)",
            ylabel="y (Å)", aspect="equal")  # fmt: skip
axes[1].legend(frameon=False, fontsize=8)
for side in ("top", "right"):
    axes[1].spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "nmr_ensemble.png", bbox_inches="tight")
print("figures written to", OUT)
