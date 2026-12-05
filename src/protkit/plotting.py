"""Static matplotlib figures (for notebooks, papers and the README).

matplotlib is an optional dependency: ``pip install -e ".[plot]"``.
"""

from __future__ import annotations

import numpy as np

from .backbone import RAMA_REGIONS, ramachandran_region
from .colors import CATEGORICAL, SEQUENTIAL_BLUE, SS_COLORS
from .secondary import SS_CODES, ss_segments

_RAMA_COLORS = {"alpha_R": CATEGORICAL[0], "beta": CATEGORICAL[1], "alpha_L": CATEGORICAL[2],
                "other": "#7a7a7a"}  # fmt: skip

# Boxes drawn behind the Ramachandran plot: (phi0, phi1, psi0, psi1) per region.
RAMA_BOXES = {
    "alpha_R": [(-160, -20, -120, 50)],
    "beta": [(-180, -45, 90, 180), (-180, -45, -180, -150)],
    "alpha_L": [(20, 120, -20, 100)],
}


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors="#555555")


def plot_ramachandran(phi, psi, ax=None, *, resnames=None, title="Ramachandran plot"):
    """Scatter of (phi, psi) with the coarse allowed regions shaded behind."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ax = ax or plt.subplots(figsize=(5.2, 5))[1]
    for region, boxes in RAMA_BOXES.items():
        for p0, p1, s0, s1 in boxes:
            ax.add_patch(Rectangle((p0, s0), p1 - p0, s1 - s0, color=_RAMA_COLORS[region],
                                   alpha=0.10, lw=0, zorder=0))  # fmt: skip
    phi, psi = np.asarray(phi, float), np.asarray(psi, float)
    ok = ~(np.isnan(phi) | np.isnan(psi))
    reg = ramachandran_region(phi, psi)
    gly = np.zeros(len(phi), bool) if resnames is None else np.asarray(resnames) == "GLY"
    for region in ("alpha_R", "beta", "alpha_L", "other"):
        m = ok & (reg == region) & ~gly
        ax.scatter(
            phi[m],
            psi[m],
            s=22,
            color=_RAMA_COLORS[region],
            edgecolor="white",
            linewidth=0.6,
            label=f"{RAMA_REGIONS[region]} ({m.sum()})",
            zorder=2,
        )
    if gly.any():
        m = ok & gly
        ax.scatter(
            phi[m],
            psi[m],
            s=26,
            marker="^",
            facecolor="none",
            edgecolor="#333333",
            linewidth=0.9,
            label=f"glycine ({m.sum()})",
            zorder=3,
        )
    ax.set(xlim=(-180, 180), ylim=(-180, 180), xlabel="φ (degrees)", ylabel="ψ (degrees)",
           title=title, aspect="equal")  # fmt: skip
    ax.set_xticks(range(-180, 181, 90))
    ax.set_yticks(range(-180, 181, 90))
    ax.axhline(0, color="#dddddd", lw=0.8, zorder=1)
    ax.axvline(0, color="#dddddd", lw=0.8, zorder=1)
    ax.legend(fontsize=7.5, loc="lower right", frameon=False)
    _style(ax)
    return ax


def plot_contact_map(dist, ax=None, *, cutoff=8.0, ss=None, title="Contact map"):
    """Distance matrix as a heatmap, with contacts under ``cutoff`` marked below the diagonal."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ax = ax or plt.subplots(figsize=(5.5, 5))[1]
    cmap = LinearSegmentedColormap.from_list("blues_r", SEQUENTIAL_BLUE[::-1])
    d = np.asarray(dist, float)
    im = ax.imshow(np.clip(d, 0, 30), cmap=cmap, origin="lower", interpolation="nearest")
    i, j = np.nonzero(np.triu(d < cutoff, k=1))
    ax.scatter(j, i, s=1.5, color="#ec4647", marker="s", lw=0,
               label=f"contacts < {cutoff:g} Å (lower right)")  # fmt: skip
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="distance (Å, capped at 30)")
    ax.set(xlabel="residue index", ylabel="residue index", title=title)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False, markerscale=4)
    if ss:
        _ss_strip(ax, ss, len(d))
    _style(ax)
    return ax


def _ss_strip(ax, ss, n):
    from matplotlib.patches import Rectangle

    for code, a, b in ss_segments(ss):
        if code in "HGIE":
            ax.add_patch(
                Rectangle(
                    (a - 0.5, -0.04 * n),
                    b - a,
                    0.025 * n,
                    color=SS_COLORS[code],
                    lw=0,
                    clip_on=False,
                )
            )
    ax.set_ylim(-0.05 * n, n)


def plot_ss_track(ss: str, ax=None, *, labels=None, title="Secondary structure"):
    """A one-row strip: helices as wide bars, strands as arrows, coil as a thin line."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrow, Rectangle

    ax = ax or plt.subplots(figsize=(10, 1.3))[1]
    n = len(ss)
    ax.plot([0, n], [0, 0], color="#b5b5b5", lw=1.5, zorder=0)
    seen = set()
    for code, a, b in ss_segments(ss):
        lab = SS_CODES[code] if code not in seen else None
        if code in "HGI":
            ax.add_patch(Rectangle((a, -0.3), b - a, 0.6, color=SS_COLORS[code], lw=0, label=lab))
        elif code == "E":
            ax.add_patch(FancyArrow(a, 0, max(b - a, 1), 0, width=0.4, head_width=0.75,
                                    head_length=min(1.5, b - a), length_includes_head=True,
                                    color=SS_COLORS["E"], lw=0, label=lab))  # fmt: skip
        else:
            continue
        seen.add(code)
    ax.set(xlim=(0, n), ylim=(-1, 1), yticks=[], xlabel="residue index", title=title)
    ax.legend(fontsize=7.5, ncol=4, loc="upper right", frameon=False, bbox_to_anchor=(1, 1.6))
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    return ax


def plot_per_residue(values, ax=None, *, ylabel="", title="", ss=None, color=CATEGORICAL[0]):
    """Line plot of a per-residue quantity (B-factor, RMSD, SASA...)."""
    import matplotlib.pyplot as plt

    ax = ax or plt.subplots(figsize=(10, 2.8))[1]
    v = np.asarray(values, float)
    ax.plot(np.arange(len(v)), v, color=color, lw=2)
    ax.set(xlabel="residue index", ylabel=ylabel, title=title, xlim=(0, len(v) - 1))
    ax.grid(axis="y", color="#eeeeee")
    if ss:
        lo, hi = np.nanmin(v), np.nanmax(v)
        for code, a, b in ss_segments(ss):
            if code in "HE":
                ax.axvspan(a - 0.5, b - 0.5, color=SS_COLORS[code], alpha=0.12, lw=0)
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    _style(ax)
    return ax
