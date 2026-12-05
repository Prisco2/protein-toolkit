"""Colour schemes shared by the 3D viewer and the plots, so both always agree."""

from __future__ import annotations

import numpy as np

# Categorical slots, in a fixed order (colour-vision-deficiency checked as adjacent pairs).
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
               "#ec4647"]  # fmt: skip

# DSSP classes. Helices are warm, strands yellow, the rest recede.
SS_COLORS = {
    "H": "#ec4647",  # α-helix
    "G": "#ee7fac",  # 3₁₀-helix
    "I": "#6a4ce2",  # π-helix
    "E": "#f2a600",  # strand
    "B": "#f47230",  # bridge
    "T": "#00b894",  # turn
    "S": "#84b9f3",  # bend
    "-": "#b5b5b5",  # coil
}

# The same hues stepped for dark backgrounds (used by the app's dark theme).
CATEGORICAL_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23",
                    "#9887ef", "#eb6263"]  # fmt: skip
SS_COLORS_DARK = {
    "H": "#eb6263",
    "G": "#e24d8b",
    "I": "#9887ef",
    "E": "#d28e05",
    "B": "#e76624",
    "T": "#00a888",
    "S": "#338ced",
    "-": "#5b6478",
}
# Light-to-dark ramp for dark backgrounds runs dark -> bright instead.
SEQUENTIAL_DARK = ["#0f4a96", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7",
                   "#cce3fd"]  # fmt: skip

SEQUENTIAL_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac",
                   "#0e3d7e"]  # fmt: skip
DIVERGING = ["#1757ac", "#519ced", "#b6d5f8", "#efefef", "#f6b8b8", "#eb6263", "#b52a2b"]

ELEMENT_COLORS = {"C": "#909090", "N": "#3050f8", "O": "#ff0d0d", "S": "#e6c619",
                  "Se": "#ffa100", "H": "#ffffff", "P": "#ff8000"}  # fmt: skip


def _hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[k : k + 2], 16) for k in (0, 2, 4)], dtype=float)


def ramp(values, stops: list[str], vmin: float | None = None, vmax: float | None = None):
    """Map numbers onto a list of colour stops (linear interpolation). NaN -> grey."""
    v = np.atleast_1d(np.asarray(values, float))
    finite = v[np.isfinite(v)]
    lo = (finite.min() if len(finite) else 0.0) if vmin is None else vmin
    hi = (finite.max() if len(finite) else 1.0) if vmax is None else vmax
    t = np.clip((v - lo) / (hi - lo if hi > lo else 1.0), 0, 1)
    rgb = np.array([_hex_to_rgb(s) for s in stops])
    pos = t * (len(stops) - 1)
    k = np.clip(np.floor(np.nan_to_num(pos)).astype(int), 0, len(stops) - 2)
    f = (np.nan_to_num(pos) - k)[:, None]
    out = rgb[k] * (1 - f) + rgb[k + 1] * f
    hexes = ["#" + "".join(f"{int(round(c)):02x}" for c in row) for row in out]
    return [h if not np.isnan(x) else "#b5b5b5" for h, x in zip(hexes, v)]


def chain_colors(chains, dark: bool = False) -> dict[str, str]:
    pal = CATEGORICAL_DARK if dark else CATEGORICAL
    return {c: pal[k % len(pal)] for k, c in enumerate(dict.fromkeys(chains))}
