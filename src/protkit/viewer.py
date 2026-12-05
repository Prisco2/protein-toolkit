"""Interactive 3D views with 3Dmol.js (runs in any browser, notebook or Streamlit app).

The functions here only build an HTML string; nothing is installed. Colours are computed in
Python (see :mod:`protkit.colors`) so the 3D view matches the 2D plots exactly, and the
cartoon follows *our* DSSP assignment because we write it into the file as HELIX/SHEET
records.
"""

from __future__ import annotations

import html
import json
import os
import uuid
from pathlib import Path

import numpy as np

from .colors import (
    DIVERGING,
    SEQUENTIAL_BLUE,
    SEQUENTIAL_DARK,
    SS_COLORS,
    SS_COLORS_DARK,
    chain_colors,
    ramp,
)
from .io import to_pdb_string
from .secondary import assign_dssp, ss_segments
from .structure import THREE_TO_ONE, Structure

THREEDMOL_URL = "https://cdn.jsdelivr.net/npm/3dmol@2.5.5/build/3Dmol-min.js"

COLOR_SCHEMES = {
    "ss": "Secondary structure (DSSP)",
    "chain": "Chain",
    "position": "Position along the chain (N → C)",
    "bfactor": "B-factor / pLDDT",
    "hydrophobicity": "Hydrophobicity (Kyte–Doolittle)",
}


def _js(obj) -> str:
    """JSON that is safe to embed inside a <script> tag (no "</script>" can sneak in)."""
    return json.dumps(obj).replace("<", "\\u003c").replace(">", "\\u003e")


def ss_records(structure: Structure, ss: str | None = None) -> str:
    """HELIX / SHEET lines describing a DSSP assignment, so viewers draw the same cartoon."""
    from .backbone import extract_backbone

    bb = extract_backbone(structure)
    ss = ss if ss is not None else assign_dssp(bb)
    lines = []
    k = 0
    for code, a, b in ss_segments(ss):
        if code not in "HGIE" or b - a < 2 or bb.chain[a] != bb.chain[b - 1]:
            continue
        k += 1
        c = (bb.chain[a] or " ")[:1]
        r1, n1, r2, n2 = bb.resname[a], bb.resseq[a], bb.resname[b - 1], bb.resseq[b - 1]
        if code == "E":
            lines.append(f"SHEET  {k:>3} S{k:<2} 1 {r1:>3} {c}{n1:>4}  {r2:>3} {c}{n2:>4}  0")
        else:
            klass = {"H": 1, "G": 5, "I": 3}[code]
            lines.append(
                f"HELIX  {k:>3} {k:>3} {r1:>3} {c} {n1:>4}  {r2:>3} {c} {n2:>4} {klass:>2}"
            )
    return "\n".join(lines)


def residue_colors(
    structure: Structure, scheme: str = "ss", ss: str | None = None, dark: bool = False
) -> dict:
    """``{"chain:resseq": "#rrggbb"}`` for every amino-acid residue.

    ``dark=True`` uses colour steps that stay readable on a dark background.
    """
    ss_pal = SS_COLORS_DARK if dark else SS_COLORS
    seq_pal = SEQUENTIAL_DARK if dark else SEQUENTIAL_BLUE
    from .analysis import KYTE_DOOLITTLE
    from .backbone import extract_backbone

    bb = extract_backbone(structure)
    keys = [f"{c}:{r}" for c, r in zip(bb.chain, bb.resseq)]
    if scheme == "ss":
        ss = ss if ss is not None else assign_dssp(bb)
        cols = [ss_pal[c] for c in ss]
    elif scheme == "chain":
        cmap = chain_colors(bb.chain, dark)
        cols = [cmap[c] for c in bb.chain]
    elif scheme == "position":
        cols = []
        for ch in dict.fromkeys(bb.chain):
            n = int(np.sum(bb.chain == ch))
            cols += ramp(np.arange(n), seq_pal)
    elif scheme == "bfactor":
        ca = structure.ca()
        cols = ramp(ca.bfactor, seq_pal) if len(ca) == len(bb) else ["#b5b5b5"] * len(bb)
    elif scheme == "hydrophobicity":
        kd = [KYTE_DOOLITTLE.get(THREE_TO_ONE.get(r, "X"), np.nan) for r in bb.resname]
        cols = ramp(kd, DIVERGING, -4.5, 4.5)
    else:
        raise ValueError(f"unknown colour scheme {scheme!r}; options: {list(COLOR_SCHEMES)}")
    return dict(zip(keys, cols))


def view_html(
    structures: Structure | list[Structure],
    *,
    color: str = "ss",
    style: str = "cartoon",
    show_ligands: bool = True,
    show_waters: bool = False,
    surface: bool = False,
    highlight: list[str] | None = None,
    fixed_colors: list[str] | None = None,
    width: int | str = "100%",
    height: int = 480,
    background: str = "#ffffff",
    dark: bool = False,
    script_src: str = THREEDMOL_URL,
    inline_script: str | None = None,
) -> str:
    """Return an HTML snippet with an interactive 3Dmol.js view.

    Several structures (e.g. a superposition) can be shown together; ``fixed_colors`` then
    gives one flat colour per structure. ``dark=True`` picks colours for a dark
    ``background``. ``highlight`` is a list of ``"chain:resseq"`` keys
    drawn as sticks. ``style`` is "cartoon", "stick", "sphere" or "line".
    """
    models = [structures] if isinstance(structures, Structure) else list(structures)
    div = "v" + uuid.uuid4().hex[:10]
    payload = []
    for k, s in enumerate(models):
        if not show_waters:
            s = s.subset(~s.is_water())
        ss = assign_dssp(s)
        pdb = ss_records(s, ss) + "\n" + to_pdb_string(s)
        cols = {"*": fixed_colors[k]} if fixed_colors else residue_colors(s, color, ss, dark)
        payload.append({"pdb": pdb, "colors": cols})
    js_style = {
        "cartoon": "{cartoon: {colorfunc: cf, thickness: 0.4}}",
        "stick": "{stick: {colorfunc: cf, radius: 0.18}}",
        "sphere": "{sphere: {colorfunc: cf, scale: 0.9}}",
        "line": "{line: {colorfunc: cf}}",
    }[style]
    # Offline use: point PROTKIT_3DMOL_JS at a downloaded 3Dmol-min.js to embed it.
    local = os.environ.get("PROTKIT_3DMOL_JS")
    if inline_script is None and local and Path(local).is_file():
        inline_script = Path(local).read_text(encoding="utf-8")
    script_tag = (
        f"<script>{inline_script}</script>"
        if inline_script
        else f'<script src="{html.escape(script_src)}"></script>'
    )
    w = f"{width}px" if isinstance(width, int) else width
    return f"""
<div id="{div}" style="width:{w};height:{height}px;position:relative;"></div>
{script_tag}
<script>
(function() {{
  const data = {_js(payload)};
  const highlight = {_js(highlight or [])};
  const viewer = $3Dmol.createViewer(document.getElementById("{div}"),
                                     {{backgroundColor: "{background}"}});
  data.forEach(function(d, k) {{
    const m = viewer.addModel(d.pdb, "pdb");
    const cf = function(a) {{
      return d.colors["*"] || d.colors[a.chain + ":" + a.resi] || "#b5b5b5";
    }};
    m.setStyle({{hetflag: false}}, {js_style});
    if ({str(show_ligands).lower()}) {{
      m.setStyle({{hetflag: true, not: {{resn: ["HOH", "WAT", "MSE"]}}}},
                 {{stick: {{radius: 0.22, colorscheme: "greenCarbon"}}}});
      m.setStyle({{resn: "MSE"}}, {js_style});
    }}
    highlight.forEach(function(key) {{
      const parts = key.split(":");
      m.setStyle({{chain: parts[0], resi: parseInt(parts[1])}},
                 {{cartoon: {{colorfunc: cf}},
                   stick: {{radius: 0.2, colorscheme: "orangeCarbon"}}}});
    }});
  }});
  if ({str(surface).lower()}) {{
    viewer.addSurface($3Dmol.SurfaceType.SAS, {{opacity: 0.55, color: "white"}},
                      {{hetflag: false}});
  }}
  viewer.zoomTo();
  viewer.render();
}})();
</script>
"""
