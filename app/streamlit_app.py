"""Protein structure explorer: an interactive front end for protkit.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import gzip
import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import protkit as pk
from protkit.analysis import KYTE_DOOLITTLE
from protkit.backbone import RAMA_REGIONS
from protkit.colors import CATEGORICAL_DARK as PAL
from protkit.colors import SS_COLORS_DARK as SS_COLORS
from protkit.contacts import interface_residues
from protkit.secondary import SS_CODES, ss_segments
from protkit.viewer import COLOR_SCHEMES, view_html

st.set_page_config(page_title="Protein Structure Explorer", page_icon="🧬", layout="wide",
                   initial_sidebar_state="collapsed")  # fmt: skip

# ---------------------------------------------------------------------- look & feel
PANEL = "#111a2c"  # cards and plot areas
GRID = "#1f2a40"
TEXT = "#e2e8f0"
MUTED = "#8b9ab3"
ACCENT = "#2dd4bf"

st.markdown(
    f"""
<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{ display: none; }}
.block-container {{ padding-top: 1.6rem; max-width: 1400px; }}
.hero {{
  border-radius: 18px; padding: 26px 32px 22px; margin-bottom: 18px;
  background:
    radial-gradient(circle at 88% 20%, rgba(45,212,191,.28), transparent 42%),
    radial-gradient(circle at 70% 120%, rgba(152,135,239,.30), transparent 45%),
    linear-gradient(135deg, #0f1b33 0%, #13233f 55%, #101a30 100%);
  border: 1px solid #22304b;
}}
.hero .kicker {{ font-family: 'JetBrains Mono', monospace; color: {ACCENT};
  letter-spacing: .18em; font-size: 12px; text-transform: uppercase; }}
.hero h1 {{ font-size: 2.3rem; margin: 4px 0 2px; padding: 0; color: #f8fafc; }}
.hero p {{ color: {MUTED}; margin: 0; font-size: 15px; }}
.entry {{ display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap;
  margin: 6px 0 14px; }}
.entry .pdbid {{ font-family: 'JetBrains Mono', monospace; font-size: 2rem; font-weight: 700;
  color: {ACCENT}; }}
.entry .title {{ color: {TEXT}; font-size: 15px; }}
.entry .badge {{ font-family: 'JetBrains Mono', monospace; font-size: 11px; padding: 3px 9px;
  border-radius: 99px; border: 1px solid #2b3a58; color: {MUTED}; text-transform: uppercase; }}
.stats {{ display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 12px;
  margin-bottom: 16px; }}
.stat {{ background: {PANEL}; border: 1px solid #1e2a42; border-radius: 14px; padding: 12px 16px;
  border-top: 3px solid var(--c); }}
.stat .k {{ font-size: 11px; text-transform: uppercase; letter-spacing: .1em; color: {MUTED}; }}
.stat .v {{ font-family: 'JetBrains Mono', monospace; font-size: 1.55rem; color: #f8fafc;
  margin-top: 2px; white-space: nowrap; }}
.stat .u {{ font-size: .85rem; color: {MUTED}; margin-left: 4px; }}
.card {{ background: {PANEL}; border: 1px solid #1e2a42; border-radius: 14px;
  padding: 14px 18px; margin-bottom: 12px; }}
.card h4 {{ margin: 0 0 8px; padding: 0; font-size: 12px; letter-spacing: .1em;
  text-transform: uppercase; color: {MUTED}; }}
.seq {{ font-family: 'JetBrains Mono', monospace; font-size: 14px; line-height: 1.95;
  word-break: break-all; color: {TEXT}; }}
.seq span {{ border-radius: 3px; padding: 1px 0; }}
.chips {{ display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 13px; color: {MUTED}; }}
.chip {{ display: inline-block; width: 11px; height: 11px; border-radius: 3px;
  margin-right: 5px; vertical-align: -1px; }}
.bar {{ display: flex; height: 14px; border-radius: 7px; overflow: hidden; gap: 2px;
  margin: 6px 0 8px; }}
.note {{ color: {MUTED}; font-size: 14px; line-height: 1.55; }}
.note b {{ color: {TEXT}; }}
</style>
""",
    unsafe_allow_html=True,
)


def style_fig(fig: go.Figure, height: int = 380, title: str = "", **kw) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=44 if title else 14, b=10),
        title=dict(text=title, font=dict(size=14, color=TEXT), x=0.01),
        paper_bgcolor=PANEL, plot_bgcolor=PANEL, font=dict(color="#cbd5e1", size=12),
        hoverlabel=dict(bgcolor="#1b2740", bordercolor="#2b3a58", font_color=TEXT),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )  # fmt: skip
    fig.update_layout(**kw)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="#2b3a58", showgrid=False)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="#2b3a58", showgrid=True)
    return fig


def add_ss_shading(fig: go.Figure, ss: str) -> None:
    for code, a, b in ss_segments(ss):
        if code in "HE":
            fig.add_vrect(x0=a - 0.5, x1=b - 0.5, fillcolor=SS_COLORS[code], opacity=0.08,
                          line_width=0, layer="below")  # fmt: skip


def chips(codes: str = "HGIEBTS-") -> str:
    items = "".join(
        f'<span><span class="chip" style="background:{SS_COLORS[c]}"></span>'
        f"{html.escape(SS_CODES[c])}</span>"
        for c in codes
    )
    return f'<div class="chips">{items}</div>'


def stat(label: str, value: str, unit: str = "", color: str = ACCENT) -> str:
    return (f'<div class="stat" style="--c:{color}"><div class="k">{label}</div>'
            f'<div class="v">{value}<span class="u">{unit}</span></div></div>')  # fmt: skip


def stats(*cards: str, columns: int | None = None) -> None:
    style = f' style="grid-template-columns:repeat({columns},minmax(0,1fr))"' if columns else ""
    st.markdown(f'<div class="stats"{style}>{"".join(cards)}</div>', unsafe_allow_html=True)


def card(title: str, body: str, cls: str = "note") -> None:
    st.markdown(f'<div class="card"><h4>{title}</h4><div class="{cls}">{body}</div></div>',
                unsafe_allow_html=True)  # fmt: skip


def note(text: str) -> None:
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def viewer(structures, height: int, **kw) -> None:
    st.iframe(view_html(structures, background=PANEL, dark=True, height=height, **kw),
              height=height + 12)  # fmt: skip


RAMA_COLORS = {"alpha_R": PAL[0], "beta": PAL[1], "alpha_L": PAL[2], "other": "#7c8aa5"}
RAMA_BOXES = {
    "alpha_R": [(-160, -20, -120, 50)],
    "beta": [(-180, -45, 90, 180), (-180, -45, -180, -150)],
    "alpha_L": [(20, 120, -20, 100)],
}
HYDROPHOBIC = {"ALA", "VAL", "LEU", "ILE", "MET", "MSE", "PHE", "TRP", "CYS"}


# ---------------------------------------------------------------------- loading
@st.cache_data(show_spinner=False)
def models_from_text(text: str, fmt: str | None) -> list[pk.Structure]:
    return pk.parse_models(text, fmt)


@st.cache_data(show_spinner=False)
def example_models(name: str) -> list[pk.Structure]:
    return pk.read_models(pk.example_path(name))


@st.cache_data(show_spinner="Downloading from the RCSB PDB…")
def pdb_models(pdb_id: str) -> list[pk.Structure]:
    return pk.fetch_models(pdb_id)


def load_source(prefix: str, cols) -> tuple[list[pk.Structure] | None, str]:
    """Widgets to choose a structure: bundled example, uploaded file or PDB download."""
    source = cols[0].segmented_control("Source", ["Example", "Upload", "PDB ID"],
                                       default="Example", required=True,
                                       key=f"{prefix}_source")  # fmt: skip
    box = cols[1]
    if source == "Example":
        names = list(pk.EXAMPLES)
        wanted = st.query_params.get("example", "").upper() if prefix == "main" else ""
        name = box.selectbox(
            "Example structure", names, key=f"{prefix}_example",
            index=names.index(wanted) if wanted in names else 0,
            format_func=lambda k: f"{k} · {pk.EXAMPLES[k]}",
        )  # fmt: skip
        return example_models(name), name
    if source == "Upload":
        up = box.file_uploader("PDB or mmCIF file", key=f"{prefix}_upload",
                               type=["pdb", "cif", "ent", "mmcif", "gz"])  # fmt: skip
        if up is None:
            return None, ""
        data = up.getvalue()
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        fmt = "cif" if ".cif" in up.name.lower() or ".mmcif" in up.name.lower() else None
        try:
            return models_from_text(data.decode("utf-8", errors="replace"), fmt), up.name
        except ValueError as err:
            box.error(f"Could not read this file: {err}")
            return None, ""
    pdb_id = box.text_input("PDB ID", placeholder="e.g. 1UBQ, 4HHB, 6LU7", max_chars=4,
                            key=f"{prefix}_pdbid").strip()  # fmt: skip
    if not pdb_id:
        return None, ""
    try:
        return pdb_models(pdb_id.upper()), pdb_id.upper()
    except Exception as err:  # network errors, unknown IDs...
        box.error(f"Download failed for {pdb_id!r}: {err}")
        return None, ""


@st.cache_data(show_spinner="Analysing structure…")
def analyse(_s: pk.Structure, key: str):
    return pk.residue_table(_s), pk.summary(_s)


# ---------------------------------------------------------------------- hero + loader
st.markdown(
    '<div class="hero"><div class="kicker">protkit · structural bioinformatics</div>'
    "<h1>Protein Structure Explorer</h1>"
    "<p>Load a structure, then explore its fold, backbone geometry, contacts and surface, "
    "or superpose it on another one.</p></div>",
    unsafe_allow_html=True,
)

with st.container(border=True):
    top = st.columns([1.45, 2.3, 1.0, 1.35], vertical_alignment="bottom")
    models, source_name = load_source("main", top)
    if not models:
        st.info("Pick an example, upload a PDB/mmCIF file or type a 4-character PDB ID.")
        st.stop()
    model_idx = 0
    if len(models) > 1:
        model_idx = top[2].selectbox(
            f"Model (of {len(models)})", range(len(models)), key="model",
            format_func=lambda k: f"Model {models[k].model}",
        )  # fmt: skip
    else:
        top[2].selectbox("Model", ["single model"], disabled=True, key="model_single")
    full = models[model_idx]
    protein_chains = list(full.sequences())
    if not protein_chains:
        st.error("No amino-acid residues found in this file.")
        st.stop()
    chains = top[3].multiselect("Chains", protein_chains, default=protein_chains, key="chains")
if not chains:
    st.warning("Select at least one chain.")
    st.stop()

structure = full.select(chain=chains)
table, info = analyse(structure, f"{source_name}|{model_idx}|{''.join(chains)}")
ss = "".join(table["ss"])
frac = info["three_state_fractions"]

badges = [(info["method"] or "unknown method").lower()]
if info["resolution"]:
    badges.append(f"{info['resolution']:.2f} Å")
if len(models) > 1:
    badges.append(f"{len(models)} models")
if info["ligands"]:
    badges.append("ligands: " + ", ".join(info["ligands"][:4]))
st.markdown(
    f'<div class="entry"><span class="pdbid">{html.escape(info["id"] or source_name)}</span>'
    f'<span class="title">{html.escape(info["title"] or "")}</span>'
    + "".join(f'<span class="badge">{html.escape(b)}</span>' for b in badges)
    + "</div>",
    unsafe_allow_html=True,
)
stats(
    stat("Residues", f"{info['n_residues']}", "", PAL[0]),
    stat("Chains", f"{len(info['chains'])}", "", PAL[2]),
    stat("Mass", f"{info['mass_kda']:.1f}", "kDa", PAL[6]),
    stat("Radius of gyration", f"{info['radius_of_gyration']:.1f}", "Å", PAL[4]),
    stat("Helix", f"{frac['H'] * 100:.0f}", "%", SS_COLORS["H"]),
    stat("Strand", f"{frac['E'] * 100:.0f}", "%", SS_COLORS["E"]),
)

VIEWS = ["Overview", "3D studio", "Backbone", "Contacts", "Surface", "Compare"]
ICONS = {"Overview": "◉", "3D studio": "⬢", "Backbone": "∠", "Contacts": "▦",
         "Surface": "◌", "Compare": "⇄"}  # fmt: skip
view = st.segmented_control("View", VIEWS, default="Overview", required=True, key="view",
                            format_func=lambda v: f"{ICONS[v]}  {v}",
                            label_visibility="collapsed")  # fmt: skip

# ====================================================================== overview
if view == "Overview":
    left, right = st.columns([1.25, 1])
    with left:
        viewer(structure, 470, color="ss")
        st.markdown(chips(), unsafe_allow_html=True)
    with right:
        counts = pd.Series(list(ss)).value_counts()
        order = [c for c in "HGIEBTS-" if c in counts]
        segs = "".join(
            f'<div title="{SS_CODES[c]}: {counts[c]}" style="flex:{counts[c]};'
            f'background:{SS_COLORS[c]}"></div>'
            for c in order
        )
        top4 = sorted(order, key=lambda c: -counts[c])[:4]
        legend = " · ".join(f"{SS_CODES[c]} <b>{counts[c] / len(ss):.0%}</b>" for c in top4)
        card("Secondary structure (DSSP)", f'<div class="bar">{segs}</div>{legend}')
        for chain in chains:
            sub = table[table.chain == chain]
            cells = []
            for k, (aa, code, lab) in enumerate(zip(sub.aa, sub.ss, sub.label)):
                bg = SS_COLORS[code] + "55" if code != "-" else "transparent"
                gap = " " if (k + 1) % 10 == 0 else ""
                cells.append(f'<span title="{lab} · {SS_CODES[code]}" '
                             f'style="background:{bg}">{aa}</span>{gap}')  # fmt: skip
            card(f"Chain {chain} · {len(sub)} residues from {int(sub.resseq.iloc[0])}",
                 "".join(cells), cls="seq")  # fmt: skip
    is_nmr = "NMR" in (info["method"] or "").upper()
    label = "B-factor column" if is_nmr else "B-factor (Å²)"
    fig = go.Figure(go.Scatter(
        x=np.arange(len(table)), y=table.bfactor, mode="lines", fill="tozeroy",
        line=dict(color=ACCENT, width=2), fillcolor="rgba(45,212,191,.10)",
        customdata=table.label, hovertemplate="%{customdata}<br>%{y:.1f}<extra></extra>",
    ))  # fmt: skip
    add_ss_shading(fig, ss)
    style_fig(fig, 260, f"Flexibility along the chain: CA {label}",
              xaxis_title="residue index", yaxis_title=label)  # fmt: skip
    st.plotly_chart(fig, width="stretch")
    note("High B-factors mark mobile, less certain atoms (loops and termini). AlphaFold "
         "models store pLDDT confidence in this column instead. Shading: helices red, "
         "strands amber.")  # fmt: skip
    with st.expander("Per-residue table"):
        st.dataframe(table.drop(columns=["label"]).round(2), width="stretch", hide_index=True)
        st.download_button("Download CSV", table.to_csv(index=False).encode(),
                           f"{info['id'] or 'structure'}_residues.csv", "text/csv")  # fmt: skip

# ====================================================================== 3D studio
elif view == "3D studio":
    controls, stage = st.columns([1, 3.2])
    with controls:
        color = st.radio("Colour by", list(COLOR_SCHEMES), format_func=COLOR_SCHEMES.get)
        style = st.segmented_control("Style", ["cartoon", "stick", "sphere", "line"],
                                     default="cartoon", required=True)  # fmt: skip
        ligands = st.toggle("Ligands", True)
        surface = st.toggle("Surface", False)
        highlight = st.multiselect("Highlight residues", table.label.tolist(),
                                   max_selections=20, placeholder="e.g. A:LEU42")  # fmt: skip
        legend = {
            "ss": chips(),
            "chain": "Each chain has its own colour.",
            "position": "Dark blue = N-terminus → pale blue = C-terminus.",
            "bfactor": "Dark = rigid (low B), pale = flexible (high B).",
            "hydrophobicity": "Blue = hydrophilic, red = hydrophobic (Kyte–Doolittle).",
        }[color]
        note(f"{legend}<br><br>Drag to rotate · scroll to zoom · right-drag to move.")
    with stage:
        hl = [f"{lab.split(':')[0]}:{r}" for lab, r in zip(table.label, table.resseq)
              if lab in highlight]  # fmt: skip
        viewer(structure, 640, color=color, style=style, show_ligands=ligands,
               surface=surface, highlight=hl)  # fmt: skip

# ====================================================================== backbone
elif view == "Backbone":
    ok = table.phi.notna() & table.psi.notna()
    plot_col, text_col = st.columns([1.5, 1])
    with plot_col:
        fig = go.Figure()
        for region, boxes in RAMA_BOXES.items():
            for p0, p1, s0, s1 in boxes:
                fig.add_shape(
                    type="rect",
                    x0=p0,
                    x1=p1,
                    y0=s0,
                    y1=s1,
                    line_width=0,
                    fillcolor=RAMA_COLORS[region],
                    opacity=0.12,
                    layer="below",
                )
        hover = ("%{customdata[0]}<br>φ %{x:.0f}°, ψ %{y:.0f}°"
                 "<br>DSSP: %{customdata[1]}<extra></extra>")  # fmt: skip
        for region in ["alpha_R", "beta", "alpha_L", "other"]:
            sub = table[ok & (table.rama_region == region) & (table.resname != "GLY")]
            if len(sub):
                fig.add_trace(go.Scatter(
                    x=sub.phi, y=sub.psi, mode="markers", name=RAMA_REGIONS[region],
                    marker=dict(size=8, color=RAMA_COLORS[region],
                                line=dict(width=1, color=PANEL)),
                    customdata=np.stack([sub.label, sub.ss.map(SS_CODES)], axis=1),
                    hovertemplate=hover,
                ))  # fmt: skip
        sub = table[ok & (table.resname == "GLY")]
        if len(sub):
            fig.add_trace(go.Scatter(
                x=sub.phi, y=sub.psi, mode="markers", name="glycine (any region)",
                marker=dict(size=10, symbol="triangle-up-open", color="#f8fafc",
                            line=dict(width=1.5)),
                customdata=np.stack([sub.label, sub.ss.map(SS_CODES)], axis=1),
                hovertemplate=hover,
            ))  # fmt: skip
        style_fig(fig, 600, "Ramachandran plot",
                  xaxis=dict(range=[-180, 180], dtick=60, title="φ (degrees)",
                             zeroline=True, constrain="domain"),
                  yaxis=dict(range=[-180, 180], dtick=60, title="ψ (degrees)",
                             zeroline=True, scaleanchor="x"),
                  legend=dict(orientation="h", y=-0.12))  # fmt: skip
        st.plotly_chart(fig, width="stretch")
    with text_col:
        counts = table[ok].rama_region.value_counts()
        rows = "".join(
            f'<div style="display:flex;justify-content:space-between;padding:4px 0">'
            f'<span><span class="chip" style="background:{RAMA_COLORS[r]}"></span>'
            f"{RAMA_REGIONS[r]}</span><b>{n} · {n / ok.sum():.0%}</b></div>"
            for r, n in counts.items()
        )
        card("Residues per region", rows)
        card("How to read it",
             "Each dot is one residue. <b>φ</b> and <b>ψ</b> are the backbone's two rotations "
             "around each alpha carbon. Steric clashes forbid most combinations, so residues "
             "gather in a few regions: <b>αR</b> (right-handed helices, φ≈−60°, ψ≈−45°), "
             "<b>β</b> (extended strands, φ≈−120°, ψ≈+130°) and the rare <b>αL</b>. Glycine "
             "has no side chain and can go almost anywhere (open triangles).")  # fmt: skip
        outliers = table[ok & (table.rama_region == "other") & (table.resname != "GLY")]
        cis = pk.cis_peptides(structure)
        card("Worth a look",
             f"<b>Outside common regions:</b> {', '.join(outliers.label) or 'none'}<br>"
             f"<b>Cis peptide bonds (ω≈0°):</b> {', '.join(cis) or 'none'}")  # fmt: skip

# ====================================================================== contacts
elif view == "Contacts":
    c1, c2, c3 = st.columns(3)
    mode = c1.selectbox("Distance between", ["CA", "CB", "min"], format_func={
        "CA": "alpha carbons (CA)", "CB": "beta carbons (CB)",
        "min": "closest heavy atoms"}.get)  # fmt: skip
    cutoff = c2.slider("Contact cutoff (Å)", 3.0, 15.0, 8.0 if mode != "min" else 4.5, 0.5)
    min_sep = c3.slider("Ignore neighbours closer in sequence than", 0, 12, 3)
    if len(table) > 2500:
        st.warning("Large structure: the map is shown for the first 2500 residues.")
    dist = pk.residue_distance_matrix(structure, mode)[:2500, :2500]
    idx = np.arange(len(dist))
    cmap = (dist < cutoff) & (np.abs(idx[:, None] - idx[None, :]) >= min_sep)
    lab = table.label.to_numpy()[: len(dist)].astype(str)
    hover = np.char.add(np.char.add(lab[:, None], " ↔ "), lab[None, :])
    fig = go.Figure(go.Heatmap(
        z=np.where(np.triu(np.ones_like(cmap), 1), np.nan, np.clip(dist, 0, 30)),
        colorscale=[[0, "#cce3fd"], [0.25, "#6aabf1"], [0.6, "#1757ac"], [1, "#0d1730"]],
        zmin=0, zmax=30, customdata=np.dstack([hover, np.round(dist, 1)]),
        hovertemplate="%{customdata[0]}<br>%{customdata[1]} Å<extra></extra>",
        colorbar=dict(title="Å", outlinewidth=0),
    ))  # fmt: skip
    ci, cj = np.nonzero(np.triu(cmap, 1))
    fig.add_trace(go.Scattergl(
        x=cj, y=ci, mode="markers", marker=dict(size=3, color=ACCENT, symbol="square"),
        name=f"contact < {cutoff:g} Å", hoverinfo="skip",
    ))  # fmt: skip
    style_fig(fig, 640, "Distances (upper left) · contacts (lower right)",
              xaxis=dict(title="residue index", showgrid=False, constrain="domain"),
              yaxis=dict(title="residue index", showgrid=False, scaleanchor="x"),
              legend=dict(orientation="h", y=1.04, x=0.62))  # fmt: skip
    m1, m2 = st.columns([3, 1])
    m1.plotly_chart(fig, width="stretch")
    with m2:
        rco = pk.relative_contact_order(cmap, max(min_sep, 1))
        stats(
            stat("Contacts", f"{int(np.triu(cmap, 1).sum())}", "", ACCENT),
            stat("Relative contact order", f"{rco:.3f}", "", PAL[6]),
            columns=1,
        )
        card("Patterns",
             "A band <b>along the diagonal</b> is a helix (residue i touches i+3 and i+4). "
             "Lines <b>perpendicular</b> to it are antiparallel β-sheets, lines "
             "<b>parallel</b> to it are parallel sheets. Higher contact order tends to mean "
             "slower folding.")  # fmt: skip
    if len(chains) > 1:
        for k, a in enumerate(chains):
            for b in chains[k + 1 :]:
                ra, rb = interface_residues(structure, a, b)
                if ra:
                    card(f"Interface {a}–{b} · {len(ra)} + {len(rb)} residues within 5 Å",
                         ", ".join(ra + rb), cls="seq")  # fmt: skip

# ====================================================================== surface
elif view == "Surface":
    threshold = st.slider("Call a residue buried below this relative SASA", 0.05, 0.5, 0.2,
                          0.05, format="%.2f")  # fmt: skip
    rel = table.rel_sasa.to_numpy()
    buried = rel < threshold
    hyd = table.resname.isin(HYDROPHOBIC).to_numpy()
    stats(stat("Total SASA", f"{table.sasa.sum():,.0f}", "Å²", ACCENT),
          stat("Buried residues", f"{buried.mean() * 100:.0f}", "%", PAL[0]),
          stat("Exposed hydrophobic", f"{int((hyd & ~buried).sum())}", "residues", PAL[1]),
          columns=3)  # fmt: skip
    fig = go.Figure()
    for name, m, colr in (("exposed", ~buried, PAL[1]), ("buried", buried, PAL[0])):
        fig.add_trace(go.Bar(
            x=np.flatnonzero(m), y=rel[m] * 100, name=name, marker_color=colr,
            customdata=np.stack([table.label[m], table.sasa[m].round(0)], axis=1),
            hovertemplate="%{customdata[0]}<br>%{y:.0f}% exposed (%{customdata[1]} Å²)"
                          "<extra></extra>",
        ))  # fmt: skip
    fig.add_hline(y=threshold * 100, line_dash="dot", line_color=MUTED)
    style_fig(fig, 330, "Relative solvent accessibility per residue",
              xaxis_title="residue index", yaxis_title="% of maximum SASA", bargap=0.15,
              legend=dict(orientation="h", y=1.12, x=0.75))  # fmt: skip
    st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns([1.4, 1])
    by_aa = table.groupby("aa").rel_sasa.mean().reindex(list(KYTE_DOOLITTLE)).dropna()
    fig = go.Figure(go.Scatter(
        x=[KYTE_DOOLITTLE[a] for a in by_aa.index], y=by_aa.values * 100, mode="markers+text",
        text=by_aa.index, textposition="top center", textfont=dict(color=TEXT),
        marker=dict(size=11, color=ACCENT, line=dict(width=1, color=PANEL)),
        hovertemplate="%{text}: hydropathy %{x}, mean exposure %{y:.0f}%<extra></extra>",
    ))  # fmt: skip
    style_fig(fig, 340, "Hydrophobic amino acids hide in the core",
              xaxis_title="Kyte–Doolittle hydropathy (→ more hydrophobic)",
              yaxis_title="mean % exposed")  # fmt: skip
    c1.plotly_chart(fig, width="stretch")
    with c2:
        viewer(structure, 328, color="hydrophobicity", surface=True, show_ligands=False)
    note("Solvent-accessible surface area by the Shrake–Rupley algorithm (1.4 Å water probe), "
         "divided by each amino acid's maximum. Hydrophobic residues on the surface often "
         "mark binding sites or protein–protein interfaces. Right: the protein coloured from "
         "blue (hydrophilic) to red (hydrophobic) under its surface.")  # fmt: skip

# ====================================================================== compare
else:
    options = []
    if len(models) > 1:
        options.append("Ensemble models")
    if len(protein_chains) > 1:
        options.append("Two chains")
    options.append("Another structure")
    what = st.segmented_control("Compare", options, default=options[0], required=True,
                                key="compare_mode")  # fmt: skip
    mobile = target = None
    match = "sequence"
    if what == "Ensemble models":
        note("NMR gives an <b>ensemble</b> of models that all fit the data. Their spread "
             "shows which parts of the protein are well defined.")  # fmt: skip
        ca_models = [m.select(chain=chains).ca().coords for m in models]
        fitted = [pk.superpose(x, ca_models[0])[0] for x in ca_models]
        mean = np.mean(fitted, axis=0)
        fitted = [pk.superpose(x, mean)[0] for x in fitted]
        mean = np.mean(fitted, axis=0)
        rmsf = np.sqrt(np.mean([np.sum((x - mean) ** 2, axis=1) for x in fitted], axis=0))
        n = len(fitted)
        mat = np.array([[pk.superpose(fitted[i], fitted[j])[1] for j in range(n)]
                        for i in range(n)])  # fmt: skip
        c1, c2 = st.columns(2)
        fig = go.Figure(go.Scatter(
            x=np.arange(len(rmsf)), y=rmsf, mode="lines", fill="tozeroy",
            line=dict(color=ACCENT, width=2), fillcolor="rgba(45,212,191,.10)",
            customdata=table.label, hovertemplate="%{customdata}: %{y:.2f} Å<extra></extra>",
        ))  # fmt: skip
        add_ss_shading(fig, ss)
        style_fig(fig, 380, "Per-residue fluctuation (RMSF) across models",
                  xaxis_title="residue index", yaxis_title="RMSF (Å)")  # fmt: skip
        c1.plotly_chart(fig, width="stretch")
        names = [f"{m.model}" for m in models]
        fig = go.Figure(go.Heatmap(
            z=mat, x=names, y=names, colorscale=[[0, "#0d1730"], [1, "#9dc8f7"]],
            colorbar=dict(title="Å", outlinewidth=0),
            hovertemplate="model %{x} vs %{y}: %{z:.2f} Å<extra></extra>",
        ))  # fmt: skip
        style_fig(fig, 380, "Pairwise CA RMSD between models", xaxis_title="model",
                  yaxis=dict(title="model", scaleanchor="x"))  # fmt: skip
        c2.plotly_chart(fig, width="stretch")
        c1, c2 = st.columns(2)
        i = c1.selectbox("Superpose model", range(n), 1 % n,
                         format_func=lambda k: f"Model {models[k].model}")  # fmt: skip
        j = c2.selectbox("onto model", range(n), 0,
                         format_func=lambda k: f"Model {models[k].model}")  # fmt: skip
        mobile, target = models[i].select(chain=chains), models[j].select(chain=chains)
        match = "numbering"
    elif what == "Two chains":
        c1, c2 = st.columns(2)
        a = c1.selectbox("Superpose chain", protein_chains, 1)
        b = c2.selectbox("onto chain", protein_chains, 0)
        mobile, target = full.select(chain=a), full.select(chain=b)
    else:
        cols = st.columns([1.45, 2.3, 1.6], vertical_alignment="bottom")
        other_models, other_name = load_source("cmp", cols)
        if other_models:
            other = other_models[0]
            pick = cols[2].selectbox(f"Chain of {other_name}", list(other.sequences()))
            mobile, target = other.select(chain=pick), structure
    if mobile is not None:
        try:
            res = pk.compare(mobile, target, match=match)
        except ValueError as err:
            st.error(str(err))
            st.stop()
        stats(stat("CA RMSD", f"{res.rmsd:.2f}", "Å", PAL[1]),
              stat("Core RMSD", f"{res.core_rmsd:.2f}", f"Å · {res.n_core} res", PAL[0]),
              stat("TM-score", f"{res.tm_score:.3f}", "", ACCENT),
              stat("Aligned", f"{res.n_aligned}", "residues", PAL[6]),
              stat("Identity", f"{res.alignment.identity * 100:.0f}", "%", PAL[4]),
              columns=5)  # fmt: skip
        c1, c2 = st.columns([1, 1])
        with c1:
            viewer([target, res.fitted], 440, fixed_colors=[PAL[0], PAL[1]],
                   show_ligands=False)  # fmt: skip
            st.markdown(f'<div class="chips"><span><span class="chip" style="background:'
                        f'{PAL[0]}"></span>target</span><span><span class="chip" style="'
                        f'background:{PAL[1]}"></span>superposed</span></div>',
                        unsafe_allow_html=True)  # fmt: skip
        with c2:
            fig = go.Figure(go.Scatter(
                x=np.arange(res.n_aligned), y=res.per_residue, mode="lines",
                line=dict(color=PAL[1], width=2),
                customdata=np.stack([res.labels_mobile, res.labels_target], axis=1),
                hovertemplate="%{customdata[0]} ↔ %{customdata[1]}<br>%{y:.2f} Å"
                              "<extra></extra>",
            ))  # fmt: skip
            style_fig(fig, 440, "Distance between matched CA atoms after fitting",
                      xaxis_title="aligned position", yaxis_title="deviation (Å)")  # fmt: skip
            st.plotly_chart(fig, width="stretch")
        note("TM-score above 0.5 usually means the same fold; below 0.2 is what unrelated "
             "proteins give. Core RMSD ignores pairs more than twice the RMSD apart, such as "
             "floppy loops and tails.")  # fmt: skip
        with st.expander("Sequence alignment"):
            st.code(res.alignment.pretty(), language=None)
        st.download_button("Download superposed structure (PDB)",
                           pk.to_pdb_string(res.fitted).encode(), "superposed.pdb")  # fmt: skip
