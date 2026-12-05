"""Interactive protein structure explorer built on protkit.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import protkit as pk
from protkit.analysis import KYTE_DOOLITTLE
from protkit.backbone import RAMA_REGIONS
from protkit.colors import CATEGORICAL, SEQUENTIAL_BLUE, SS_COLORS
from protkit.contacts import interface_residues
from protkit.secondary import SS_CODES, ss_segments
from protkit.superpose import kabsch
from protkit.viewer import COLOR_SCHEMES, view_html

st.set_page_config(page_title="Protein structure explorer", page_icon="🧬", layout="wide")

RAMA_COLORS = {"alpha_R": CATEGORICAL[0], "beta": CATEGORICAL[1], "alpha_L": CATEGORICAL[2],
               "other": "#7a7a7a"}  # fmt: skip
RAMA_BOXES = {
    "alpha_R": [(-160, -20, -120, 50)],
    "beta": [(-180, -45, 90, 180), (-180, -45, -180, -150)],
    "alpha_L": [(20, 120, -20, 100)],
}
HYDROPHOBIC = {"ALA", "VAL", "LEU", "ILE", "MET", "MSE", "PHE", "TRP", "CYS"}


def style_fig(fig: go.Figure, height: int = 380, **kw) -> go.Figure:
    fig.update_layout(
        template="simple_white", height=height, margin=dict(l=10, r=10, t=40, b=10),
        font=dict(size=13), hoverlabel=dict(bgcolor="white"), **kw,
    )  # fmt: skip
    fig.update_xaxes(gridcolor="#eeeeee", showgrid=False)
    fig.update_yaxes(gridcolor="#eeeeee", showgrid=True)
    return fig


def add_ss_shading(fig: go.Figure, ss: str) -> None:
    for code, a, b in ss_segments(ss):
        if code in "HE":
            fig.add_vrect(x0=a - 0.5, x1=b - 0.5, fillcolor=SS_COLORS[code], opacity=0.12,
                          line_width=0, layer="below")  # fmt: skip


# ====================================================================== loading
@st.cache_data(show_spinner=False)
def models_from_text(text: str, fmt: str | None) -> list[pk.Structure]:
    return pk.parse_models(text, fmt)


@st.cache_data(show_spinner=False)
def example_models(name: str) -> list[pk.Structure]:
    return pk.read_models(pk.example_path(name))


@st.cache_data(show_spinner="Downloading from the RCSB PDB…")
def pdb_models(pdb_id: str) -> list[pk.Structure]:
    return pk.fetch_models(pdb_id)


def load_source(prefix: str, container) -> tuple[list[pk.Structure] | None, str]:
    """Widgets to choose a structure: bundled example, upload or PDB download."""
    source = container.radio(
        "Structure source", ["Example", "Upload a file", "Download from the PDB"],
        key=f"{prefix}_source", horizontal=prefix != "main",
    )  # fmt: skip
    if source == "Example":
        names = list(pk.EXAMPLES)
        wanted = st.query_params.get("example", "").upper() if prefix == "main" else ""
        name = container.selectbox(
            "Example", names, key=f"{prefix}_example",
            index=names.index(wanted) if wanted in names else 0,
            format_func=lambda k: f"{k}: {pk.EXAMPLES[k]}",
        )  # fmt: skip
        return example_models(name), name
    if source == "Upload a file":
        up = container.file_uploader(
            "PDB or mmCIF file (.pdb, .cif, .ent, optionally .gz)", key=f"{prefix}_upload",
            type=["pdb", "cif", "ent", "mmcif", "gz"],
        )  # fmt: skip
        if up is None:
            return None, ""
        data = up.getvalue()
        if data[:2] == b"\x1f\x8b":
            import gzip

            data = gzip.decompress(data)
        fmt = "cif" if ".cif" in up.name.lower() or ".mmcif" in up.name.lower() else None
        try:
            return models_from_text(data.decode("utf-8", errors="replace"), fmt), up.name
        except ValueError as err:
            container.error(f"Could not read this file: {err}")
            return None, ""
    pdb_id = container.text_input("PDB ID (e.g. 1UBQ, 4HHB, 6LU7)", key=f"{prefix}_pdbid",
                                  max_chars=4).strip()  # fmt: skip
    if not pdb_id:
        return None, ""
    try:
        return pdb_models(pdb_id.upper()), pdb_id.upper()
    except Exception as err:  # network errors, unknown IDs...
        container.error(f"Download failed for {pdb_id!r}: {err}")
        return None, ""


@st.cache_data(show_spinner="Analysing structure…")
def analyse(_s: pk.Structure, key: str):
    table = pk.residue_table(_s)
    info = pk.summary(_s)
    return table, info


# ====================================================================== sidebar
st.sidebar.title("🧬 Protein explorer")
models, source_name = load_source("main", st.sidebar)
if not models:
    st.info("Choose an example, upload a PDB/mmCIF file or type a PDB ID in the sidebar.")
    st.stop()

model_idx = 0
if len(models) > 1:
    model_idx = st.sidebar.selectbox(
        f"Model ({len(models)} in file, e.g. an NMR ensemble)", range(len(models)),
        format_func=lambda k: f"Model {models[k].model}",
    )  # fmt: skip
full = models[model_idx]
protein_chains = list(full.sequences())
if not protein_chains:
    st.error("No amino-acid residues found in this file.")
    st.stop()
chains = st.sidebar.multiselect("Chains", protein_chains, default=protein_chains)
if not chains:
    st.warning("Select at least one chain.")
    st.stop()
structure = full.select(chain=chains)
key = f"{source_name}|{model_idx}|{''.join(chains)}"
table, info = analyse(structure, key)
ss = "".join(table["ss"])

st.sidebar.markdown(
    "---\nBuilt with [protkit](https://github.com/Prisco2/protein-toolkit): parsing, "
    "DSSP, contacts, SASA and Kabsch superposition written from scratch in numpy."
)

# ====================================================================== header
st.title(f"{info['id'] or source_name}")
st.caption(" · ".join(x for x in (info["title"], (info["method"] or "").lower()) if x))
cols = st.columns(6)
cols[0].metric("Residues", info["n_residues"])
cols[1].metric("Chains", len(info["chains"]))
cols[2].metric(
    "Mass", f"{info['mass_kda']:.1f} kDa", help="From the residues present in the coordinates"
)
cols[3].metric("Radius of gyration", f"{info['radius_of_gyration']:.1f} Å")
frac = info["three_state_fractions"]
cols[4].metric(
    "Helix / strand (%)",
    f"{frac['H'] * 100:.0f} / {frac['E'] * 100:.0f}",
    help="Share of residues in helices and β-strands (DSSP)",
)
if info["resolution"]:
    cols[5].metric(
        "Resolution",
        f"{info['resolution']:.2f} Å",
        help="Smaller is sharper: below ~2 Å side chains are well resolved",
    )
else:
    cols[5].metric(
        "Method",
        "NMR" if "NMR" in (info["method"] or "") else (info["method"] or "unknown").title()[:14],
    )

tabs = st.tabs(["Overview", "3D view", "Ramachandran", "Contact map", "Surface", "Compare"])

# ====================================================================== overview
with tabs[0]:
    st.subheader("Sequence and secondary structure (DSSP)")
    chips = " ".join(
        f'<span style="background:{SS_COLORS[c]};padding:1px 7px;border-radius:4px;'
        f'color:#111">{c}</span> {html.escape(SS_CODES[c])}'
        for c in "HGIEBTS-"
    )
    st.markdown(chips, unsafe_allow_html=True)
    for chain in chains:
        sub = table[table.chain == chain]
        cells = []
        for k, (aa, code, lab) in enumerate(zip(sub.aa, sub.ss, sub.label)):
            bg = SS_COLORS[code] if code != "-" else "transparent"
            cells.append(
                f'<span title="{lab} · {SS_CODES[code]}" style="background:{bg};'
                f'padding:1px 0">{aa}</span>' + (" " if (k + 1) % 10 == 0 else "")
            )
        first = int(sub.resseq.iloc[0])
        st.markdown(
            f"**Chain {chain}** ({len(sub)} residues, starting at {first})"
            f'<div style="font-family:monospace;font-size:15px;line-height:1.9;'
            f'word-wrap:break-word">{"".join(cells)}</div>',
            unsafe_allow_html=True,
        )
    c1, c2 = st.columns([2, 1])
    with c1:
        is_nmr = "NMR" in (info["method"] or "").upper()
        label = "B-factor (Å²)" if not is_nmr else "B-factor column"
        fig = go.Figure(go.Scatter(
            x=np.arange(len(table)), y=table.bfactor, mode="lines",
            line=dict(color=CATEGORICAL[0], width=2), customdata=table.label,
            hovertemplate="%{customdata}<br>" + label + " %{y:.1f}<extra></extra>",
        ))  # fmt: skip
        add_ss_shading(fig, ss)
        style_fig(fig, 300, title=f"Flexibility: CA {label} per residue",
                  xaxis_title="residue index", yaxis_title=label)  # fmt: skip
        st.plotly_chart(fig, width="stretch")
        st.caption("High B-factors mean the atom's position is less certain (more mobile). "
                   "For AlphaFold models this column holds pLDDT confidence instead. "
                   "Shaded: helices (red) and strands (yellow).")  # fmt: skip
    with c2:
        counts = pd.Series(list(ss)).value_counts()
        order = [c for c in "HGIEBTS-" if c in counts]
        fig = go.Figure(go.Bar(
            y=[SS_CODES[c] for c in order], x=[counts[c] for c in order], orientation="h",
            marker_color=[SS_COLORS[c] for c in order],
            hovertemplate="%{y}: %{x} residues<extra></extra>",
        ))  # fmt: skip
        style_fig(fig, 300, title="Secondary-structure composition",
                  xaxis_title="residues", yaxis=dict(autorange="reversed"))  # fmt: skip
        st.plotly_chart(fig, width="stretch")
    with st.expander("Per-residue table"):
        st.dataframe(table.drop(columns=["label"]).round(2), width="stretch",
                     hide_index=True)  # fmt: skip
        st.download_button("Download CSV", table.to_csv(index=False).encode(),
                           f"{info['id'] or 'structure'}_residues.csv", "text/csv")  # fmt: skip
    if info["ligands"]:
        st.markdown(f"**Ligands / ions:** {', '.join(info['ligands'])}")

# ====================================================================== 3D
with tabs[1]:
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    color = c1.selectbox("Colour by", list(COLOR_SCHEMES), format_func=COLOR_SCHEMES.get)
    style = c2.selectbox("Style", ["cartoon", "stick", "sphere", "line"])
    ligands = c3.checkbox("Show ligands", True)
    surface = c4.checkbox("Show surface", False)
    highlight = st.multiselect("Highlight residues as sticks", table.label.tolist(),
                               max_selections=20)  # fmt: skip
    hl = [f"{lab.split(':')[0]}:{r}" for lab, r in
          zip(table.label, table.resseq) if lab in highlight]  # fmt: skip
    st.iframe(view_html(structure, color=color, style=style, show_ligands=ligands,
                              surface=surface, highlight=hl, height=560), height=575)  # fmt: skip
    if color == "ss":
        st.markdown(chips, unsafe_allow_html=True)
    elif color == "chain":
        st.caption("Each chain gets its own colour.")
    elif color == "position":
        st.caption("Light blue = N-terminus → dark blue = C-terminus.")
    elif color == "bfactor":
        st.caption("Light = low B-factor (rigid), dark blue = high B-factor (flexible).")
    else:
        st.caption("Blue = hydrophilic, red = hydrophobic (Kyte–Doolittle scale).")
    st.caption("Drag to rotate, scroll to zoom, right-drag (or ctrl-drag) to move.")

# ====================================================================== Ramachandran
with tabs[2]:
    c1, c2 = st.columns([3, 2])
    ok = table.phi.notna() & table.psi.notna()
    with c1:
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
                    opacity=0.10,
                    layer="below",
                )
        hover = (
            "%{customdata[0]}<br>φ %{x:.0f}°, ψ %{y:.0f}°<br>DSSP: %{customdata[1]}<extra></extra>"
        )
        for region in ["alpha_R", "beta", "alpha_L", "other"]:
            sub = table[ok & (table.rama_region == region) & (table.resname != "GLY")]
            if len(sub):
                fig.add_trace(go.Scatter(
                    x=sub.phi, y=sub.psi, mode="markers", name=RAMA_REGIONS[region],
                    marker=dict(size=9, color=RAMA_COLORS[region],
                                line=dict(width=1, color="white")),
                    customdata=np.stack([sub.label, sub.ss.map(SS_CODES)], axis=1),
                    hovertemplate=hover,
                ))  # fmt: skip
        sub = table[ok & (table.resname == "GLY")]
        if len(sub):
            fig.add_trace(go.Scatter(
                x=sub.phi, y=sub.psi, mode="markers", name="glycine (any region)",
                marker=dict(size=10, symbol="triangle-up-open", color="#333333",
                            line=dict(width=1.5)),
                customdata=np.stack([sub.label, sub.ss.map(SS_CODES)], axis=1),
                hovertemplate=hover,
            ))  # fmt: skip
        style_fig(fig, 560, title="Ramachandran plot (backbone φ/ψ)",
                  xaxis=dict(range=[-180, 180], dtick=60, title="φ (degrees)",
                             zeroline=True, zerolinecolor="#dddddd", constrain="domain"),
                  yaxis=dict(range=[-180, 180], dtick=60, title="ψ (degrees)",
                             zeroline=True, zerolinecolor="#dddddd", scaleanchor="x"),
                  legend=dict(orientation="h", y=-0.15))  # fmt: skip
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown(
            "Each dot is one residue. **φ** and **ψ** are the two rotations of the backbone "
            "around each alpha carbon. Steric clashes forbid most combinations, so residues "
            "cluster in a few regions: **αR** (right-handed helices, φ≈−60°, ψ≈−45°), "
            "**β** (extended strands, φ≈−120°, ψ≈+130°) and the rarer **αL**. Glycine has "
            "no side chain and can go almost anywhere (open black triangles)."
        )
        counts = table[ok].rama_region.value_counts()
        st.dataframe(
            pd.DataFrame({"region": [RAMA_REGIONS[r] for r in counts.index],
                          "residues": counts.values,
                          "share": (counts.values / ok.sum() * 100).round(1)}),
            hide_index=True, width="stretch",
        )  # fmt: skip
        outliers = table[ok & (table.rama_region == "other") & (table.resname != "GLY")]
        if len(outliers):
            st.markdown("**Non-glycine residues outside the common regions:** "
                        + ", ".join(outliers.label))  # fmt: skip
        cis = pk.cis_peptides(structure)
        st.markdown("**Cis peptide bonds (ω ≈ 0°):** " + (", ".join(cis) if cis else "none"))

# ====================================================================== contacts
with tabs[3]:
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
    labels = table.label.to_numpy()[: len(dist)]
    lab = labels.astype(str)
    hover = np.char.add(np.char.add(lab[:, None], " ↔ "), lab[None, :])
    fig = go.Figure(go.Heatmap(
        z=np.where(np.triu(np.ones_like(cmap), 1), np.nan, np.clip(dist, 0, 30)),
        colorscale=[[0, SEQUENTIAL_BLUE[-1]], [0.5, SEQUENTIAL_BLUE[3]], [1, "#f4f8fd"]],
        zmin=0, zmax=30, customdata=np.dstack([hover, np.round(dist, 1)]),
        hovertemplate="%{customdata[0]}<br>%{customdata[1]} Å<extra></extra>",
        colorbar=dict(title="Å"),
    ))  # fmt: skip
    ci, cj = np.nonzero(np.triu(cmap, 1))
    fig.add_trace(go.Scattergl(
        x=cj, y=ci, mode="markers", marker=dict(size=3, color=CATEGORICAL[7], symbol="square"),
        name=f"contact < {cutoff:g} Å", hoverinfo="skip",
    ))  # fmt: skip
    style_fig(fig, 620, title="Distances (upper left) and contacts (lower right)",
              xaxis=dict(title="residue index", showgrid=False, constrain="domain"),
              yaxis=dict(title="residue index", showgrid=False, scaleanchor="x"),
              legend=dict(orientation="h", y=1.06, x=0.6))  # fmt: skip
    c1, c2 = st.columns([3, 1])
    c1.plotly_chart(fig, width="stretch")
    n_contacts = int(np.triu(cmap, 1).sum())
    c2.metric("Contacts", n_contacts)
    c2.metric("Relative contact order", f"{pk.relative_contact_order(cmap, max(min_sep, 1)):.3f}")
    c2.markdown(
        "Lines **next to the diagonal** are helices (residues i and i+3/i+4 touch). Lines "
        "**perpendicular** to the diagonal are antiparallel β-sheets; **parallel** lines "
        "away from it are parallel sheets. Contact order is the average sequence distance "
        "between contacting residues divided by the length: higher values tend to mean "
        "slower folding."
    )
    if len(chains) > 1:
        st.subheader("Chain interfaces (heavy atoms within 5 Å)")
        for k, a in enumerate(chains):
            for b in chains[k + 1 :]:
                ra, rb = interface_residues(structure, a, b)
                if ra:
                    st.markdown(f"**{a}–{b}:** {len(ra)} + {len(rb)} residues. "
                                f"Chain {a}: {', '.join(ra)}")  # fmt: skip

# ====================================================================== surface
with tabs[4]:
    threshold = st.slider("Call a residue *buried* below this relative SASA", 0.05, 0.5, 0.2,
                          0.05, format="%.2f")  # fmt: skip
    rel = table.rel_sasa.to_numpy()
    buried = rel < threshold
    c1, c2, c3 = st.columns(3)
    c1.metric("Total SASA", f"{table.sasa.sum():,.0f} Å²")
    c2.metric("Buried residues", f"{buried.mean():.0%}")
    hyd = table.resname.isin(HYDROPHOBIC).to_numpy()
    c3.metric("Exposed hydrophobic residues", int((hyd & ~buried).sum()))
    fig = go.Figure()
    for name, m, colr in (("exposed", ~buried, CATEGORICAL[1]), ("buried", buried,
                                                                 CATEGORICAL[0])):  # fmt: skip
        fig.add_trace(go.Bar(
            x=np.flatnonzero(m), y=rel[m] * 100, name=name, marker_color=colr,
            customdata=np.stack([table.label[m], table.sasa[m].round(0)], axis=1),
            hovertemplate="%{customdata[0]}<br>%{y:.0f}% exposed (%{customdata[1]} Å²)"
                          "<extra></extra>",
        ))  # fmt: skip
    fig.add_hline(y=threshold * 100, line_dash="dot", line_color="#666666")
    add_ss_shading(fig, ss)
    style_fig(fig, 340, title="Relative solvent accessibility per residue",
              xaxis_title="residue index", yaxis_title="% of maximum SASA", bargap=0.15,
              legend=dict(orientation="h", y=1.12, x=0.7))  # fmt: skip
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "Solvent-accessible surface area (Shrake–Rupley algorithm, 1.4 Å water probe), "
        "divided by the maximum for each amino acid. Folded proteins hide hydrophobic "
        "side chains in their core; hydrophobic residues on the surface often mark binding "
        "sites or protein–protein interfaces."
    )
    by_aa = table.groupby("aa").rel_sasa.mean().reindex(list(KYTE_DOOLITTLE)).dropna()
    fig = go.Figure(go.Scatter(
        x=[KYTE_DOOLITTLE[a] for a in by_aa.index], y=by_aa.values * 100, mode="markers+text",
        text=by_aa.index, textposition="top center", marker=dict(size=10, color=CATEGORICAL[0]),
        hovertemplate="%{text}: hydropathy %{x}, mean exposure %{y:.0f}%<extra></extra>",
    ))  # fmt: skip
    style_fig(fig, 340, title="Hydrophobic amino acids are buried more often",
              xaxis_title="Kyte–Doolittle hydropathy (→ more hydrophobic)",
              yaxis_title="mean % exposed")  # fmt: skip
    st.plotly_chart(fig, width="stretch")

# ====================================================================== compare
with tabs[5]:
    options = []
    if len(models) > 1:
        options.append("Models of this ensemble")
    if len(protein_chains) > 1:
        options.append("Two chains of this structure")
    options.append("Another structure")
    what = st.radio("Compare", options, horizontal=True)
    mobile = target = None
    match = "sequence"
    if what == "Models of this ensemble":
        st.markdown("NMR gives an **ensemble** of models that all fit the data. Their spread "
                    "shows which parts of the protein are well defined.")  # fmt: skip
        ca_models = [m.select(chain=chains).ca().coords for m in models]
        ref = ca_models[0]
        fitted = []
        for x in ca_models:
            r, t = kabsch(x, ref)
            fitted.append(x @ r.T + t)
        # iterate once onto the mean structure for a fairer reference
        mean = np.mean(fitted, axis=0)
        fitted = [x @ kabsch(x, mean)[0].T + kabsch(x, mean)[1] for x in fitted]
        mean = np.mean(fitted, axis=0)
        rmsf = np.sqrt(np.mean([np.sum((x - mean) ** 2, axis=1) for x in fitted], axis=0))
        n = len(fitted)
        mat = np.array([[pk.superpose(fitted[i], fitted[j])[1] for j in range(n)]
                        for i in range(n)])  # fmt: skip
        c1, c2 = st.columns(2)
        fig = go.Figure(go.Scatter(
            x=np.arange(len(rmsf)), y=rmsf, mode="lines", line=dict(color=CATEGORICAL[0],
                                                                    width=2),
            customdata=table.label, hovertemplate="%{customdata}: %{y:.2f} Å<extra></extra>",
        ))  # fmt: skip
        add_ss_shading(fig, ss)
        style_fig(fig, 380, title="Per-residue fluctuation (RMSF) across models",
                  xaxis_title="residue index", yaxis_title="RMSF (Å)")  # fmt: skip
        c1.plotly_chart(fig, width="stretch")
        fig = go.Figure(go.Heatmap(
            z=mat, x=[f"{m.model}" for m in models], y=[f"{m.model}" for m in models],
            colorscale=[[0, "#f4f8fd"], [1, SEQUENTIAL_BLUE[-1]]], colorbar=dict(title="Å"),
            hovertemplate="model %{x} vs %{y}: %{z:.2f} Å<extra></extra>",
        ))  # fmt: skip
        style_fig(fig, 380, title="Pairwise CA RMSD between models",
                  xaxis_title="model", yaxis=dict(title="model", scaleanchor="x"))  # fmt: skip
        c2.plotly_chart(fig, width="stretch")
        c1, c2 = st.columns(2)
        i = c1.selectbox("Superpose model", range(n), 1 % n, format_func=lambda k:
                         f"Model {models[k].model}")  # fmt: skip
        j = c2.selectbox("onto model", range(n), 0, format_func=lambda k:
                         f"Model {models[k].model}")  # fmt: skip
        mobile, target = models[i].select(chain=chains), models[j].select(chain=chains)
        match = "numbering"
    elif what == "Two chains of this structure":
        c1, c2 = st.columns(2)
        a = c1.selectbox("Superpose chain", protein_chains, 1)
        b = c2.selectbox("onto chain", protein_chains, 0)
        mobile, target = full.select(chain=a), full.select(chain=b)
    else:
        other_models, other_name = load_source("cmp", st)
        if other_models:
            other = other_models[0]
            oc = list(other.sequences())
            pick = st.selectbox(f"Chain of {other_name} to superpose onto the current "
                                "structure", oc)  # fmt: skip
            mobile, target = other.select(chain=pick), structure
    if mobile is not None:
        try:
            res = pk.compare(mobile, target, match=match)
        except ValueError as err:
            st.error(str(err))
            st.stop()
        c = st.columns(5)
        c[0].metric("CA RMSD", f"{res.rmsd:.2f} Å", help="Over all aligned residues")
        c[1].metric(
            "Core RMSD",
            f"{res.core_rmsd:.2f} Å",
            help=f"After repeatedly dropping pairs more than 2× the RMSD apart "
            f"({res.n_core} residues kept)",
        )
        c[2].metric(
            "TM-score", f"{res.tm_score:.3f}", help=">0.5: same fold; <0.2: unrelated structures"
        )
        c[3].metric("Aligned residues", res.n_aligned)
        c[4].metric("Sequence identity", f"{res.alignment.identity:.0%}")
        c1, c2 = st.columns([1, 1])
        with c1:
            st.iframe(view_html([target, res.fitted], fixed_colors=[CATEGORICAL[0],
                                      CATEGORICAL[1]], show_ligands=False, height=440),
                            height=455)  # fmt: skip
            st.caption("Blue: target · orange: superposed structure")
        with c2:
            fig = go.Figure(go.Scatter(
                x=np.arange(res.n_aligned), y=res.per_residue, mode="lines",
                line=dict(color=CATEGORICAL[1], width=2),
                customdata=np.stack([res.labels_mobile, res.labels_target], axis=1),
                hovertemplate="%{customdata[0]} ↔ %{customdata[1]}<br>%{y:.2f} Å"
                              "<extra></extra>",
            ))  # fmt: skip
            style_fig(fig, 440, title="Distance between matched CA atoms after fitting",
                      xaxis_title="aligned position", yaxis_title="deviation (Å)")  # fmt: skip
            st.plotly_chart(fig, width="stretch")
        with st.expander("Sequence alignment"):
            st.code(res.alignment.pretty(), language=None)
        st.download_button("Download superposed structure (PDB)",
                           pk.to_pdb_string(res.fitted).encode(), "superposed.pdb")  # fmt: skip
