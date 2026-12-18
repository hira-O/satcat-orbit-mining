"""
SATCAT Orbit Mining Dashboard (one page).
Run with:  streamlit run app.py
All CSV files exported by the notebook (section 5) must be in the "data" folder next to this file.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="SATCAT Orbit Mining", layout="wide", initial_sidebar_state="collapsed")

# ---------------------------------------------------------------------------
# Colours: one fixed colour per category, used by every chart
# ---------------------------------------------------------------------------
NAVY, BROWN, ORANGE, PINK = "#2454D6", "#0F8B8D", "#F2762E", "#8B5CF6"   # blue, teal, orange, violet
INK, GREY, LINE, CANVAS = "#0F172A", "#64748B", "#E2E8F0", "#F5F7FB"
MUTED = "#CBD5E1"
TYPE_NAMES = {"PAY": "Payload", "DEB": "Debris", "R/B": "Rocket body", "UNK": "Unknown"}
TYPE_COLORS = {"Payload": NAVY, "Debris": ORANGE, "Rocket body": BROWN, "Unknown": PINK}
OWNER_NAMES = {"US": "United States", "CIS": "Russia / USSR", "PRC": "China"}
OWNER_COLORS = {"United States": NAVY, "Russia / USSR": ORANGE, "China": BROWN, "Other owners": PINK}
REGIME_NAMES = {"LEO": "Low (LEO)", "MEO": "Medium (MEO)", "HEO": "Elliptical (HEO)", "GEO": "Geostationary (GEO)"}
CLUSTER_SHADES = [NAVY, ORANGE, BROWN, PINK, "#38BDF8", "#F59E0B", "#EC4899", "#22C55E"]

pio.templates["dash"] = go.layout.Template(layout=dict(
    font=dict(family="IBM Plex Sans, Segoe UI, sans-serif", size=12, color=INK),
    paper_bgcolor="white", plot_bgcolor="white", colorway=[NAVY, ORANGE, BROWN, PINK],
    xaxis=dict(gridcolor="#EEF2F7", linecolor=LINE, zeroline=False, automargin=True, title_font_size=12),
    yaxis=dict(gridcolor="#EEF2F7", linecolor=LINE, zeroline=False, automargin=True, title_font_size=12),
    legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title_text="", font_size=11),
    hoverlabel=dict(bgcolor="white", bordercolor=LINE, font=dict(color=INK)),
    margin=dict(l=8, r=12, t=28, b=8)))
pio.templates.default = "dash"

# ---------------------------------------------------------------------------
# Page style: plain dashboard, no sidebar, IBM Plex Sans
# ---------------------------------------------------------------------------
CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, input, button, label {{font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif !important;}}
.stApp {{background: {CANVAS};}}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stHeader"] {{display: none;}}
.block-container {{padding: 0 2rem 2rem 2rem; max-width: 1500px;}}

/* Title bar */
.topbar {{background: linear-gradient(90deg, #172554 0%, {NAVY} 100%); color: #fff; margin: 0 -2rem 18px -2rem; padding: 16px 2rem;
    display: flex; justify-content: space-between; align-items: flex-end;}}
.topbar h1 {{font-size: 22px; font-weight: 600; margin: 0; color: #fff; padding: 0;}}
.topbar p {{margin: 2px 0 0 0; font-size: 13px; color: #C7D7FE;}}
.topbar .src {{font-size: 12px; color: #C7D7FE; text-align: right;}}

/* Cards (bordered containers) */
[data-testid="stVerticalBlockBorderWrapper"] {{background: white; border: 1px solid {LINE} !important;
    border-radius: 10px !important; box-shadow: 0 1px 2px rgba(15,23,42,.04);}}
.card-title {{font-size: 14px; font-weight: 600; color: {INK}; margin: 0;}}
.card-sub {{font-size: 12px; color: {GREY}; margin: 0 0 4px 0;}}
.section {{font-size: 12px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: {NAVY};
    margin: 18px 0 6px 0; border-bottom: 1px solid {LINE}; padding-bottom: 4px;}}

/* KPI tiles */
.kpis {{display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; margin: 12px 0 4px 0;}}
.kpi {{background: white; border: 1px solid {LINE}; border-radius: 10px; padding: 10px 14px; border-left: 4px solid var(--c);}}
.kpi .lbl {{font-size: 11.5px; color: {GREY}; font-weight: 500;}}
.kpi .val {{font-size: 24px; font-weight: 600; font-variant-numeric: tabular-nums; color: {INK}; line-height: 1.35;}}
.kpi .sub {{font-size: 11.5px; color: {GREY};}}

/* Page heading + short written summary, like the opening of an analyst's report */
.page-title {{font-size: 20px !important; font-weight: 600; color: {INK}; margin: 18px 0 0 0 !important; line-height: 1.3;}}
.page-desc {{font-size: 13px !important; color: {GREY}; margin: 0 0 10px 0;}}
.lede {{font-size: 14px !important; color: {INK}; line-height: 1.65; max-width: 980px; margin: 0 0 14px 0;
    padding-left: 12px; border-left: 3px solid #93B4F5;}}
.lede b {{font-weight: 600; color: {NAVY};}}

/* Page navigation: plain text links under the title bar, the open page is underlined */
div[data-testid="stRadio"] div[role="radiogroup"] {{gap: 28px; border-bottom: 1px solid {LINE}; width: 100%;
    margin: -6px 0 14px 0;}}
div[data-testid="stRadio"] label[data-testid="stRadioOption"] {{padding: 8px 0 9px 0; margin: 0 0 -1px 0;
    border-bottom: 2px solid transparent; cursor: pointer;}}
div[data-testid="stRadio"] label[data-testid="stRadioOption"] > div > div:first-child {{display: none;}}
div[data-testid="stRadio"] label[data-testid="stRadioOption"] p {{font-size: 14px !important; color: {GREY};
    text-transform: none !important; letter-spacing: 0 !important; font-weight: 500;}}
div[data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] {{border-bottom-color: {ORANGE};}}
div[data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] p {{color: {NAVY}; font-weight: 600;}}

/* Plain-English patterns */
.pattern {{display: flex; gap: 12px; padding: 9px 0; border-bottom: 1px solid #EEF2F7;}}
.pattern:last-child {{border-bottom: none;}}
.pattern .pct {{font-size: 19px; font-weight: 600; font-variant-numeric: tabular-nums; color: {NAVY}; min-width: 58px;}}
.pattern .txt {{font-size: 13.5px; color: {INK}; line-height: 1.45;}}
.pattern .meta {{font-size: 11.5px; color: {GREY};}}

/* Cart chips */
.chip {{display: inline-block; background: #EFF4FF; color: {NAVY}; border: 1px solid #C7D7FE; border-radius: 999px;
    padding: 3px 12px; margin: 2px 6px 2px 0; font-size: 13px; font-weight: 500;}}
.chip.rec {{background: #FFF4EC; color: #B4501A; border-color: #FBD3B8;}}

/* Slicer labels */
[data-testid="stWidgetLabel"] p {{font-size: 11.5px !important; font-weight: 600; color: {GREY};
    text-transform: uppercase; letter-spacing: .05em;}}
.stMultiSelect [data-baseweb="tag"] {{background: {NAVY} !important;}}
"""
TAG = "style"
st.markdown(f"<{TAG}>{CSS}</{TAG}>", unsafe_allow_html=True)


def page_intro(title, desc, lines):
    """Page heading plus a short written summary of the current selection (sentences built from the data)."""
    st.markdown(f"<p class='page-title'>{title}</p><p class='page-desc'>{desc}</p>"
                f"<p class='lede'>{' '.join(lines)}</p>", unsafe_allow_html=True)


def card_head(title, sub=""):
    st.markdown(f"<p class='card-title'>{title}</p><p class='card-sub'>{sub}</p>", unsafe_allow_html=True)


def show(fig, height=320):
    fig.update_layout(height=height, legend_title_text="")
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False, "displayModeBar": False})


# ---------------------------------------------------------------------------
# Data: every file comes from the notebook's export cell
# ---------------------------------------------------------------------------
DATA = Path(__file__).parent / "data"


@st.cache_data
def load(name):
    return pd.read_csv(DATA / name)


@st.cache_data
def load_all():
    sat = load("satcat_clean.csv")
    sat["TYPE"] = sat["OBJECT_TYPE"].map(TYPE_NAMES)
    sat["OWNER_GROUP"] = sat["OWNER"].map(OWNER_NAMES).fillna("Other owners")
    sat["REGIME"] = sat["ORBIT_REGIME"].map(REGIME_NAMES)
    sat["STATUS"] = np.where(sat["IS_DECAYED"] == 1, "Decayed", "In orbit")

    # leo_clusters.csv has the same rows, in the same order, as the in-orbit LEO objects of satcat_clean
    leo_rows = sat[(sat["ORBIT_REGIME"] == "LEO") & (sat["IS_DECAYED"] == 0)].reset_index(drop=True)
    leo = load("leo_clusters.csv")
    leo = leo.assign(LAUNCH_YEAR=leo_rows["LAUNCH_YEAR"].values, TYPE=leo_rows["TYPE"].values,
                     OWNER_GROUP=leo_rows["OWNER_GROUP"].values)

    # t-SNE points are leo.sample(6000, random_state=42) in the notebook: rebuild their row numbers
    tsne = load("tsne_points.csv")
    idx = leo_rows.sample(len(tsne), random_state=42).index
    tsne = tsne.assign(LAUNCH_YEAR=leo.loc[idx, "LAUNCH_YEAR"].values, TYPE=leo.loc[idx, "TYPE"].values,
                       OWNER_GROUP=leo.loc[idx, "OWNER_GROUP"].values)
    # UMAP was run on the same 6,000 objects, in the same order
    umap_pts = load("umap_points.csv")
    umap_pts = umap_pts.assign(LAUNCH_YEAR=leo.loc[idx, "LAUNCH_YEAR"].values, TYPE=leo.loc[idx, "TYPE"].values,
                               OWNER_GROUP=leo.loc[idx, "OWNER_GROUP"].values)

    # PCA of 5 features (same as notebook section 4.0), kept for every object
    P = pd.DataFrame({"Perigee (log)": np.log10(sat["PERIGEE"].clip(lower=1)),
                      "Apogee (log)": np.log10(sat["APOGEE"].clip(lower=1)),
                      "Inclination": sat["INCLINATION"],
                      "Size RCS (log)": np.log10(sat["RCS"].clip(lower=0.001)),
                      "Launch year": sat["LAUNCH_YEAR"]})
    Z = StandardScaler().fit_transform(P)
    pca = PCA(n_components=2).fit(Z)
    pts = pca.transform(Z)
    sat["PC1"], sat["PC2"] = pts[:, 0], pts[:, 1]
    return sat, leo, tsne, umap_pts, pca.explained_variance_ratio_


sat, leo, tsne, umap_pts, pca_var = load_all()
rules = load("association_rules.csv")
speed = load("apriori_vs_fpgrowth.csv")
summary = load("dbscan_cluster_summary.csv")
grid = load("eps_grid_search.csv")
rcs = load("rcs_imputation.csv")
cluster_cmp = load("clustering_comparison.csv")
reach = load("optics_reachability.csv")
rec_rules = load("recommender_rules.csv")

# Our names for the biggest DBSCAN shells (from altitude, tilt and owner); the algorithm itself only gives numbers
SHELL_NAMES = [(462, 53, "Starlink 53°"), (483, 43, "Starlink 43°"), (474, 70, "Starlink 70°"), (1200, 88, "OneWeb"),
               (630, 52, "Kuiper"), (680, 98, "Sun-synchronous band"), (727, 74, "Soviet debris cloud")]
SHELL_COLORS = {"Starlink 53°": NAVY, "Starlink 43°": "#38BDF8", "Starlink 70°": "#6366F1", "OneWeb": BROWN,
                "Kuiper": PINK, "Sun-synchronous band": ORANGE, "Soviet debris cloud": "#E11D48",
                "Other clusters": "#A3B1C6", "Noise": "#E2E8F0"}
NAMED_CLUSTER = {}
for row in summary.sort_values("objects", ascending=False).itertuples():
    for a, i, name in SHELL_NAMES:
        if abs(row.altitude_km - a) <= 40 and abs(row.inclination - i) <= 2.5 and name not in NAMED_CLUSTER.values():
            NAMED_CLUSTER[row.CLUSTER] = name


def cluster_label(c):
    return "Noise" if c == -1 else NAMED_CLUSTER.get(c, "Other clusters")

# ---------------------------------------------------------------------------
# Title bar
# ---------------------------------------------------------------------------
st.markdown(f"""<div class='topbar'><div><h1>SATCAT Orbit Mining Dashboard</h1>
<p>Association rules, clustering and recommendations on {len(sat):,} catalogued space objects</p></div>
<div class='src'>Data: CelesTrak SATCAT<br>Results exported from the project notebook</div></div>""",
            unsafe_allow_html=True)

# Pages: plain text navigation under the title bar
PAGES = ["Catalogue", "Association rules", "Orbital shells", "t-SNE & UMAP", "Recommendations", "Cart recommender"]
page = st.radio("Page", PAGES, horizontal=True, label_visibility="collapsed", key="page")

# ---------------------------------------------------------------------------
# Slicers: they filter every KPI and every chart in the "Catalogue" and "Clusters" sections
# ---------------------------------------------------------------------------
y_min, y_max = int(sat["LAUNCH_YEAR"].min()), int(sat["LAUNCH_YEAR"].max())
if page in ("Cart recommender", "Recommendations"):
    # These pages always use the whole catalogue, so the slicers are hidden there
    years, owners, types, regimes, status = (y_min, y_max), [], [], [], "All"
else:
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.5, 1.2, 1.2, 1.2, 0.9])
        years = c1.slider("Launch year", y_min, y_max, (y_min, y_max))
        owners = c2.multiselect("Owner", list(OWNER_COLORS), placeholder="All owners")
        types = c3.multiselect("Object type", list(TYPE_COLORS), placeholder="All types")
        regimes = c4.multiselect("Orbit regime", list(REGIME_NAMES.values()), placeholder="All regimes")
        status = c5.selectbox("Status", ["All", "In orbit", "Decayed"])


def apply(df, use_regime=True, use_status=True):
    """Keep only the rows that match the slicers (an empty slicer means 'all')."""
    m = df["LAUNCH_YEAR"].between(*years)
    if owners:
        m &= df["OWNER_GROUP"].isin(owners)
    if types:
        m &= df["TYPE"].isin(types)
    if use_regime and regimes:
        m &= df["REGIME"].isin(regimes)
    if use_status and status != "All":
        m &= df["STATUS"] == status
    return df[m]


sel = apply(sat)
# Clusters only contain in-orbit LEO objects, so the regime/status slicers decide whether they appear at all
leo_visible = (not regimes or "Low (LEO)" in regimes) and status != "Decayed"
leo_sel = apply(leo, use_regime=False, use_status=False) if leo_visible else leo.iloc[0:0]
tsne_sel = apply(tsne, use_regime=False, use_status=False) if leo_visible else tsne.iloc[0:0]
umap_sel = apply(umap_pts, use_regime=False, use_status=False) if leo_visible else umap_pts.iloc[0:0]

if sel.empty:
    st.warning("No objects match these slicers. Widen the year range or clear a slicer.")
    st.stop()

# ---------------------------------------------------------------------------
# KPI tiles
# ---------------------------------------------------------------------------
n = len(sel)
in_orbit = (sel["IS_DECAYED"] == 0).sum()
debris = (sel["OBJECT_TYPE"] == "DEB").mean()
n_clusters = leo_sel.loc[leo_sel["CLUSTER"] != -1, "CLUSTER"].nunique()
# Shown only on the first page, so the other pages start straight with their own charts
if page == PAGES[0]:
    share = n / len(sat)
    kpis = [
        ("Objects in selection", f"{n:,}", f"{share:.1%} of the catalogue" if share < 0.995 else "the whole catalogue", NAVY),
        ("Still in orbit", f"{in_orbit / n:.0%}", f"{in_orbit:,} objects", NAVY),
        ("Debris share", f"{debris:.0%}", "fragments of broken objects", ORANGE),
        ("Median perigee", f"{sel['PERIGEE'].median():,.0f} km", "lowest point of the orbit", BROWN),
        ("DBSCAN shells", f"{n_clusters}" if len(leo_sel) else "LEO only",
         f"{len(leo_sel):,} in-orbit LEO objects" if len(leo_sel) else "no in-orbit LEO objects selected", PINK),
        ("Association rules", f"{len(rules)}", "support 5%, confidence 80%, lift > 1.2", BROWN),
    ]
    st.markdown("<div class='kpis'>" + "".join(
        f"<div class='kpi' style='--c:{c}'><div class='lbl'>{l}</div><div class='val'>{v}</div><div class='sub'>{s}</div></div>"
        for l, v, s, c in kpis) + "</div>", unsafe_allow_html=True)

# ===========================================================================
# 1. CATALOGUE
# ===========================================================================
if page == "Catalogue":
    TITLE, DESC = "What is up there", "How the catalogue grew, and who put the objects there"
    top_owner = sel["OWNER_GROUP"].value_counts()
    peak = sel["LAUNCH_YEAR"].value_counts()
    page_intro(TITLE, DESC, [
        f"<b>{top_owner.index[0]}</b> owns <b>{top_owner.iloc[0] / n:.0%}</b> of the objects in this selection.",
        f"The busiest launch year is <b>{peak.index[0]}</b> with <b>{peak.iloc[0]:,}</b> objects"
        + (" - most of them pieces of a single destroyed satellite." if (sel.loc[sel['LAUNCH_YEAR'] == peak.index[0], 'OBJECT_TYPE'] == 'DEB').mean() > 0.7 else "."),
        f"<b>{(sel['IS_DECAYED'] == 1).mean():.0%}</b> of these objects have already fallen back to Earth.",
    ])
    col1, col2 = st.columns([1.7, 1])
    with col1, st.container(border=True):
        card_head("Objects launched per year", "Stacked by object type")
        per_year = sel.groupby(["LAUNCH_YEAR", "TYPE"]).size().reset_index(name="Objects")
        fig = px.bar(per_year, x="LAUNCH_YEAR", y="Objects", color="TYPE", color_discrete_map=TYPE_COLORS,
                     category_orders={"TYPE": list(TYPE_COLORS)}, labels={"LAUNCH_YEAR": "", "TYPE": ""})
        fig.update_layout(bargap=0.15)
        # Mark the events behind the biggest spikes (only if they are in the selection)
        events = [(1999, "Fengyun-1C: Chinese satellite<br>destroyed in a 2007 missile test"),
                  (1993, "Cosmos 2251: 2009 collision<br>with Iridium 33"),
                  (1982, "Cosmos 1408: Russian<br>missile test, 2021"),
                  (2019, "Starlink launches begin")]
        totals = per_year.groupby("LAUNCH_YEAR")["Objects"].sum()
        for year, label in events:
            shift = {1993: -25, 1982: -55}.get(year, 0)
            if year in totals.index and totals[year] >= 0.25 * totals.max():
                fig.add_annotation(x=year, y=totals[year], text=label, showarrow=True, arrowhead=0, ax=shift, ay=-34,
                                   font=dict(size=10.5, color=INK), align="center", arrowcolor=GREY,
                                   bgcolor="rgba(255,255,255,0.85)")
        fig.update_layout(margin=dict(t=60))
        show(fig, 320)
    with col2, st.container(border=True):
        card_head("Who owns the objects", "Share of the selection by owner and type")
        own = sel.groupby(["OWNER_GROUP", "TYPE"]).size().reset_index(name="Objects")
        fig = px.bar(own, y="OWNER_GROUP", x="Objects", color="TYPE", orientation="h",
                     color_discrete_map=TYPE_COLORS, category_orders={"TYPE": list(TYPE_COLORS),
                                                                      "OWNER_GROUP": list(OWNER_COLORS)},
                     labels={"OWNER_GROUP": "", "TYPE": ""})
        tot = own.groupby("OWNER_GROUP")["Objects"].sum()
        for g_, v_ in tot.items():
            fig.add_annotation(x=v_, y=g_, text=f"<b>{v_:,}</b>", showarrow=False, xanchor="left", xshift=6,
                               font=dict(size=11, color=INK))
        fig.update_xaxes(range=[0, tot.max() * 1.18], title="Objects")
        show(fig, 300)

    col1, col2, col3 = st.columns(3)
    with col1, st.container(border=True):
        card_head("Decay rate by orbit regime", "% of objects that have already fallen back")
        reg = (sel.groupby("REGIME")["IS_DECAYED"].mean() * 100).reindex(list(REGIME_NAMES.values())).dropna()
        reg_colors = {"Low (LEO)": ORANGE, "Medium (MEO)": PINK, "Elliptical (HEO)": BROWN, "Geostationary (GEO)": NAVY}
        fig = go.Figure(go.Bar(x=reg.values, y=reg.index, orientation="h", marker_color=[reg_colors[r_] for r_ in reg.index],
                               text=[f"{v:.0f}%" for v in reg.values], textposition="outside", cliponaxis=False))
        fig.add_annotation(x=98, y=1, xref="x", yref="paper", text="Air drag pulls<br>low orbits down", showarrow=False,
                           xanchor="right", yanchor="top", align="right", font=dict(size=11, color=GREY))
        fig.update_layout(xaxis_title="% decayed", yaxis=dict(autorange="reversed"), xaxis_range=[0, 100])
        show(fig, 260)
    with col2, st.container(border=True):
        card_head("Missing sizes (RCS): which fill method?", "Error on 20% of known sizes hidden on purpose")
        r = rcs.sort_values("MAE")
        fig = go.Figure(go.Bar(x=r["MAE"], y=r["Method"], orientation="h", text=r["MAE"].round(2),
                               textposition="outside", cliponaxis=False,
                               marker_color=[BROWN if i == 0 else MUTED for i in range(len(r))]))
        fig.add_annotation(x=r["MAE"].iloc[0], y=r["Method"].iloc[0], text="chosen: lowest error", showarrow=False,
                           xanchor="left", xshift=42, font=dict(size=11, color=BROWN))
        fig.update_layout(xaxis_title="Mean absolute error (m²), lower is better", yaxis=dict(autorange="reversed"),
                          xaxis_range=[0, r["MAE"].max() * 1.25])
        show(fig, 260)
    with col3, st.container(border=True):
        card_head("PCA map of the selection", f"5 features → 2 axes ({pca_var.sum():.0%} of the variation kept)")
        pts = sel.sample(min(len(sel), 5000), random_state=1)
        fig = px.scatter(pts, x="PC1", y="PC2", color="STATUS", hover_name="OBJECT_NAME", opacity=0.55,
                         color_discrete_map={"In orbit": NAVY, "Decayed": ORANGE},
                         labels={"PC1": "PC1: orbit height →", "PC2": "PC2: size and launch year →"})
        fig.update_traces(marker_size=4)
        fig.add_annotation(x=0.02, y=0.02, xref="paper", yref="paper", text="low orbits = mostly decayed",
                           showarrow=False, xanchor="left", font=dict(size=11, color=ORANGE))
        show(fig, 260)

# ===========================================================================
# 3b. CART RECOMMENDER (market basket on association rules)
# ===========================================================================
GROUPS = {
    "Owner": ["US", "CIS", "PRC", "OTHER"],
    "Type": ["PAY", "DEB", "R/B", "UNK"],
    "Status": ["IN_ORBIT", "DECAYED"],
    "Orbit": ["LEO", "MEO", "GEO", "HEO"],
    "Size": ["SMALL", "MEDIUM", "LARGE"],
    "Decade": ["1950s", "1960s", "1970s", "1980s", "1990s", "2000s", "2010s", "2020s"],
}
ITEM_WORDS = {"Owner=US": "owned by the US", "Owner=CIS": "owned by Russia/USSR", "Owner=PRC": "owned by China",
              "Owner=OTHER": "owned by another country", "Type=PAY": "a working satellite", "Type=DEB": "debris",
              "Type=R/B": "a rocket body", "Type=UNK": "unidentified", "Status=IN_ORBIT": "still in orbit",
              "Status=DECAYED": "already fallen back", "Orbit=LEO": "in low orbit", "Orbit=MEO": "in medium orbit",
              "Orbit=GEO": "in geostationary orbit", "Orbit=HEO": "in an elliptical orbit", "Size=SMALL": "small",
              "Size=MEDIUM": "medium-sized", "Size=LARGE": "large"}
CHIP_NAMES = {"Owner=US": "US", "Owner=CIS": "Russia/USSR", "Owner=PRC": "China", "Owner=OTHER": "Other owner",
              "Type=PAY": "Payload", "Type=DEB": "Debris", "Type=R/B": "Rocket body", "Type=UNK": "Unknown type",
              "Status=IN_ORBIT": "In orbit", "Status=DECAYED": "Decayed", "Orbit=LEO": "LEO", "Orbit=MEO": "MEO",
              "Orbit=GEO": "GEO", "Orbit=HEO": "HEO", "Size=SMALL": "Small", "Size=MEDIUM": "Medium",
              "Size=LARGE": "Large"}
EXAMPLE_CARTS = {"Chinese small objects": {"Owner": "PRC", "Size": "SMALL"},
                 "US objects of the 2020s": {"Owner": "US", "Decade": "2020s"},
                 "Soviet rocket bodies": {"Owner": "CIS", "Type": "R/B"},
                 "Small objects in low orbit": {"Size": "SMALL", "Orbit": "LEO"}}


def item_words(item):
    return ITEM_WORDS.get(item, "launched in the " + item.split("=")[1] if item.startswith("Decade=") else item)


def chip(item):
    return CHIP_NAMES.get(item, item.split("=")[1])


def set_cart(values):
    for g in GROUPS:
        st.session_state["cart_" + g] = values.get(g, "Any")


def recommend(cart, top=6):
    """Rules whose left side is inside the cart; one suggestion per missing group (most specific rule first)."""
    cart = set(cart)
    groups_in_cart = {i.split("=")[0] for i in cart}
    fits = rec_rules[rec_rules["antecedents"].map(lambda a: set(a.split(", ")) <= cart)]
    fits = fits[~fits["consequent"].map(lambda c: c.split("=")[0]).isin(groups_in_cart)]
    if fits.empty:
        return fits, fits
    fits = fits.assign(n_items=fits["antecedents"].str.count(", ") + 1,
                       group=fits["consequent"].map(lambda c: c.split("=")[0]))
    best = fits.sort_values(["n_items", "confidence"], ascending=False).drop_duplicates("group")
    return best.sort_values("confidence", ascending=False).head(top), fits


if page == "Cart recommender":
    page_intro("Cart recommender", "Market-basket recommendations from association rules (Apriori)", [
        "In a shop, rules say <b>people who put bread in the cart also buy butter</b>. Here the cart holds a few known "
        "properties of a space object, and the rules suggest the properties that most often come with them. "
        f"The recommender uses <b>{len(rec_rules):,}</b> rules (support at least 0.2%, confidence at least 50%, lift above 1.1)."])
    for g in GROUPS:
        st.session_state.setdefault("cart_" + g, "Any")

    with st.container(border=True):
        card_head("Fill the cart", "Pick one value in any group, or start from an example")
        ex = st.columns(len(EXAMPLE_CARTS) + 1)
        for col_, (name, values) in zip(ex, EXAMPLE_CARTS.items()):
            col_.button(name, on_click=set_cart, args=(values,), width="stretch")
        ex[-1].button("Empty the cart", on_click=set_cart, args=({},), width="stretch")
        pick = st.columns(len(GROUPS))
        for col_, (g, values) in zip(pick, GROUPS.items()):
            col_.selectbox(g, ["Any"] + values, key="cart_" + g,
                           format_func=lambda v, g=g: "Any" if v == "Any" else chip(f"{g}={v}"))
    cart = [f"{g}={st.session_state['cart_' + g]}" for g in GROUPS if st.session_state["cart_" + g] != "Any"]

    if not cart:
        st.info("The cart is empty. Pick a value above or click an example cart.")
    else:
        basket_cols = {"Owner": sat["OWNER"].where(sat["OWNER"].isin(["US", "CIS", "PRC"]), "OTHER"),
                       "Type": sat["OBJECT_TYPE"], "Status": np.where(sat["IS_DECAYED"] == 1, "DECAYED", "IN_ORBIT"),
                       "Orbit": sat["ORBIT_REGIME"],
                       "Size": pd.Series(np.select([sat["RCS"] < 0.1, sat["RCS"] < 1.0], ["SMALL", "MEDIUM"], "LARGE"),
                                         index=sat.index),
                       "Decade": sat["LAUNCH_DECADE"]}
        m = pd.Series(True, index=sat.index)
        for item in cart:
            g, v = item.split("=")
            m &= pd.Series(basket_cols[g], index=sat.index) == v
        matches = sat[m]
        best, fits = recommend(cart)
        st.markdown("<div style='margin:6px 0 10px 0'>In the cart: " + "".join(f"<span class='chip'>{chip(i)}</span>" for i in cart)
                    + ("&nbsp;&nbsp;→&nbsp;&nbsp;Recommended: " + "".join(f"<span class='chip rec'>{chip(c)}</span>" for c in best["consequent"])
                       if len(best) else "") + "</div>", unsafe_allow_html=True)

        col1, col2 = st.columns([1.3, 1])
        with col1, st.container(border=True):
            card_head("Recommended for this cart", "Frequently found together · share = confidence of the rule")
            if best.empty:
                st.info("No rule fits this cart: the combination is too rare (under 0.2% of objects) or nothing "
                        "comes with it more often than average. Remove an item.")
            else:
                st.markdown("".join(
                    f"<div class='pattern'><div class='pct'>{r.confidence:.0%}</div><div><div class='txt'>"
                    f"of objects in this cart are <b>{item_words(r.consequent)}</b></div>"
                    f"<div class='meta'>because the cart has {', '.join(chip(a) for a in r.antecedents.split(', '))}"
                    f" · lift {r.lift:.2f} (that many times more likely than average) · rule seen in {r.support:.1%} of all objects</div>"
                    f"</div></div>" for r in best.itertuples()), unsafe_allow_html=True)
        with col2, st.container(border=True):
            card_head("Cart vs whole catalogue", "How much more likely each suggestion is in this cart")
            if len(best):
                lab_ = [chip(c) for c in best["consequent"]][::-1]
                cart_p = (best["confidence"] * 100).values[::-1]
                base_p = (best["confidence"] / best["lift"] * 100).values[::-1]
                fig = go.Figure([
                    go.Bar(y=lab_, x=base_p, orientation="h", name="All objects", marker_color=MUTED,
                           text=[f"{v:.0f}%" for v in base_p], textposition="outside", cliponaxis=False),
                    go.Bar(y=lab_, x=cart_p, orientation="h", name="Objects in this cart", marker_color=ORANGE,
                           text=[f"{v:.0f}%" for v in cart_p], textposition="outside", cliponaxis=False)])
                fig.update_layout(barmode="group", xaxis_range=[0, 115], xaxis_title="% of objects",
                                  legend=dict(traceorder="reversed"))
                show(fig, 60 + 55 * len(best))
        with col2, st.container(border=True):
            card_head("Objects in the catalogue that match the cart", f"{len(matches):,} objects "
                      f"({len(matches) / len(sat):.1%} of the catalogue)")
            if len(matches):
                show_cols = {"OBJECT_NAME": "Object", "LAUNCH_YEAR": "Launched", "OWNER": "Owner",
                             "OBJECT_TYPE": "Type", "PERIGEE": "Perigee (km)"}
                st.dataframe(matches.sample(min(len(matches), 200), random_state=1)[list(show_cols)].rename(columns=show_cols),
                             hide_index=True, width="stretch", height=200)

        if len(fits):
            with st.container(border=True):
                card_head("Every rule that fires for this cart", "Left side fully inside the cart, sorted by confidence")
                t = fits.sort_values(["confidence", "lift"], ascending=False)
                st.dataframe(pd.DataFrame({"Because the cart has": t["antecedents"].str.replace(", ", "  +  "),
                                           "Recommend": t["consequent"], "Confidence": t["confidence"] * 100,
                                           "Lift": t["lift"]}),
                             hide_index=True, width="stretch", height=260, column_config={
                                 "Confidence": st.column_config.ProgressColumn("Confidence", format="%.0f%%", min_value=0,
                                                                               max_value=100, width="small"),
                                 "Lift": st.column_config.NumberColumn("Lift", format="%.2f", width="small")})

# ===========================================================================
# 2. CLUSTERS (in-orbit LEO objects)
# ===========================================================================
if page == "Orbital shells":
    TITLE, DESC = "How orbits group", "DBSCAN, OPTICS, HDBSCAN and K-Means find the orbital shells of in-orbit LEO objects"
    if leo_sel.empty:
        page_intro(TITLE, DESC, [])
        st.info("Clusters only exist for in-orbit objects in low Earth orbit. Include LEO and 'In orbit' in the slicers to see them.")
    else:
        groups = leo_sel[leo_sel["CLUSTER"] != -1].groupby("CLUSTER").agg(
            n=("OBJECT_NAME", "size"), alt=("MEAN_ALTITUDE", "median"), inc=("INCLINATION", "median"),
            pay=("OBJECT_TYPE", lambda t: (t == "PAY").mean()))
        if len(groups):
            g = groups.sort_values("n").iloc[-1]
            page_intro(TITLE, DESC, [
                f"The biggest shell here sits at <b>{g.alt:,.0f}&nbsp;km</b> and <b>{g.inc:.0f}°</b> with <b>{int(g.n):,}</b> objects"
                f" ({g.pay:.0%} working satellites).",
                f"<b>{(groups.pay >= 0.9).sum()}</b> shells are almost all working satellites (constellations), "
                f"<b>{(groups.pay <= 0.35).sum()}</b> are mostly debris.",
                f"<b>{(leo_sel['CLUSTER'] == -1).mean():.0%}</b> of objects belong to no shell: DBSCAN marks them as noise.",
            ])
        else:
            page_intro(TITLE, DESC, [])
        col1, col2 = st.columns([1.7, 1])
        with col1, st.container(border=True):
            top_row = st.columns([3, 1.3])
            with top_row[0]:
                card_head("Clusters in altitude and inclination", "Each horizontal band is one orbital shell; grey = noise")
            method = top_row[1].selectbox("Method", ["DBSCAN", "OPTICS", "HDBSCAN", "K-Means"], label_visibility="collapsed")
            col = {"DBSCAN": "CLUSTER", "OPTICS": "OPTICS_CLUSTER", "HDBSCAN": "HDBSCAN", "K-Means": "KMEANS"}[method]
            lab = leo_sel[col]
            ids = sorted(leo[col][leo[col] != -1].unique())
            shade = {c: CLUSTER_SHADES[i % len(CLUSTER_SHADES)] for i, c in enumerate(ids)}
            fig = go.Figure()
            noise = leo_sel[lab == -1]
            fig.add_trace(go.Scattergl(x=noise["MEAN_ALTITUDE"], y=noise["INCLINATION"], mode="markers",
                                       name="Noise", marker=dict(size=3, color=MUTED),
                                       text=noise["OBJECT_NAME"], hovertemplate="%{text}<extra>noise</extra>"))
            grp = leo_sel[lab != -1]
            fig.add_trace(go.Scattergl(x=grp["MEAN_ALTITUDE"], y=grp["INCLINATION"], mode="markers", name="In a cluster",
                                       marker=dict(size=3, color=grp[col].map(shade)),
                                       text=grp["OBJECT_NAME"] + " · cluster " + grp[col].astype(str),
                                       hovertemplate="%{text}<br>%{x:.0f} km, %{y:.1f}°<extra></extra>"))
            if method == "DBSCAN" and not owners and not types:
                # Our names for the biggest shells (from altitude, tilt and owner); the algorithm only gives numbers
                for alt, inc, name in [(462, 53, "Starlink 53°"), (483, 43, "Starlink 43°"), (474, 70, "Starlink 70°"),
                                       (1200, 88, "OneWeb"), (630, 52, "Kuiper"), (680, 98, "Sun-synchronous"),
                                       (727, 74, "Soviet debris")]:
                    fig.add_annotation(x=alt, y=inc, text=name, showarrow=True, arrowhead=0, ax=45, ay=-18,
                                       font=dict(size=11, color=INK), bgcolor="rgba(255,255,255,0.8)", arrowcolor=GREY)
            n_c = lab[lab != -1].nunique()
            fig.update_layout(xaxis_title="Mean altitude (km)", yaxis_title="Inclination (°)", showlegend=False,
                              title=dict(text=f"{method}: {n_c} clusters, {(lab == -1).mean():.0%} noise in this selection",
                                         font=dict(size=12, color=GREY), x=0))
            show(fig, 400)
        with col2, st.container(border=True):
            card_head("Largest DBSCAN clusters in the selection",
                      "Constellation = 90%+ working satellites; debris cloud = 35% or less")
            big = leo_sel[leo_sel["CLUSTER"] != -1].groupby("CLUSTER").agg(
                objects=("OBJECT_NAME", "size"), alt=("MEAN_ALTITUDE", "median"), inc=("INCLINATION", "median"),
                pay=("OBJECT_TYPE", lambda t: (t == "PAY").mean())).nlargest(10, "objects").reset_index()
            big["Kind"] = np.select([big["pay"] >= 0.9, big["pay"] <= 0.35], ["Constellation", "Debris cloud"], "Mixed")
            big["Label"] = [(NAMED_CLUSTER[c] + "  " if c in NAMED_CLUSTER else "") + f"{a:,.0f} km · {i:.0f}°"
                            for c, a, i in zip(big["CLUSTER"], big["alt"], big["inc"])]
            fig = px.bar(big, x="objects", y="Label", color="Kind", orientation="h",
                         color_discrete_map={"Constellation": NAVY, "Debris cloud": ORANGE, "Mixed": MUTED},
                         text="objects", labels={"objects": "Objects", "Label": ""})
            fig.update_traces(texttemplate="%{x:,}", textposition="outside", cliponaxis=False, textfont_size=10)
            fig.update_yaxes(categoryorder="total ascending")
            fig.update_xaxes(range=[0, big["objects"].max() * 1.18])
            show(fig, 400)

        col1, col2 = st.columns([1.4, 1])
        with col1, st.container(border=True):
            card_head("OPTICS reachability plot", "Objects in OPTICS order; each valley is a cluster, colour = DBSCAN cluster")
            r = reach.assign(Shell=reach["DBSCAN"].map(cluster_label))
            fig = go.Figure()
            for name in SHELL_COLORS:
                part = r[r["Shell"] == name]
                if len(part):
                    fig.add_trace(go.Scattergl(x=part["order"], y=part["reachability"], mode="markers", name=name,
                                               marker=dict(size=2.5, color=SHELL_COLORS[name]), hoverinfo="skip"))
            fig.add_hline(y=0.05, line_dash="dash", line_color=ORANGE,
                          annotation_text="cut at eps 0.05 gives the DBSCAN result", annotation_font_size=11)
            fig.update_layout(xaxis_title="Objects in OPTICS order", yaxis_title="Reachability distance",
                              yaxis_range=[0, 0.3], legend=dict(itemsizing="constant", font_size=10))
            show(fig, 340)
        with col2, st.container(border=True):
            card_head("Choosing eps for DBSCAN: grid search", "Silhouette per setting; blank = more than 10% noise")
            heat = grid.assign(score=grid["score"].where(grid["score"] >= 0)).pivot(
                index="min_samples", columns="eps", values="score")
            fig = px.imshow(heat, text_auto=".2f", aspect="auto", color_continuous_scale=[[0, "#EFF4FF"], [0.5, "#93B4F5"], [1, NAVY]],
                            labels={"x": "eps", "y": "min_samples", "color": "Silhouette"})
            fig.update_layout(coloraxis_showscale=False)
            fig.update_xaxes(type="category")
            fig.update_yaxes(type="category")
            show(fig, 300)

        with st.container(border=True):
            card_head("Comparing the four methods", "Whole in-orbit LEO set, from the notebook. Silhouette counts only "
                      "points that got a cluster, so read it together with noise")
            st.dataframe(cluster_cmp, hide_index=True, width="stretch", column_config={
                "Noise %": st.column_config.NumberColumn(format="%.1f%%"),
                "Silhouette": st.column_config.NumberColumn(format="%.2f"),
                "ARI vs DBSCAN": st.column_config.NumberColumn(format="%.2f",
                                                               help="1 = the same clusters as DBSCAN")})
            st.caption("OPTICS cut at eps 0.05 matches DBSCAN almost exactly, so the DBSCAN result is stable. HDBSCAN needs "
                       "no eps and splits the long 98° band that DBSCAN chains together, but marks more points as noise. "
                       "K-Means scores a high silhouette because it rewards round blobs, yet it cuts the long shells "
                       "and cannot mark noise.")

# ===========================================================================
# 2b. t-SNE AND UMAP
# ===========================================================================
if page == "t-SNE & UMAP":
    page_intro("Two maps of the same objects", "t-SNE and UMAP squeeze 5 orbit features into 2 axes, coloured by DBSCAN cluster", [
        "Both maps use the same 6,000 in-orbit LEO objects and the same 5 features (mean altitude, inclination, "
        "perigee, apogee and size). If a DBSCAN cluster is a real group, its objects should form one island in both."])
    if tsne_sel.empty:
        st.info("The maps only show in-orbit objects in low Earth orbit. Include LEO and 'In orbit' in the slicers.")
    else:
        db_ids = sorted(leo["CLUSTER"][leo["CLUSTER"] != -1].unique())
        cmap = {str(c): CLUSTER_SHADES[i % len(CLUSTER_SHADES)] for i, c in enumerate(db_ids)}
        cmap["Noise"] = MUTED

        def embedding_map(points, x, y):
            """Scatter of a 2-D map (t-SNE or UMAP) coloured by DBSCAN cluster."""
            t = points.assign(Shell=points["CLUSTER"].map(cluster_label))
            fig = px.scatter(t, x=x, y=y, color="Shell", color_discrete_map=SHELL_COLORS, hover_name="OBJECT_NAME",
                             category_orders={"Shell": list(SHELL_COLORS)},
                             hover_data={"MEAN_ALTITUDE": ":.0f", "INCLINATION": ":.1f", "Shell": True})
            fig.update_traces(marker_size=4)
            fig.update_layout(legend=dict(itemsizing="constant", font_size=10),
                              xaxis=dict(showticklabels=False, title=x.replace("_", " ")),
                              yaxis=dict(showticklabels=False, title=y.replace("_", " ")))
            show(fig, 400)

        col1, col2 = st.columns(2)
        with col1, st.container(border=True):
            card_head("t-SNE check of the DBSCAN clusters",
                      "5 features squeezed to 2; keeps close neighbours, distances between islands mean nothing")
            embedding_map(tsne_sel, "TSNE_1", "TSNE_2")
        with col2, st.container(border=True):
            card_head("UMAP check of the same objects",
                      "Same 6,000 objects and 5 features; faster, and keeps more of the big picture")
            embedding_map(umap_sel, "UMAP_1", "UMAP_2")
        st.caption("Both maps keep about 99% of each object's nearest neighbours (trustworthiness: t-SNE 0.994, "
                   "UMAP 0.992). In both, one DBSCAN cluster forms one island, so two methods confirm the clusters.")

        st.markdown("""
| | t-SNE | UMAP |
|---|---|---|
| Keeps close neighbours | slightly better (0.994) | almost as good (0.992) |
| Distances between islands | no meaning | some meaning |
| Speed on large data | slow | faster |
""")

# ===========================================================================
# 3. ASSOCIATION RULES
# ===========================================================================
if page == "Association rules":
    TITLE, DESC = "What travels together", "Association rules (Apriori and FP-Growth) written as plain sentences"

    # Rules follow the Owner and Object type slicers: a rule is kept if it mentions every selected item
    item_of_owner = {"United States": "Owner=US", "Russia / USSR": "Owner=CIS", "China": "Owner=PRC",
                     "Other owners": "Owner=OTHER"}
    item_of_type = {"Payload": "Type=PAY", "Debris": "Type=DEB", "Rocket body": "Type=R/B", "Unknown": "Type=UNK"}
    wanted = [item_of_owner[o] for o in owners] + [item_of_type[t] for t in types]
    all_text = rules["antecedents"] + ", " + rules["consequents"]
    matching = rules[all_text.apply(lambda x: all(w in x for w in wanted))] if wanted else rules
    matching = matching.sort_values("lift", ascending=False)

    # Words for each basket item, so a rule reads as a sentence
    WORDS = {"Owner=US": "owned by the US", "Owner=CIS": "owned by Russia/USSR", "Owner=PRC": "owned by China",
             "Owner=OTHER": "owned by other countries", "Type=PAY": "working satellites", "Type=DEB": "debris",
             "Type=R/B": "rocket bodies", "Type=UNK": "unidentified", "Status=IN_ORBIT": "still in orbit",
             "Status=DECAYED": "already fallen back", "Orbit=LEO": "in low orbit", "Orbit=MEO": "in medium orbit",
             "Orbit=GEO": "in geostationary orbit", "Orbit=HEO": "in an elliptical orbit", "Size=SMALL": "small",
             "Size=MEDIUM": "medium-sized", "Size=LARGE": "large"}


    def words(items):
        parts = [WORDS.get(i, "launched in the " + i.split("=")[1] if i.startswith("Decade=") else i)
                 for i in items.split(", ")]
        return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


    def distinct_patterns(df, k=5):
        """Top rules by lift, skipping any rule that mostly repeats the items of one already picked."""
        picked, seen = [], []
        for r in df.itertuples():
            items = set((r.antecedents + ", " + r.consequents).split(", "))
            if all(len(items & s_) / len(items | s_) < 0.5 for s_ in seen):
                picked.append(r)
                seen.append(items)
            if len(picked) == k:
                break
        return picked


    patterns = distinct_patterns(matching)
    if patterns:
        p0 = patterns[0]
        page_intro(TITLE, DESC, [
            f"<b>{len(matching)}</b> of {len(rules)} rules match this selection; the "
            f"<b>{len(patterns)}</b> most distinct ones are listed below, so the same story is not repeated.",
            f"Strongest: objects {words(p0.antecedents)} are <b>{p0.lift:.1f}×</b> more likely than average "
            f"to be {words(p0.consequents)}.",
        ])
    else:
        page_intro(TITLE, DESC, [])

    col1, col2 = st.columns([1.25, 1])
    with col1, st.container(border=True):
        card_head("Top patterns in plain words", "Distinct rules with the highest lift · share = confidence")
        if not patterns:
            st.info("No rule mentions every selected owner and type. Clear one slicer to see patterns.")
        else:
            st.markdown("".join(
                f"<div class='pattern'><div class='pct'>{p.confidence:.0%}</div><div><div class='txt'>"
                f"of objects that are <b>{words(p.antecedents)}</b> are also <b>{words(p.consequents)}</b>.</div>"
                f"<div class='meta'>lift {p.lift:.2f} · found in {p.support:.1%} of all objects</div></div></div>"
                for p in patterns), unsafe_allow_html=True)
    with col2, st.container(border=True):
        card_head("Every matching rule", "Colour and size = lift · stars = the patterns listed on the left")
        if len(matching):
            listed = {(p.antecedents, p.consequents) for p in patterns}
            b = matching.assign(Listed=[("Listed" if (a, c) in listed else "Other rules")
                                        for a, c in zip(matching["antecedents"], matching["consequents"])],
                                Rule=matching["antecedents"] + "  →  " + matching["consequents"])
            fig = px.scatter(b, x="support", y="confidence", size="lift", color="lift", hover_name="Rule",
                             color_continuous_scale=[[0, "#BFD3FF"], [0.55, NAVY], [1, ORANGE]], size_max=11,
                             hover_data={"lift": ":.2f", "support": ":.1%", "confidence": ":.0%"},
                             labels={"support": "Support (share of all objects)", "confidence": "Confidence", "lift": "Lift"})
            fig.update_traces(marker=dict(line=dict(color="white", width=1), opacity=0.8))
            top_ = b[b["Listed"] == "Listed"]
            fig.add_trace(go.Scatter(x=top_["support"], y=top_["confidence"], mode="markers+text", name="Listed on the left",
                                     text=[str(i) for i in range(1, len(top_) + 1)], textposition="middle right",
                                     textfont=dict(size=11, color=INK), hovertext=top_["Rule"], hoverinfo="text",
                                     marker=dict(symbol="star", size=14, color=ORANGE, line=dict(color=INK, width=1))))
            fig.update_layout(coloraxis_colorbar=dict(title="Lift", thickness=10, len=0.7),
                              legend=dict(x=0, y=1.08))
            fig.update_xaxes(tickformat=".0%")
            fig.update_yaxes(tickformat=".0%")
            show(fig, 330)

    col1, col2 = st.columns([1, 1.25])
    with col1, st.container(border=True):
        card_head("Apriori vs FP-Growth run time", f"Both found identical itemsets at every support level "
                  f"({int(speed['Apriori Itemsets'].iloc[-1]):,} at 1%)")
        long = speed.melt(id_vars="Min Support", value_vars=["Apriori Time (s)", "FP-Growth Time (s)"],
                          var_name="Algorithm", value_name="Seconds")
        long["Algorithm"] = long["Algorithm"].str.replace(" Time (s)", "", regex=False)
        long["Min Support"] = (long["Min Support"] * 100).map("{:g}%".format)
        fig = px.bar(long, x="Min Support", y="Seconds", color="Algorithm", barmode="group", log_y=True,
                     color_discrete_map={"Apriori": NAVY, "FP-Growth": ORANGE},
                     text=long["Seconds"].map(lambda v: f"{v:.1f}s" if v >= 1 else f"{v:.2f}s"),
                     labels={"Min Support": "Minimum support (lower = harder search)", "Seconds": "Run time (s, log scale)"})
        fig.update_traces(textposition="outside", cliponaxis=False, textfont_size=10)
        fig.update_xaxes(type="category")
        fig.update_yaxes(dtick=1, tickformat="~g")
        show(fig, 280)
        faster = "Apriori" if speed["Apriori Time (s)"].iloc[-1] < speed["FP-Growth Time (s)"].iloc[-1] else "FP-Growth"
        st.caption(f"{faster} was faster in our run. Each basket has only 6 items, so Apriori has few candidates "
                   "to check; FP-Growth's tree pays off on much larger or denser data.")
    with col2, st.container(border=True):
        card_head("All matching rules as a table", "Sorted by lift")
        table = pd.DataFrame({"If an object has": matching["antecedents"].str.replace(", ", "  +  "),
                              "then it also has": matching["consequents"].str.replace(", ", "  +  "),
                              "Confidence": matching["confidence"] * 100, "Lift": matching["lift"]})
        st.dataframe(table, hide_index=True, width="stretch", height=330, column_config={
            "Confidence": st.column_config.ProgressColumn("Confidence", format="%.0f%%", min_value=0, max_value=100,
                                                          width="small"),
            "Lift": st.column_config.NumberColumn("Lift", format="%.2f", width="small",
                                                  help="How many times more likely than chance")})

# ===========================================================================
# 5. RECOMMENDATIONS
# ===========================================================================
if page == "Recommendations":
    up = sat[sat["IS_DECAYED"] == 0]
    own = up[up["OWNER"].isin(["US", "CIS", "PRC", "FR", "JPN", "UK"])].groupby("OWNER")["OBJECT_TYPE"].value_counts().unstack(fill_value=0)
    own["ratio"] = own["DEB"] / own["PAY"]
    own = own.sort_values("ratio", ascending=False)
    leo_up = up[up["ORBIT_REGIME"] == "LEO"]
    band_names = ["< 500 km", "500-600 km", "600-800 km", "800-1,000 km", "> 1,000 km"]
    band = (leo_up.assign(Band=pd.cut(leo_up["PERIGEE"], [0, 500, 600, 800, 1000, 2000], labels=band_names))
            .groupby("Band", observed=True)["LAUNCH_YEAR"].apply(lambda s: (s < 1990).mean() * 100))
    rb = up[up["OBJECT_TYPE"] == "R/B"]
    p20 = sat[(sat["LAUNCH_DECADE"] == "2020s") & (sat["OBJECT_TYPE"] == "PAY")]
    starlink = p20["OBJECT_NAME"].str.startswith("STARLINK").mean()
    sso, sl53 = summary.iloc[0], summary.iloc[1]
    worst = own.index[0]
    names = {"FR": "France", "PRC": "China", "CIS": "Russia/USSR", "US": "the US", "JPN": "Japan", "UK": "the UK"}
    page_intro("What should be done", "Five actions that follow from the mining results", [])
    recs = [  # (big number, action, one short fact, method it comes from)
        (f"{own['ratio'].iloc[0]:.1f}×", "Make owners clean up their debris",
         f"debris per working satellite ({names[own.index[0]]}); the US has {own.loc['US', 'ratio']:.2f}", "Association rules"),
        (f"{band.iloc[3]:.0f}%", "Put new satellites below 600 km",
         f"of objects above 800 km date from before 1990; below 500 km only {band.iloc[0]:.0f}%", "Orbit height analysis"),
        (f"{(rb['PERIGEE'] > 600).mean():.0%}", "Deorbit used rocket bodies",
         f"of {len(rb):,} rocket bodies in orbit sit above 600 km", "Association rules"),
        (f"{int(sso['objects']):,}", "Watch the crowded shells first",
         f"objects in the {sso['inclination']:.0f}° band; {int(sl53['objects']):,} in Starlink {sl53['inclination']:.0f}°", "DBSCAN"),
        (f"{starlink:.0%}", "Set rules for mega-constellations",
         "of 2020s payloads are Starlink", "Era-split rules"),
    ]
    st.markdown("<div class='kpis' style='grid-template-columns: repeat(5, 1fr)'>" + "".join(
        f"<div class='kpi' style='--c:{c}'><div class='lbl'>{i}. {t}</div><div class='val'>{v}</div>"
        f"<div class='sub'>{fact}</div><div class='sub' style='margin-top:6px;color:{c};font-weight:600'>{ev}</div></div>"
        for i, ((v, t, fact, ev), c) in enumerate(zip(recs, [ORANGE, NAVY, BROWN, PINK, NAVY]), 1)) + "</div>",
        unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1, st.container(border=True):
        card_head("Debris in orbit per working satellite", "Owners with 300+ objects still in orbit")
        fig = go.Figure(go.Bar(x=[names[o] for o in own.index], y=own["ratio"], text=own["ratio"].round(2),
                               textposition="outside", cliponaxis=False,
                               marker_color=[ORANGE if r > 1 else NAVY for r in own["ratio"]]))
        fig.add_hline(y=1, line_dash="dot", line_color=GREY, annotation_text="1 debris piece per satellite",
                      annotation_position="top right", annotation_font_size=11)
        fig.update_layout(yaxis_title="Debris pieces per payload", xaxis_title="Owner")
        show(fig, 300)
    with col2, st.container(border=True):
        card_head("How long objects stay up", "% of in-orbit LEO objects launched before 1990, by perigee")
        fig = go.Figure(go.Bar(x=band.index.astype(str), y=band.values, text=[f"{v:.0f}%" for v in band.values],
                               textposition="outside", cliponaxis=False,
                               marker_color=[NAVY if v < 20 else ORANGE for v in band.values]))
        fig.add_annotation(x=3.5, y=56, text="about half is 35+ years old", showarrow=False,
                           font=dict(size=11, color=ORANGE))
        fig.add_annotation(x=0, y=8, text="clears itself", showarrow=False, font=dict(size=11, color=NAVY))
        fig.update_layout(yaxis_title="% launched before 1990", xaxis_title="Perigee (lowest point of the orbit)",
                          yaxis_range=[0, 62])
        show(fig, 300)

st.caption("Slicers filter the summary tiles (first page), the Catalogue, Orbital shells and t-SNE & UMAP pages and the rules on the Association rules page. Method scores "
           "(clustering, rules) are computed once on the whole data in the notebook.")
