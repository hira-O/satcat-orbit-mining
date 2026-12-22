"""
OrbitScope: SATCAT Orbit Mining Dashboard.
Run with:  streamlit run app.py
All CSV files exported by the notebook must be in the "data" folder next to this file.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

st.set_page_config(page_title="OrbitScope · SATCAT Orbit Mining", page_icon="🛰️", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------------------------------------------------------------------------
# Colours (light theme with navy / indigo accents). One fixed colour per category, used by every chart.
# ---------------------------------------------------------------------------
BLUE, ORANGE, AQUA, VIOLET = "#257DE0", "#F47230", "#00B894", "#6A4CE2"
YELLOW, RED, PINK, SKY = "#F2A600", "#EC4647", "#EE7FAC", "#84B9F3"
NAVY, INDIGO = "#14213D", "#3B2F8F"
INK, GREY, LINE = "#14213D", "#5B6785", "#E3E8F2"
MUTED, NOISE = "#C3CBDC", "#D9DFEA"
TYPE_NAMES = {"PAY": "Payload", "DEB": "Debris", "R/B": "Rocket body", "UNK": "Unknown"}
TYPE_COLORS = {"Payload": BLUE, "Debris": ORANGE, "Rocket body": AQUA, "Unknown": VIOLET}
OWNER_NAMES = {"US": "United States", "CIS": "Russia / USSR", "PRC": "China"}
OWNER_LIST = ["United States", "Russia / USSR", "China", "Other owners"]
REGIME_NAMES = {"LEO": "Low (LEO)", "MEO": "Medium (MEO)", "HEO": "Elliptical (HEO)", "GEO": "Geostationary (GEO)"}
CLUSTER_SHADES = [BLUE, ORANGE, AQUA, VIOLET, YELLOW, PINK, SKY, RED]

pio.templates["orbit"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=INK),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=CLUSTER_SHADES,
    xaxis=dict(gridcolor=LINE, linecolor=LINE, zeroline=False, automargin=True, title_font=dict(size=12, color=GREY),
               tickfont=dict(color=GREY)),
    yaxis=dict(gridcolor=LINE, linecolor=LINE, zeroline=False, automargin=True, title_font=dict(size=12, color=GREY),
               tickfont=dict(color=GREY)),
    legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title_text="",
                font=dict(size=11, color=INK), bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor="white", bordercolor=LINE, font=dict(color=INK)),
    margin=dict(l=8, r=12, t=28, b=8)))
pio.templates.default = "orbit"

# ---------------------------------------------------------------------------
# Page style
# ---------------------------------------------------------------------------
CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, input, button, label {{font-family: 'Inter', 'Segoe UI', sans-serif !important;}}
.stApp {{
  background:
    radial-gradient(ellipse 60% 50% at 100% 0%, rgba(37,125,224,.30), transparent 70%),
    radial-gradient(ellipse 55% 50% at 0% 100%, rgba(106,76,226,.26), transparent 70%),
    radial-gradient(ellipse 45% 40% at 15% 25%, rgba(132,185,243,.22), transparent 70%),
    linear-gradient(160deg, #DCE7FB 0%, #E6E1FA 55%, #EDE6F7 100%);
  background-attachment: fixed;
}}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stHeader"] {{display: none;}}
.block-container {{padding: 1rem 2rem 2rem 2rem; max-width: 1500px;}}

/* Title banner: navy to indigo, with orbit rings */
.hero {{position: relative; overflow: hidden; display: flex; justify-content: space-between; align-items: center;
  margin: 4px 0 14px 0; padding: 20px 28px; border-radius: 18px; color: #fff;
  background: radial-gradient(ellipse 40% 120% at 88% 50%, rgba(132,185,243,.35), transparent 70%),
              linear-gradient(115deg, {NAVY} 0%, #1E3A8A 45%, {INDIGO} 100%);
  box-shadow: 0 10px 30px rgba(20,33,61,.18);}}
.hero:before, .hero:after {{content: ""; position: absolute; border: 1.5px solid rgba(255,255,255,.18); border-radius: 50%;
  transform: rotate(-14deg);}}
.hero:before {{width: 520px; height: 150px; right: -60px; top: -20px;}}
.hero:after {{width: 380px; height: 100px; right: 10px; top: 10px; border-color: rgba(244,114,48,.45);}}
.hero .brand {{display: flex; align-items: center; gap: 22px; position: relative; z-index: 1;}}
.hero .logo {{width: 46px; height: 46px; border-radius: 50%; position: relative; margin-left: 8px;
  background: radial-gradient(circle at 35% 35%, #CFE3FB, #84B9F3 35%, #257DE0 70%, #1B2A6B 100%);
  box-shadow: 0 0 22px rgba(132,185,243,.7);}}
.hero .logo:after {{content: ""; position: absolute; inset: -7px -12px; border: 1.5px solid rgba(244,114,48,.9);
  border-radius: 50%; transform: rotate(-22deg);}}
.hero h1 {{font-size: 30px; font-weight: 700; margin: 0; padding: 0; letter-spacing: -.02em; line-height: 1.1; color: #fff;}}
.hero .tag {{margin: 4px 0 0 0; font-size: 12.5px; color: #C7D7FE; letter-spacing: .18em; text-transform: uppercase;
  font-weight: 500;}}
.hero .src {{font-size: 12px; color: #C7D7FE; text-align: right; line-height: 1.6; position: relative; z-index: 1;}}

/* Cards (bordered containers) */
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .card-head),
.st-key-slicers {{background: #FFFFFF; border: 1px solid #D5DDEE !important;
  border-radius: 14px !important; box-shadow: 0 6px 20px rgba(20,33,61,.08); overflow: hidden;}}
/* Cards side by side in one row get the same height */
[data-testid="stHorizontalBlock"] {{align-items: stretch;}}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] {{height: 100%;}}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] {{flex: 1 1 auto;}}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] {{height: 100%;}}
.card-head {{background: linear-gradient(90deg, {NAVY} 0%, #1E3A8A 100%); margin: -1rem -1rem 6px -1rem;
  padding: 11px 16px 10px 16px;}}
.card-title {{font-size: 14.5px; font-weight: 600; color: #FFFFFF; margin: 0;}}
.card-sub {{font-size: 12px; color: #BFD0F5; margin: 2px 0 0 0;}}
.page-label {{font-size: 15px; font-weight: 700; color: {INK}; margin: 2px 0 8px 0;}}
.note {{font-size: 12.5px; color: {GREY}; margin: 4px 0 0 0;}}
.note b {{color: {INK}; font-weight: 600;}}

/* KPI tiles */
.kpis {{display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; margin: 4px 0 14px 0;}}
.kpi {{background: linear-gradient(180deg, #EEF2FF 0%, #FFFFFF 70%);
  border: 1px solid {LINE}; border-radius: 14px; padding: 12px 16px; border-top: 4px solid {INDIGO};
  box-shadow: 0 4px 14px rgba(20,33,61,.05);}}
.kpi .lbl {{font-size: 11.5px; color: {GREY}; font-weight: 600; text-transform: uppercase; letter-spacing: .06em;}}
.kpi .val {{font-size: 26px; font-weight: 700; font-variant-numeric: tabular-nums; color: {INK}; line-height: 1.35;}}
.kpi .sub {{font-size: 11.5px; color: {GREY};}}

/* Page navigation: pill tabs */
div[data-testid="stRadio"] div[role="radiogroup"] {{gap: 6px; background: white; padding: 5px;
  border-radius: 999px; border: 1px solid {LINE}; width: fit-content; margin: 0 0 14px 0;
  box-shadow: 0 4px 14px rgba(20,33,61,.06);}}
div[data-testid="stRadio"] label[data-testid="stRadioOption"] {{padding: 6px 16px; border-radius: 999px; margin: 0;
  cursor: pointer;}}
div[data-testid="stRadio"] label[data-testid="stRadioOption"] > div > div:first-child {{display: none;}}
div[data-testid="stRadio"] label[data-testid="stRadioOption"] p {{font-size: 13.5px !important; color: {GREY};
  text-transform: none !important; letter-spacing: 0 !important; font-weight: 500;}}
div[data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] {{
  background: linear-gradient(90deg, #1E3A8A, {INDIGO});}}
div[data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] p {{color: #fff; font-weight: 600;}}

/* Rule cards (association rules) */
.rules {{display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 2px 0 14px 0;}}
.rule {{background: white; border: 1px solid #D5DDEE; border-radius: 14px; padding: 12px 14px;
  border-top: 4px solid {INDIGO}; box-shadow: 0 4px 14px rgba(20,33,61,.05);}}
.rule .num {{font-size: 11px; color: {INDIGO}; font-weight: 700; letter-spacing: .08em;}}
.rule .lab {{font-size: 10.5px; color: {GREY}; font-weight: 600; letter-spacing: .1em; margin: 8px 0 3px 0;}}
.rule .stats {{display: flex; gap: 14px; margin-top: 10px; padding-top: 8px; border-top: 1px solid {LINE};}}
.rule .stats div {{font-size: 11px; color: {GREY};}}
.rule .stats b {{display: block; font-size: 17px; color: {INK}; font-weight: 700; font-variant-numeric: tabular-nums;}}

/* Chips */
.chip {{display: inline-block; background: #EAF2FD; color: #1B4F9C; border: 1px solid #BFD8F6;
  border-radius: 999px; padding: 2px 10px; margin: 2px 4px 2px 0; font-size: 12.5px; font-weight: 500; white-space: nowrap;}}
.chip.then {{background: #FFF0E8; color: #B4501A; border-color: #FBCFB5;}}

/* HTML tables */
.tbl-wrap {{max-height: 430px; overflow-y: auto; border-radius: 10px; border: 1px solid {LINE};}}
table.nice {{width: 100%; border-collapse: collapse; font-size: 13px;}}
table.nice th {{position: sticky; top: 0; background: #1B2E66; color: #E0E8FF;
  font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; text-align: left;
  padding: 9px 10px; z-index: 1;}}
table.nice td {{padding: 8px 10px; border-bottom: 1px solid {LINE}; color: {INK}; vertical-align: middle;}}
table.nice tr:nth-child(even) td {{background: #F8FAFE;}}
table.nice tr:hover td {{background: #EEF4FD;}}
table.nice td.n {{font-variant-numeric: tabular-nums; text-align: right; white-space: nowrap;}}
table.nice td.arrow {{color: {GREY}; text-align: center; width: 18px;}}
.bar {{display: flex; align-items: center; gap: 8px; min-width: 120px;}}
.bar .track {{flex: 1; height: 6px; background: #E8ECF4; border-radius: 3px; overflow: hidden;}}
.bar .fill {{height: 100%; border-radius: 3px;}}
.bar span {{font-variant-numeric: tabular-nums; min-width: 38px; text-align: right;}}

/* Recommendation cards */
.recs {{display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 2px 0 14px 0;}}
.rec {{background: linear-gradient(180deg, #EEF2FF 0%, #FFFFFF 65%);
  border: 1px solid {LINE}; border-radius: 14px; padding: 14px 16px; border-top: 4px solid {INDIGO};
  box-shadow: 0 4px 14px rgba(20,33,61,.05);}}
.rec .ttl {{font-size: 14px; font-weight: 600; color: {INK}; line-height: 1.3; min-height: 36px;}}
.rec .val {{font-size: 28px; font-weight: 700; color: {INK}; margin: 6px 0 0 0; font-variant-numeric: tabular-nums;}}
.rec .sub {{font-size: 12px; color: {GREY}; line-height: 1.4;}}
.rec .ev {{display: inline-block; margin-top: 10px; font-size: 11px; font-weight: 600; color: {INDIGO};
  background: #EFEBFF; padding: 2px 8px; border-radius: 999px;}}

/* Cart recommendation rows */
.pattern {{display: flex; gap: 14px; padding: 10px 0; border-bottom: 1px solid {LINE}; align-items: center;}}
.pattern:last-child {{border-bottom: none;}}
.pattern .pct {{font-size: 22px; font-weight: 700; font-variant-numeric: tabular-nums; color: {INDIGO}; min-width: 62px;}}
.pattern .txt {{font-size: 13.5px; color: {INK}; line-height: 1.45;}}
.pattern .meta {{font-size: 11.5px; color: {GREY};}}

/* Widget labels and buttons */
[data-testid="stWidgetLabel"] p {{font-size: 11px !important; font-weight: 600; color: {GREY};
  text-transform: uppercase; letter-spacing: .06em;}}
.stMultiSelect [data-baseweb="tag"] {{background: #1E3A8A !important;}}
.stButton button {{border-radius: 999px; border: 1px solid #C9D6EE; background: white; color: {INK};}}
.stButton button:hover {{border-color: {BLUE}; color: {BLUE};}}
"""
TAG = "style"
st.markdown(f"<{TAG}>{CSS}</{TAG}>", unsafe_allow_html=True)


def card_head(title, sub=""):
    """Dark blue title bar at the top of a white chart card."""
    st.markdown(f"<div class='card-head'><p class='card-title'>{title}</p><p class='card-sub'>{sub}</p></div>",
                unsafe_allow_html=True)


def note(html):
    st.markdown(f"<p class='note'>{html}</p>", unsafe_allow_html=True)


def show(fig, height=320):
    fig.update_layout(height=height, legend_title_text="")
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False, "displayModeBar": False})


def bar_cell(value, vmax, text, color):
    w = max(0, min(100, value / vmax * 100))
    return (f"<div class='bar'><div class='track'><div class='fill' style='width:{w:.0f}%;background:{color}'></div>"
            f"</div><span>{text}</span></div>")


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
    extra = dict(LAUNCH_YEAR=leo.loc[idx, "LAUNCH_YEAR"].values, TYPE=leo.loc[idx, "TYPE"].values,
                 OWNER_GROUP=leo.loc[idx, "OWNER_GROUP"].values)
    tsne = tsne.assign(**extra)
    umap_pts = load("umap_points.csv").assign(**extra)   # UMAP was run on the same 6,000 objects, same order
    return sat, leo, tsne, umap_pts


sat, leo, tsne, umap_pts = load_all()
rules = load("association_rules.csv")
speed = load("apriori_vs_fpgrowth.csv")
summary = load("dbscan_cluster_summary.csv")
cluster_cmp = load("clustering_comparison.csv")
reach = load("optics_reachability.csv")
rec_rules = load("recommender_rules.csv")

# Our names for the biggest DBSCAN shells (from altitude, tilt and owner); the algorithm itself only gives numbers
SHELL_NAMES = [(462, 53, "Starlink 53°"), (483, 43, "Starlink 43°"), (474, 70, "Starlink 70°"), (1200, 88, "OneWeb"),
               (630, 52, "Kuiper"), (680, 98, "Sun-synchronous band"), (727, 74, "Soviet debris cloud")]
SHELL_COLORS = {"Starlink 53°": BLUE, "Starlink 43°": SKY, "Starlink 70°": VIOLET, "OneWeb": AQUA,
                "Kuiper": YELLOW, "Sun-synchronous band": ORANGE, "Soviet debris cloud": RED,
                "Other clusters": "#9AA6BF", "Noise": NOISE}
NAMED_CLUSTER = {}
for row in summary.sort_values("objects", ascending=False).itertuples():
    for a, i, name in SHELL_NAMES:
        if abs(row.altitude_km - a) <= 40 and abs(row.inclination - i) <= 2.5 and name not in NAMED_CLUSTER.values():
            NAMED_CLUSTER[row.CLUSTER] = name


def cluster_label(c):
    return "Noise" if c == -1 else NAMED_CLUSTER.get(c, "Other clusters")


@st.cache_data
def shell_names(col):
    """Give our shell names to the clusters of any method (DBSCAN, OPTICS, HDBSCAN, K-Means): a cluster gets a name
    when its median altitude and tilt sit on that shell; the biggest matching cluster wins."""
    if col == "CLUSTER":
        return dict(NAMED_CLUSTER)
    g = (leo[leo[col] != -1].groupby(col).agg(n=("OBJECT_NAME", "size"), alt=("MEAN_ALTITUDE", "median"),
                                              inc=("INCLINATION", "median")).sort_values("n", ascending=False))
    out = {}
    for c, r in g.iterrows():
        for a, i, name in SHELL_NAMES:
            if abs(r.alt - a) <= 40 and abs(r.inc - i) <= 2.5 and name not in out.values():
                out[c] = name
                break
    return out


# Basket items (association rules + cart recommender) in short words
CHIP_NAMES = {"Owner=US": "US", "Owner=CIS": "Russia/USSR", "Owner=PRC": "China", "Owner=OTHER": "Other owner",
              "Type=PAY": "Payload", "Type=DEB": "Debris", "Type=R/B": "Rocket body", "Type=UNK": "Unknown type",
              "Status=IN_ORBIT": "In orbit", "Status=DECAYED": "Decayed", "Orbit=LEO": "LEO", "Orbit=MEO": "MEO",
              "Orbit=GEO": "GEO", "Orbit=HEO": "HEO", "Size=SMALL": "Small", "Size=MEDIUM": "Medium",
              "Size=LARGE": "Large"}


def chip(item):
    return CHIP_NAMES.get(item, item.split("=")[1])


def chips(items, cls=""):
    return "".join(f"<span class='chip {cls}'>{chip(i)}</span>" for i in items.split(", "))


# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------
st.markdown(f"""<div class='hero'><div class='brand'><div class='logo'></div><div><h1>OrbitScope</h1>
<p class='tag'>SATCAT Orbit Mining Dashboard</p></div></div>
<div class='src'>{len(sat):,} catalogued space objects<br>Data: CelesTrak SATCAT</div></div>""",
            unsafe_allow_html=True)

PAGES = ["Catalogue", "Association rules", "Orbital shells", "t-SNE & UMAP", "Recommendations", "Cart recommender"]
page = st.radio("Page", PAGES, horizontal=True, label_visibility="collapsed", key="page")

# ---------------------------------------------------------------------------
# Slicers (hidden on the pages that always use the whole catalogue)
# ---------------------------------------------------------------------------
y_min, y_max = int(sat["LAUNCH_YEAR"].min()), int(sat["LAUNCH_YEAR"].max())
if page in ("Cart recommender", "Recommendations"):
    years, owners, types, regimes, status = (y_min, y_max), [], [], [], "All"
else:
    with st.container(border=True, key="slicers"):
        c1, c2, c3, c4, c5 = st.columns([1.5, 1.2, 1.2, 1.2, 0.9])
        years = c1.slider("Launch year", y_min, y_max, (y_min, y_max))
        owners = c2.multiselect("Owner", OWNER_LIST, placeholder="All owners")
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

# ===========================================================================
# 1. CATALOGUE
# ===========================================================================
if page == "Catalogue":
    n = len(sel)
    in_orbit = (sel["IS_DECAYED"] == 0).sum()
    n_clusters = leo_sel.loc[leo_sel["CLUSTER"] != -1, "CLUSTER"].nunique()
    share = n / len(sat)
    kpis = [
        ("Objects", f"{n:,}", f"{share:.1%} of the catalogue" if share < 0.995 else "whole catalogue", BLUE),
        ("Still in orbit", f"{in_orbit / n:.0%}", f"{in_orbit:,} objects", AQUA),
        ("Debris share", f"{(sel['OBJECT_TYPE'] == 'DEB').mean():.0%}", "fragments of broken objects", ORANGE),
        ("Median perigee", f"{sel['PERIGEE'].median():,.0f} km", "lowest point of the orbit", SKY),
        ("DBSCAN shells", f"{n_clusters}" if len(leo_sel) else "–",
         f"{len(leo_sel):,} in-orbit LEO objects" if len(leo_sel) else "select LEO + in orbit", VIOLET),
        ("Association rules", f"{len(rules)}", "non-redundant (of 284 strong rules)", YELLOW),
    ]
    st.markdown("<div class='kpis'>" + "".join(
        f"<div class='kpi' style='--c:{c}'><div class='lbl'>{l}</div><div class='val'>{v}</div><div class='sub'>{s}</div></div>"
        for l, v, s, c in kpis) + "</div>", unsafe_allow_html=True)

    with st.container(border=True):
        card_head("Objects launched per year", "Stacked by object type")
        per_year = sel.groupby(["LAUNCH_YEAR", "TYPE"]).size().reset_index(name="Objects")
        fig = px.bar(per_year, x="LAUNCH_YEAR", y="Objects", color="TYPE", color_discrete_map=TYPE_COLORS,
                     category_orders={"TYPE": list(TYPE_COLORS)}, labels={"LAUNCH_YEAR": "", "TYPE": ""})
        fig.update_traces(marker_line_width=0)
        fig.update_layout(bargap=0.12)
        # Mark the events behind the biggest spikes (only if they are in the selection)
        events = [(1999, "Fengyun-1C<br>launched 1999, destroyed 2007"),
                  (1993, "Cosmos 2251<br>launched 1993, collision 2009"),
                  (1982, "Cosmos 1408<br>launched 1982, destroyed 2021"), (2019, "Starlink begins")]
        totals = per_year.groupby("LAUNCH_YEAR")["Objects"].sum()
        for year, label in events:
            if year in totals.index and totals[year] >= 0.25 * totals.max():
                fig.add_annotation(x=year, y=totals[year], text=label, showarrow=True, arrowhead=0,
                                   ax={1993: -30, 1982: -40}.get(year, 0), ay=-30, font=dict(size=10.5, color=INK),
                                   arrowcolor=GREY, bgcolor="rgba(255,255,255,.9)")
        fig.update_layout(margin=dict(t=56))
        show(fig, 330)
        note("Debris is counted in the year its parent object was launched, so each spike sits on that launch year.")

    col1, col2 = st.columns([1.2, 1])
    with col1, st.container(border=True):
        card_head("Who owns the objects", "By owner and object type")
        own = sel.groupby(["OWNER_GROUP", "TYPE"]).size().reset_index(name="Objects")
        fig = px.bar(own, y="OWNER_GROUP", x="Objects", color="TYPE", orientation="h",
                     color_discrete_map=TYPE_COLORS, category_orders={"TYPE": list(TYPE_COLORS),
                                                                      "OWNER_GROUP": OWNER_LIST},
                     labels={"OWNER_GROUP": "", "TYPE": ""})
        fig.update_traces(marker_line_width=0)
        tot = own.groupby("OWNER_GROUP")["Objects"].sum()
        for g_, v_ in tot.items():
            fig.add_annotation(x=v_, y=g_, text=f"<b>{v_:,}</b>", showarrow=False, xanchor="left", xshift=6,
                               font=dict(size=11, color=INK))
        fig.update_xaxes(range=[0, tot.max() * 1.18], title="Objects")
        show(fig, 290)
    with col2, st.container(border=True):
        card_head("Decay rate by orbit regime", "% fallen back to Earth · air drag pulls low orbits down")
        reg = (sel.groupby("REGIME")["IS_DECAYED"].mean() * 100).reindex(list(REGIME_NAMES.values())).dropna()
        fig = go.Figure(go.Bar(x=reg.values, y=reg.index, orientation="h",
                               marker_color=[ORANGE if v > 50 else BLUE for v in reg.values],
                               text=[f"{v:.0f}%" for v in reg.values], textposition="outside", cliponaxis=False,
                               textfont=dict(color=INK)))
        fig.update_layout(xaxis_title="% decayed", yaxis=dict(autorange="reversed"), xaxis_range=[0, 105])
        show(fig, 290)

# ===========================================================================
# 2. ASSOCIATION RULES
# ===========================================================================
if page == "Association rules":
    # Rules follow the Owner and Object type slicers: a rule is kept if it mentions every selected item
    item_of_owner = {"United States": "Owner=US", "Russia / USSR": "Owner=CIS", "China": "Owner=PRC",
                     "Other owners": "Owner=OTHER"}
    item_of_type = {"Payload": "Type=PAY", "Debris": "Type=DEB", "Rocket body": "Type=R/B", "Unknown": "Type=UNK"}
    wanted = [item_of_owner[o] for o in owners] + [item_of_type[t] for t in types]
    all_text = rules["antecedents"] + ", " + rules["consequents"]
    matching = rules[all_text.apply(lambda x: all(w in x for w in wanted))] if wanted else rules
    matching = matching.sort_values("lift", ascending=False)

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
    st.markdown(f"<p class='page-label'>Top {len(patterns)} distinct rules "
                f"<span style='color:{GREY};font-weight:400'>· {len(matching)} of {len(rules)} rules match the "
                f"slicers</span></p>", unsafe_allow_html=True)
    if not patterns:
        st.info("No rule mentions every selected owner and type. Clear one slicer to see rules.")
    else:
        st.markdown("<div class='rules'>" + "".join(
            f"<div class='rule'><div class='num'>RULE {i}</div>"
            f"<div class='lab'>IF</div>{chips(p.antecedents)}"
            f"<div class='lab'>THEN</div>{chips(p.consequents, 'then')}"
            f"<div class='stats'><div><b>{p.confidence:.0%}</b>confidence</div><div><b>{p.lift:.2f}×</b>lift</div>"
            f"<div><b>{p.support:.0%}</b>support</div></div></div>"
            for i, p in enumerate(patterns, 1)) + "</div>", unsafe_allow_html=True)

    col1, col2 = st.columns([1.15, 1])
    with col1, st.container(border=True):
        card_head("All matching rules", "Each dot is one rule · colour = lift · numbered = the five rules above")
        if len(matching):
            m_ = matching.assign(Rule=matching["antecedents"] + "  →  " + matching["consequents"])
            fig = go.Figure(go.Scatter(
                x=m_["support"], y=m_["confidence"], mode="markers", hovertext=m_["Rule"],
                customdata=m_["lift"], hovertemplate="%{hovertext}<br>support %{x:.1%} · confidence %{y:.0%}"
                                                     " · lift %{customdata:.2f}<extra></extra>",
                marker=dict(size=9, color=m_["lift"], colorscale=[[0, "#B6D5F8"], [0.5, BLUE], [1, ORANGE]],
                            line=dict(color="white", width=1), opacity=0.9,
                            colorbar=dict(title=dict(text="Lift", font=dict(color=GREY)), thickness=10, len=0.75,
                                          tickfont=dict(color=GREY)))))
            for i, p in enumerate(patterns, 1):
                fig.add_annotation(x=p.support, y=p.confidence, text=f"<b>{i}</b>", showarrow=True, arrowhead=0,
                                   ax=14, ay=-16, arrowcolor=INK, font=dict(size=12, color="#fff"),
                                   bgcolor=INDIGO, borderpad=2)
            fig.update_xaxes(tickformat=".0%", title="Support (share of all objects)")
            fig.update_yaxes(tickformat=".0%", title="Confidence")
            show(fig, 340)
    with col2, st.container(border=True):
        card_head("Apriori vs FP-Growth run time", "Same itemsets found at every support level · log scale")
        long = speed.melt(id_vars="Min Support", value_vars=["Apriori Time (s)", "FP-Growth Time (s)"],
                          var_name="Algorithm", value_name="Seconds")
        long["Algorithm"] = long["Algorithm"].str.replace(" Time (s)", "", regex=False)
        long["Min Support"] = (long["Min Support"] * 100).map("{:g}%".format)
        fig = px.bar(long, x="Min Support", y="Seconds", color="Algorithm", barmode="group", log_y=True,
                     color_discrete_map={"Apriori": BLUE, "FP-Growth": ORANGE},
                     text=long["Seconds"].map(lambda v: f"{v:.1f}s" if v >= 1 else f"{v:.2f}s"),
                     labels={"Min Support": "Minimum support", "Seconds": "Run time (s)"})
        fig.update_traces(textposition="outside", cliponaxis=False, textfont=dict(size=10, color=INK),
                          marker_line_width=0)
        fig.update_xaxes(type="category")
        fig.update_yaxes(dtick=1, tickformat="~g")
        show(fig, 340)

    with st.container(border=True):
        card_head("Rule table", f"{len(matching)} rules · read each row as IF … THEN …")
        sort_by = st.segmented_control("Sort by", ["Lift", "Confidence", "Support"], default="Lift",
                                       key="sort_rules") or "Lift"
        t = matching.sort_values(sort_by.lower(), ascending=False)
        rows = "".join(
            f"<tr><td class='n' style='color:{GREY}'>{i}</td><td>{chips(r.antecedents)}</td><td class='arrow'>→</td>"
            f"<td>{chips(r.consequents, 'then')}</td>"
            f"<td>{bar_cell(r.confidence, 1, f'{r.confidence:.0%}', BLUE)}</td>"
            f"<td>{bar_cell(r.lift - 1, max(matching['lift'].max() - 1, 0.01), f'{r.lift:.2f}×', ORANGE)}</td>"
            f"<td class='n'>{r.support:.1%}</td></tr>"
            for i, r in enumerate(t.itertuples(), 1))
        st.markdown("<div class='tbl-wrap'><table class='nice'><thead><tr><th>#</th><th>If the object is</th><th></th>"
                    "<th>then it is also</th><th>Confidence</th><th>Lift</th><th style='text-align:right'>Support</th>"
                    f"</tr></thead><tbody>{rows}</tbody></table></div>", unsafe_allow_html=True)

# ===========================================================================
# 3. ORBITAL SHELLS (in-orbit LEO objects)
# ===========================================================================
if page == "Orbital shells":
    if leo_sel.empty:
        st.info("Clusters only exist for in-orbit objects in low Earth orbit. Include LEO and 'In orbit' in the slicers.")
        st.stop()

    col1, col2 = st.columns([1.75, 1])
    with col1, st.container(border=True):
        card_head("Orbital shells: altitude vs inclination",
                  "Each horizontal streak is one shell of satellites at the same height and tilt")
        method = st.segmented_control("Clustering method", ["DBSCAN", "OPTICS", "HDBSCAN", "K-Means"],
                                      default="DBSCAN", key="method") or "DBSCAN"
        col = {"DBSCAN": "CLUSTER", "OPTICS": "OPTICS_CLUSTER", "HDBSCAN": "HDBSCAN", "K-Means": "KMEANS"}[method]
        lab = leo_sel[col]
        n_c = lab[lab != -1].nunique()
        fig = go.Figure()
        noise = leo_sel[lab == -1]
        fig.add_trace(go.Scattergl(x=noise["MEAN_ALTITUDE"], y=noise["INCLINATION"], mode="markers", name="Noise",
                                   marker=dict(size=3, color=NOISE), text=noise["OBJECT_NAME"],
                                   hovertemplate="%{text}<br>%{x:.0f} km, %{y:.1f}°<extra>noise</extra>"))
        grp = leo_sel[lab != -1]
        names_ = shell_names(col)
        shell = grp[col].map(lambda c: names_.get(c, "Other clusters"))
        # Unnamed clusters: soft alternating shades, so neighbouring clusters can still be told apart
        other = grp[shell == "Other clusters"]
        soft = ["#9AA6BF", "#B8A9D9", "#9FC4BB", "#D2B49F", "#A9BFE0"]
        ids = sorted(leo[col][leo[col] != -1].unique())
        shade = {c: soft[k % len(soft)] for k, c in enumerate(ids)}
        fig.add_trace(go.Scattergl(x=other["MEAN_ALTITUDE"], y=other["INCLINATION"], mode="markers",
                                   name="Other clusters", marker=dict(size=3.5, color=other[col].map(shade), opacity=0.8),
                                   text=other["OBJECT_NAME"] + " · cluster " + other[col].astype(str),
                                   hovertemplate="%{text}<br>%{x:.0f} km, %{y:.1f}°<extra></extra>"))
        for name in [k for k in SHELL_COLORS if k not in ("Noise", "Other clusters")][::-1]:
            part = grp[shell == name]
            if len(part):
                fig.add_trace(go.Scattergl(
                    x=part["MEAN_ALTITUDE"], y=part["INCLINATION"], mode="markers", name=name,
                    marker=dict(size=4.5, color=SHELL_COLORS[name], opacity=0.9), text=part["OBJECT_NAME"],
                    hovertemplate="%{text}<br>%{x:.0f} km, %{y:.1f}°<extra>" + name + "</extra>"))
        fig.update_layout(legend=dict(traceorder="reversed", itemsizing="constant", font_size=11))
        # Label every named shell on the chart: name, size and what it is made of
        offsets = {"Sun-synchronous band": (0, -26), "Starlink 53°": (-30, -24), "Starlink 43°": (10, 30),
                   "Starlink 70°": (-20, -24), "OneWeb": (0, -26), "Kuiper": (60, 22),
                   "Soviet debris cloud": (70, -18)}
        for c_id, name in names_.items():
            part = grp[grp[col] == c_id]
            if len(part) < 20:
                continue
            pay = (part["OBJECT_TYPE"] == "PAY").mean()
            kind = "satellites" if pay >= 0.9 else ("debris" if pay <= 0.35 else "mixed")
            ax, ay = offsets[name]
            fig.add_annotation(x=part["MEAN_ALTITUDE"].median(), y=part["INCLINATION"].median(),
                               text=f"<b>{name}</b> · {len(part):,} · {kind}", showarrow=True, arrowhead=0,
                               ax=ax, ay=ay, arrowcolor=SHELL_COLORS[name], font=dict(size=10.5, color=INK),
                               bgcolor="rgba(255,255,255,.92)", bordercolor=SHELL_COLORS[name], borderpad=3)
        fig.update_layout(xaxis_title="Mean altitude (km)", yaxis_title="Inclination (°)",
                          title=dict(text=f"{method}: {n_c} clusters · {(lab == -1).mean():.0%} noise · "
                                          f"{len(names_)} of 7 named shells found",
                                     font=dict(size=12, color=GREY), x=0, y=0.995))
        fig.update_xaxes(range=[250, 1600])
        fig.update_yaxes(range=[-2, 112])
        show(fig, 470)
    with col2, st.container(border=True):
        card_head("Largest DBSCAN shells", "Blue = constellation (90%+ satellites) · orange = debris cloud")
        big = leo_sel[leo_sel["CLUSTER"] != -1].groupby("CLUSTER").agg(
            objects=("OBJECT_NAME", "size"), alt=("MEAN_ALTITUDE", "median"), inc=("INCLINATION", "median"),
            pay=("OBJECT_TYPE", lambda t: (t == "PAY").mean())).nlargest(10, "objects").reset_index()
        big["Kind"] = np.select([big["pay"] >= 0.9, big["pay"] <= 0.35], ["Constellation", "Debris cloud"], "Mixed")
        big["Label"] = [(NAMED_CLUSTER[c] if c in NAMED_CLUSTER else f"{a:,.0f} km · {i:.0f}°")
                        for c, a, i in zip(big["CLUSTER"], big["alt"], big["inc"])]
        fig = px.bar(big, x="objects", y="Label", color="Kind", orientation="h",
                     color_discrete_map={"Constellation": BLUE, "Debris cloud": ORANGE, "Mixed": "#9AA6BF"},
                     text="objects", labels={"objects": "Objects", "Label": ""})
        fig.update_traces(texttemplate="%{x:,}", textposition="outside", cliponaxis=False,
                          textfont=dict(size=10.5, color=INK), marker_line_width=0)
        fig.update_yaxes(categoryorder="total ascending")
        fig.update_xaxes(range=[0, big["objects"].max() * 1.2])
        show(fig, 430)

    col1, col2 = st.columns([1, 1.35])
    with col1, st.container(border=True):
        card_head("Choosing eps: k-distance plot", "Distance from each object to its 50th nearest neighbour, sorted")
        kd = load("k_distance.csv")
        fig = go.Figure(go.Scatter(x=kd["pct"], y=kd["k_distance"], mode="lines", line=dict(color=BLUE, width=2.5),
                                   fill="tozeroy", fillcolor="rgba(37,125,224,.08)", name="k-distance",
                                   hovertemplate="%{x:.0f}% of objects<br>distance %{y:.3f}<extra></extra>"))
        fig.add_hrect(y0=0.10, y1=0.15, fillcolor=ORANGE, opacity=0.12, line_width=0)
        fig.add_annotation(x=3, y=0.125, text="elbow 0.10–0.15", showarrow=False, xanchor="left",
                           font=dict(size=11, color=ORANGE))
        fig.add_hline(y=0.05, line_dash="dash", line_color=INDIGO)
        share_ = float(np.interp(0.05, kd["k_distance"], kd["pct"]))
        fig.add_annotation(x=share_, y=0.05, text=f"<b>our eps 0.05</b><br>{share_:.0f}% of objects are core points",
                           showarrow=True, arrowhead=0, ax=-90, ay=-55, arrowcolor=INDIGO,
                           font=dict(size=11, color=INDIGO), bgcolor="rgba(255,255,255,.9)", align="left")
        fig.add_trace(go.Scatter(x=[share_], y=[0.05], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=10, color=INDIGO, line=dict(color="white", width=2))))
        fig.update_layout(xaxis_title="Objects sorted by distance (%)", yaxis_title="Distance to 50th neighbour",
                          showlegend=False)
        fig.update_xaxes(ticksuffix="%", range=[0, 100])
        fig.update_yaxes(range=[0, 0.4])
        show(fig, 380)
        note("The flat part = objects with close neighbours; where the line shoots up (the "
             "<b>elbow</b>, 0.10–0.15) the gaps get big. We picked a smaller value, <b>eps 0.05</b>, so that "
             "Starlink shells lying close together stay as separate clusters.")
    with col2, st.container(border=True):
        card_head("OPTICS reachability plot", "Objects in OPTICS order · each valley is a cluster · colour = DBSCAN shell")
        r = reach.assign(Shell=reach["DBSCAN"].map(cluster_label))
        fig = go.Figure()
        for name in SHELL_COLORS:
            part = r[r["Shell"] == name]
            if len(part):
                fig.add_trace(go.Scattergl(x=part["order"], y=part["reachability"], mode="markers", name=name,
                                           marker=dict(size=2.5, color=SHELL_COLORS[name] if name != "Noise" else MUTED),
                                           hoverinfo="skip"))
        fig.add_hline(y=0.05, line_dash="dash", line_color=ORANGE, annotation_text="cut at eps 0.05 = DBSCAN",
                      annotation_font=dict(size=11, color=ORANGE))
        fig.update_layout(xaxis_title="Objects in OPTICS order", yaxis_title="Reachability distance",
                          yaxis_range=[0, 0.3], legend=dict(itemsizing="constant", font_size=10))
        show(fig, 420)

    with st.container(border=True):
        card_head("Comparing the four clustering methods", "Whole in-orbit LEO set · silhouette ignores noise, so read it with noise %")
        rows = "".join(
            f"<tr><td><b>{r.Method}</b></td><td class='n'>{int(r.Clusters)}</td>"
            f"<td>{bar_cell(r.noise, 100, f'{r.noise:.1f}%', ORANGE)}</td>"
            f"<td>{bar_cell(r.sil, 1, f'{r.sil:.2f}', BLUE)}</td>"
            f"<td>{bar_cell(r.ari, 1, f'{r.ari:.2f}', AQUA)}</td></tr>"
            for r in cluster_cmp.rename(columns={'Noise %': 'noise', 'Silhouette': 'sil', 'ARI vs DBSCAN': 'ari'}).itertuples())
        st.markdown("<table class='nice'><thead><tr><th>Method</th><th style='text-align:right'>Clusters</th>"
                    "<th>Noise</th><th>Silhouette</th><th>Agreement with DBSCAN (ARI)</th></tr></thead>"
                    f"<tbody>{rows}</tbody></table>", unsafe_allow_html=True)

# ===========================================================================
# 4. t-SNE AND UMAP
# ===========================================================================
if page == "t-SNE & UMAP":
    if tsne_sel.empty:
        st.info("The maps only show in-orbit objects in low Earth orbit. Include LEO and 'In orbit' in the slicers.")
        st.stop()

    def embedding_map(points, x, y, method_name):
        """Scatter of a 2-D map (t-SNE or UMAP) coloured by DBSCAN shell, with each named shell labelled."""
        t = points.assign(Shell=points["CLUSTER"].map(cluster_label))
        fig = px.scatter(t, x=x, y=y, color="Shell", color_discrete_map={**SHELL_COLORS, "Noise": MUTED},
                         hover_name="OBJECT_NAME", category_orders={"Shell": list(SHELL_COLORS)},
                         hover_data={"MEAN_ALTITUDE": ":.0f", "INCLINATION": ":.1f", "Shell": True, x: False, y: False})
        fig.update_traces(marker=dict(size=4, opacity=0.85))
        rx = (t[x].min(), t[x].max())
        ry = (t[y].min(), t[y].max())
        W, H = 600, 330          # approximate plot size in pixels, used to keep labels from overlapping
        anchors = []
        for name in [k for k in SHELL_COLORS if k not in ("Other clusters", "Noise")]:
            part = t[t["Shell"] == name]
            if len(part) < 15:
                continue
            # Put the label on the densest island of the shell (a shell can be split into a few islands)
            h, xe, ye = np.histogram2d(part[x], part[y], bins=25, range=[rx, ry])
            bx, by = np.unravel_index(h.argmax(), h.shape)
            ax_, ay_ = (xe[bx] + xe[bx + 1]) / 2, (ye[by] + ye[by + 1]) / 2
            anchors.append((name, ax_, ay_, (ax_ - rx[0]) / (rx[1] - rx[0]) * W, (ry[1] - ay_) / (ry[1] - ry[0]) * H))
        placed = []
        candidates = [(0, -40), (0, 40), (-90, -30), (90, -30), (-90, 30), (90, 30), (0, -75), (0, 75),
                      (-140, 0), (140, 0), (-120, -65), (120, -65), (-120, 65), (120, 65)]
        for name, ax_, ay_, px_, py_ in anchors:
            w, h_ = 7 * len(name) + 12, 20
            best_off, best_hits = candidates[0], None
            for dx, dy in candidates:
                cx, cy = px_ + dx, py_ + dy
                box = (cx - w / 2, cy - h_ / 2, cx + w / 2, cy + h_ / 2)
                hits = sum(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in placed)
                hits += 2 * (box[0] < 0 or box[2] > W or box[1] < 0 or box[3] > H)
                if best_hits is None or hits < best_hits:
                    best_off, best_hits = (dx, dy), hits
                if hits == 0:
                    break
            cx, cy = px_ + best_off[0], py_ + best_off[1]
            placed.append((cx - w / 2, cy - h_ / 2, cx + w / 2, cy + h_ / 2))
            fig.add_annotation(x=ax_, y=ay_, text=f"<b>{name}</b>", showarrow=True, arrowhead=0,
                               ax=best_off[0], ay=best_off[1], arrowcolor=SHELL_COLORS[name],
                               font=dict(size=10.5, color=INK), bgcolor="rgba(255,255,255,.92)",
                               bordercolor=SHELL_COLORS[name], borderpad=2)
        fig.update_layout(legend=dict(itemsizing="constant", font_size=10),
                          xaxis=dict(title=f"{method_name} dimension 1", zeroline=False),
                          yaxis=dict(title=f"{method_name} dimension 2", zeroline=False))
        show(fig, 470)

    col1, col2 = st.columns(2)
    with col1, st.container(border=True):
        card_head("t-SNE", "6,000 in-orbit LEO objects, 5 orbit features → 2 axes · colour = DBSCAN shell")
        embedding_map(tsne_sel, "TSNE_1", "TSNE_2", "t-SNE")
    with col2, st.container(border=True):
        card_head("UMAP", "Same objects and features · faster, keeps more of the big picture")
        embedding_map(umap_sel, "UMAP_1", "UMAP_2", "UMAP")
    note("Each DBSCAN shell forms one island in both maps, so two independent methods confirm the clusters "
         "(trustworthiness: t-SNE <b>0.994</b>, UMAP <b>0.992</b>). The axes have no unit: only which points sit "
         "close together matters.")

# ===========================================================================
# 5. RECOMMENDATIONS
# ===========================================================================
if page == "Recommendations":
    up = sat[sat["IS_DECAYED"] == 0]
    # Five major owners (the UK is left out: it has no debris in orbit, so its bar would be 0)
    names = {"FR": "France", "PRC": "China", "CIS": "Russia/USSR", "US": "US", "JPN": "Japan"}
    own = (up[up["OWNER"].isin(list(names))].groupby("OWNER")["OBJECT_TYPE"].value_counts().unstack(fill_value=0))
    own["ratio"] = own["DEB"] / own["PAY"]
    own = own.sort_values("ratio", ascending=False)
    leo_up = up[up["ORBIT_REGIME"] == "LEO"]
    band_names = ["< 500 km", "500–600", "600–800", "800–1,000", "> 1,000 km"]
    band = (leo_up.assign(Band=pd.cut(leo_up["PERIGEE"], [0, 500, 600, 800, 1000, 2000], labels=band_names))
            .groupby("Band", observed=True)["LAUNCH_YEAR"].apply(lambda s: (s < 1990).mean() * 100))
    rb = up[up["OBJECT_TYPE"] == "R/B"]
    p20 = sat[(sat["LAUNCH_DECADE"] == "2020s") & (sat["OBJECT_TYPE"] == "PAY")]
    starlink = p20["OBJECT_NAME"].str.startswith("STARLINK").mean()
    sso = summary.iloc[0]

    def rule_conf(ante, cons):
        """Confidence of one mined rule (antecedent items in any order)."""
        a_ = set(ante.split(", "))
        r_ = rules[(rules["antecedents"].map(lambda x: set(x.split(", ")) == a_)) & (rules["consequents"] == cons)]
        return r_["confidence"].iloc[0] if len(r_) else None

    rb_conf = rule_conf("Orbit=LEO, Type=R/B", "Status=DECAYED")
    # Method badges are the same as on the Recommendations slide
    recs = [  # (big number, action, one short fact, method it comes from)
        (f"{own['ratio'].iloc[0]:.1f} vs {own.loc['US', 'ratio']:.2f}", "Make owners responsible for their debris",
         f"debris pieces per working satellite: {names[own.index[0]]} vs US", "Association rules"),
        (f"{band.iloc[0]:.0f}% vs {band.iloc[3]:.0f}%", "Put new satellites below about 600 km",
         "objects from before 1990: below 500 km vs 800–1,000 km", "Feature importance"),
        (f"{len(rb):,}", "Require rocket bodies to be deorbited",
         f"rocket bodies still in orbit. Rule: LEO + rocket body → decayed ({rb_conf:.0%}), so only low ones fall "
         f"by themselves; {(rb['PERIGEE'] > 600).mean():.0%} of those left sit above 600 km", "Association rules"),
        (f"{int(sso['objects']):,}", "Watch the crowded shells first",
         f"objects in the {sso['inclination']:.0f}° band, the biggest DBSCAN cluster", "DBSCAN clustering"),
        (f"{starlink:.0%}", "Separate rules for mega-constellations", "of payloads launched in the 2020s are Starlink",
         "Era-split association rules"),
    ]
    st.markdown("<div class='recs'>" + "".join(
        f"<div class='rec'><div class='ttl'>{i}. {t}</div><div class='val'>{v}</div>"
        f"<div class='sub'>{fact}</div><div class='ev'>{ev}</div></div>"
        for i, (v, t, fact, ev) in enumerate(recs, 1)) + "</div>", unsafe_allow_html=True)

    def rule_chart(items, height=300):
        """Grouped bars for mined rules: confidence of the rule vs how common the result is among all objects."""
        lab_ = [f"{a} → <b>{c}</b>" for a, c, _ in items][::-1]
        conf_ = [r_["confidence"] * 100 for _, _, r_ in items][::-1]
        base_ = [r_["confidence"] / r_["lift"] * 100 for _, _, r_ in items][::-1]
        fig = go.Figure([
            go.Bar(y=lab_, x=base_, orientation="h", name="All objects (no rule)", marker_color=MUTED,
                   text=[f"{v:.0f}%" for v in base_], textposition="outside", cliponaxis=False, textfont=dict(color=GREY)),
            go.Bar(y=lab_, x=conf_, orientation="h", name="Objects matching the rule (confidence)", marker_color=INDIGO,
                   text=[f"{v:.0f}%" for v in conf_], textposition="outside", cliponaxis=False,
                   textfont=dict(color=INK))])
        fig.update_layout(barmode="group", xaxis_range=[0, 112], xaxis_title="% of objects", bargap=0.3,
                          legend=dict(traceorder="reversed"))
        show(fig, height)

    def find_rule(ante, cons, table=None):
        """One mined rule (antecedent items in any order) from the recommender rule set."""
        table = rec_rules if table is None else table
        a_ = set(ante.split(", "))
        hit = table[(table["antecedents"].map(lambda x: set(x.split(", ")) == a_)) & (table["consequent"] == cons)]
        return hit.iloc[0]

    col1, col2 = st.columns(2)
    with col1, st.container(border=True):
        card_head("1 · Rule: owner + small object → debris", "Association rules · small objects are almost always debris")
        rule_chart([(f"{CHIP_NAMES['Owner=' + o]} + Small", "Debris", find_rule(f"Owner={o}, Size=SMALL", "Type=DEB"))
                    for o in ["CIS", "PRC", "US", "OTHER"]])
    with col2, st.container(border=True):
        card_head("2 · What decides if an object falls back", "Random Forest feature importance (target: decayed or not)")
        fi = load("feature_importance.csv").head(8)
        pretty = {"PERIGEE": "Perigee (lowest point)", "PERIOD": "Orbital period", "APOGEE": "Apogee (highest point)",
                  "MEAN_ALTITUDE": "Mean altitude", "LAUNCH_YEAR": "Launch year", "RCS": "Size (RCS)",
                  "INCLINATION": "Inclination", "TYPE_PAY": "Is a payload"}
        fig = go.Figure(go.Bar(x=fi["RF importance"][::-1], y=[pretty.get(f, f) for f in fi["Feature"]][::-1],
                               orientation="h", text=[f"{v:.2f}" for v in fi["RF importance"][::-1]],
                               textposition="outside", cliponaxis=False, textfont=dict(color=INK),
                               marker_color=[INDIGO if k == len(fi) - 1 else "#A9B8DE" for k in range(len(fi))]))
        fig.update_layout(xaxis_title="Importance", xaxis_range=[0, fi["RF importance"].max() * 1.2])
        show(fig, 300)

    col1, col2 = st.columns(2)
    with col1, st.container(border=True):
        card_head("3 · Rules about rocket bodies", "Association rules · low ones fall back, high ones stay up for good")
        rule_chart([("Rocket body", "Large", find_rule("Type=R/B", "Size=LARGE")),
                    ("Russia/USSR + Rocket body", "Large", find_rule("Owner=CIS, Type=R/B", "Size=LARGE")),
                    ("LEO + Rocket body", "Decayed", find_rule("Orbit=LEO, Type=R/B", "Status=DECAYED")),
                    ("GEO + Rocket body", "In orbit", find_rule("Orbit=GEO, Type=R/B", "Status=IN_ORBIT"))])
    with col2, st.container(border=True):
        card_head("4 · The most crowded shells", "DBSCAN clustering · six biggest clusters of in-orbit LEO objects")
        top6 = summary.nlargest(6, "objects").copy()
        top6["Label"] = [NAMED_CLUSTER.get(c, f"{a:,.0f} km · {i:.0f}°")
                         for c, a, i in zip(top6["CLUSTER"], top6["altitude_km"], top6["inclination"])]
        top6["Kind"] = np.select([top6["payload_share"] >= 0.9, top6["payload_share"] <= 0.35],
                                 ["Constellation", "Debris cloud"], "Mixed")
        fig = px.bar(top6, x="objects", y="Label", color="Kind", orientation="h", text="objects",
                     color_discrete_map={"Constellation": BLUE, "Debris cloud": ORANGE, "Mixed": "#9AA6BF"},
                     labels={"objects": "Objects", "Label": ""})
        fig.update_traces(texttemplate="%{x:,}", textposition="outside", cliponaxis=False,
                          textfont=dict(size=11, color=INK), marker_line_width=0)
        fig.update_yaxes(categoryorder="total ascending")
        fig.update_xaxes(range=[0, top6["objects"].max() * 1.18])
        show(fig, 300)

    with st.container(border=True):
        card_head("5 · Rules for the 2020s era", "Era-split association rules · what a 2020s object usually is")
        rule_chart([("2020s", "Large", find_rule("Decade=2020s", "Size=LARGE")),
                    ("2020s", "Payload", find_rule("Decade=2020s", "Type=PAY")),
                    ("2020s", "In orbit", find_rule("Decade=2020s", "Status=IN_ORBIT")),
                    ("2020s", "US", find_rule("Decade=2020s", "Owner=US"))], height=260)
        note(f"Most of these are Starlink: <b>{starlink:.0%}</b> of payloads launched in the 2020s.")

# ===========================================================================
# 6. CART RECOMMENDER (market basket on association rules)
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
              "Owner=OTHER": "owned by another country", "Type=PAY": "working satellites", "Type=DEB": "debris",
              "Type=R/B": "rocket bodies", "Type=UNK": "unidentified", "Status=IN_ORBIT": "still in orbit",
              "Status=DECAYED": "already fallen back", "Orbit=LEO": "in low orbit", "Orbit=MEO": "in medium orbit",
              "Orbit=GEO": "in geostationary orbit", "Orbit=HEO": "in an elliptical orbit", "Size=SMALL": "small",
              "Size=MEDIUM": "medium-sized", "Size=LARGE": "large"}
EXAMPLE_CARTS = {"Chinese small objects": {"Owner": "PRC", "Size": "SMALL"},
                 "US objects of the 2020s": {"Owner": "US", "Decade": "2020s"},
                 "Soviet rocket bodies": {"Owner": "CIS", "Type": "R/B"},
                 "Small objects in low orbit": {"Size": "SMALL", "Orbit": "LEO"}}


def item_words(item):
    return ITEM_WORDS.get(item, "launched in the " + item.split("=")[1] if item.startswith("Decade=") else item)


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
    for g in GROUPS:
        st.session_state.setdefault("cart_" + g, "Any")

    with st.container(border=True):
        card_head("Fill the cart", "Before a launch, enter the planned object's properties. The rules show what "
                  "happened to similar objects in the past (e.g., whether they became debris), helping us identify "
                  "high-debris patterns that should be avoided in future planning.")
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
                       "Size": np.select([sat["RCS"] < 0.1, sat["RCS"] < 1.0], ["SMALL", "MEDIUM"], "LARGE"),
                       "Decade": sat["LAUNCH_DECADE"]}
        m = pd.Series(True, index=sat.index)
        for item in cart:
            g, v = item.split("=")
            m &= pd.Series(np.asarray(basket_cols[g]), index=sat.index) == v
        matches = sat[m]
        best, fits = recommend(cart)
        st.markdown("<div style='margin:4px 0 12px 0;font-size:13px;color:#5B6785'>CART&nbsp; "
                    + "".join(f"<span class='chip'>{chip(i)}</span>" for i in cart)
                    + ("&nbsp;&nbsp;→&nbsp;&nbsp;RECOMMENDED&nbsp; " + "".join(f"<span class='chip then'>{chip(c)}</span>"
                                                                  for c in best["consequent"]) if len(best) else "")
                    + f"&nbsp;&nbsp;·&nbsp;&nbsp;{len(matches):,} matching objects</div>", unsafe_allow_html=True)

        col1, col2 = st.columns([1.2, 1])
        with col1, st.container(border=True):
            card_head("Recommended for this cart", "Big number = confidence of the rule")
            if best.empty:
                st.info("No rule fits this cart: the combination is too rare (under 0.2% of objects) or nothing "
                        "comes with it more often than average. Remove an item.")
            else:
                st.markdown("".join(
                    f"<div class='pattern'><div class='pct'>{r.confidence:.0%}</div><div><div class='txt'>"
                    f"of objects in this cart are <b>{item_words(r.consequent)}</b></div>"
                    f"<div class='meta'>rule: {' + '.join(chip(a) for a in r.antecedents.split(', '))} → "
                    f"{chip(r.consequent)} · lift {r.lift:.2f}× · support {r.support:.1%}</div>"
                    f"</div></div>" for r in best.itertuples()), unsafe_allow_html=True)
        with col2, st.container(border=True):
            card_head("Cart vs whole catalogue", "How much more common each suggestion is inside the cart")
            if len(best):
                lab_ = [chip(c) for c in best["consequent"]][::-1]
                cart_p = (best["confidence"] * 100).values[::-1]
                base_p = (best["confidence"] / best["lift"] * 100).values[::-1]
                fig = go.Figure([
                    go.Bar(y=lab_, x=base_p, orientation="h", name="All objects", marker_color=MUTED,
                           text=[f"{v:.0f}%" for v in base_p], textposition="outside", cliponaxis=False,
                           textfont=dict(color=GREY)),
                    go.Bar(y=lab_, x=cart_p, orientation="h", name="Objects in this cart", marker_color=ORANGE,
                           text=[f"{v:.0f}%" for v in cart_p], textposition="outside", cliponaxis=False,
                           textfont=dict(color=INK))])
                fig.update_layout(barmode="group", xaxis_range=[0, 115], xaxis_title="% of objects",
                                  legend=dict(traceorder="reversed"), bargap=0.25)
                show(fig, 90 + 55 * len(best))
            else:
                st.caption("Nothing to compare.")

        col1, col2 = st.columns([1.2, 1])
        if len(fits):
            with col1, st.container(border=True):
                card_head("Every rule that fires for this cart", f"{len(fits)} rules · sorted by confidence")
                t = fits.sort_values(["confidence", "lift"], ascending=False)
                rows = "".join(
                    f"<tr><td>{chips(r.antecedents)}</td><td class='arrow'>→</td>"
                    f"<td>{chips(r.consequent, 'then')}</td>"
                    f"<td>{bar_cell(r.confidence, 1, f'{r.confidence:.0%}', BLUE)}</td>"
                    f"<td class='n'>{r.lift:.2f}×</td></tr>" for r in t.itertuples())
                st.markdown("<div class='tbl-wrap' style='max-height:300px'><table class='nice'><thead><tr>"
                            "<th>Because the cart has</th><th></th><th>Recommend</th><th>Confidence</th>"
                            f"<th style='text-align:right'>Lift</th></tr></thead><tbody>{rows}</tbody></table></div>",
                            unsafe_allow_html=True)
        if len(matches):
            with col2, st.container(border=True):
                card_head("Sample of matching objects", f"5 of {len(matches):,} objects "
                          f"({len(matches) / len(sat):.1%} of the catalogue)")
                show_cols = {"OBJECT_NAME": "Object", "LAUNCH_YEAR": "Launched", "OWNER": "Owner",
                             "TYPE": "Type", "PERIGEE": "Perigee (km)"}
                st.dataframe(matches.sample(min(len(matches), 5), random_state=1)[list(show_cols)]
                             .rename(columns=show_cols), hide_index=True, width="stretch",
                             column_config={"Launched": st.column_config.NumberColumn(format="%d"),
                                            "Perigee (km)": st.column_config.NumberColumn(format="localized")})
