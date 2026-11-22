"""Shared look, data loaders and plain-language helpers for every dashboard page."""
import ast
import math
import re
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

OUT = Path(__file__).resolve().parents[2] / "outputs"   # repo root, whatever folder Streamlit was started from

# One accent for data, status colours only for risk level, neutrals for everything else.
# Night Tarmac: paint-white data on asphalt, one centre-line yellow, risk colours for risk only.
ACCENT = "#e9e5d6"           # road-paint white
ACCENT_2 = "#f4cf25"          # centre-line yellow: second vehicle when two are drawn together
HIGH = "#ff5040"
MEDIUM = "#ff9b2f"
INK, INK_2, MUTED = "#f1eee3", "#c2beaf", "#a39f93"
GRID, LINE, ROAD = "rgba(241,238,227,0.09)", "rgba(241,238,227,0.22)", "rgba(241,238,227,0.30)"
LEVEL_COLORS = {"high": HIGH, "medium": MEDIUM}
FONT = "Overpass, system-ui, -apple-system, 'Segoe UI', sans-serif"

TYPE_NAMES = {"crossing": "Crossing", "head_on": "Head-on", "rear_end": "Rear-end",
              "unsafe_lane_merge": "Unsafe lane merge"}
FACTOR_NAMES = {
    "ttc_capped": "Short time to collision", "closing_speed": "High closing speed",
    "distance": "Small gap", "max_decel": "Hard braking", "lateral_closing": "Sideways cut-in",
    "rel_speed": "Large speed difference", "heading_diff": "Conflicting directions",
    "speed_max": "High speed", "abs_lat": "Lateral offset", "density": "Dense traffic",
    "in_zone": "Inside the junction",
}
INTERVENTION_NAMES = {"slow_down": "Slow down 20%", "delay": "Delay 1 s"}
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from traffic_conflict.utils.config import get  # noqa: E402

TTC_DANGER = get("risk", "baseline", "ttc_threshold_s", default=1.5)
_levels = get("risk", "risk_levels", default={"low": 0.10, "medium": 0.30, "high": 0.60})
LEVEL_CUTS = {"medium": round(100 * _levels["medium"]), "high": round(100 * _levels["high"])}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Overpass:wght@400;500;600;700;800&family=Overpass+Mono:wght@400;500&display=swap');
:root {--mono: 'Overpass Mono', ui-monospace, Consolas, monospace; --paint: #f1eee3; --line: #f4cf25;}
html, body, [data-testid="stApp"] {font-family: 'Overpass', system-ui, sans-serif;}
[data-testid="stApp"], [data-testid="stAppViewContainer"] {
  background:
    radial-gradient(900px 620px at 88% -8%, rgba(244,207,37,0.075), transparent 62%),
    radial-gradient(760px 640px at -4% 104%, rgba(241,238,227,0.055), transparent 62%),
    radial-gradient(520px 420px at 55% 46%, rgba(255,90,74,0.030), transparent 70%),
    #151617;
  background-attachment: fixed;
}
[data-testid="stHeader"] {background: transparent;}
/* sidebar: smoked glass with the solid white edge line of a road */
[data-testid="stSidebar"] {background: rgba(10,11,12,0.66); -webkit-backdrop-filter: blur(24px); backdrop-filter: blur(24px);
  box-shadow: inset -2px 0 0 rgba(241,238,227,0.55); border-right: 7px solid rgba(10,11,12,0.66);}
::selection {background: #f4cf25; color: #1a1500;}
.block-container {padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1240px;}
h1 {font-family: 'Overpass', system-ui, sans-serif !important; font-size: 46px !important; font-weight: 800 !important;
    letter-spacing: -0.025em !important; line-height: 1.04 !important; padding-bottom: 0 !important; color: var(--paint);}
.sub {color: #c2beaf; font-size: 16.5px; line-height: 1.6; max-width: 68ch; margin: 16px 0 28px 0;}
.kpis {display: grid; grid-template-columns: repeat(var(--n), 1fr); border-radius: 16px; overflow: hidden; margin-bottom: 18px;
       background-color: rgba(30,31,33,0.55); background-image: linear-gradient(180deg, rgba(255,255,255,0.07), rgba(255,255,255,0.022));
       -webkit-backdrop-filter: blur(20px) saturate(1.2); backdrop-filter: blur(20px) saturate(1.2);
       border: 1px solid rgba(255,255,255,0.10); box-shadow: inset 0 1px 0 rgba(255,255,255,0.10), 0 14px 36px rgba(0,0,0,0.38);}
.kpi {padding: 18px 20px; border-left: 1px solid rgba(241,238,227,0.10); min-width: 0;}
.kpi:first-child {border-left: none;}
.kpi .l {font-family: var(--mono); font-size: 11.5px; font-weight: 500; letter-spacing: 0.1em; text-transform: uppercase; color: #a39f93;}
.kpi .v {font-size: 30px; font-weight: 800; letter-spacing: -0.02em; color: var(--paint); margin-top: 8px; line-height: 1.1;
         white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-variant-numeric: tabular-nums;}
.kpi.lead {background: linear-gradient(180deg, rgba(255,255,255,0.075), rgba(255,255,255,0.02)); box-shadow: inset 0 2px 0 #f4cf25;}
.kpi.lead .l {color: #c2beaf;}
.kpi.lead .n {color: #c2beaf;}
.kpi.lead .v {font-size: 40px; color: #f4cf25;}
/* danger figures read in red */
.kpi.danger .v, .kpi.lead.danger .v {color: #ff5a4a;}
.kpi.danger .l {color: #ff7060;}
.kpi.lead.danger {box-shadow: inset 0 2px 0 #ff5040, inset 0 44px 60px -48px rgba(255,80,64,0.30);}
.danger {color: #ff5a4a; font-weight: 700;}
.kpi .n {font-size: 13px; color: #a39f93; margin-top: 4px;}
.sec-t {font-size: 20px; font-weight: 700; letter-spacing: -0.01em; color: var(--paint); margin: 8px 0 0 0;}
.sec-f {font-size: 14.5px; color: #c2beaf; margin: 4px 0 10px 0;}
.pill {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12.5px;
       font-weight: 600; white-space: nowrap;}
.pill.high {background: rgba(255,80,64,0.18); color: #ff7060;}
.pill.medium {background: rgba(255,155,47,0.16); color: #ffd09a;}
.note {border-radius: 16px; padding: 16px 20px; font-size: 16px; color: #c2beaf; margin-bottom: 18px; line-height: 1.55;
       background-color: rgba(30,31,33,0.55); background-image: linear-gradient(180deg, rgba(255,255,255,0.07), rgba(255,255,255,0.022));
       -webkit-backdrop-filter: blur(20px) saturate(1.2); backdrop-filter: blur(20px) saturate(1.2);
       border: 1px solid rgba(255,255,255,0.10); box-shadow: inset 0 1px 0 rgba(255,255,255,0.10), 0 14px 36px rgba(0,0,0,0.38);}
.note b {font-weight: 700; color: var(--paint);}
[class*="st-key-panel"] {border-radius: 16px;
       background-color: rgba(30,31,33,0.55); background-image: linear-gradient(180deg, rgba(255,255,255,0.07), rgba(255,255,255,0.022));
       -webkit-backdrop-filter: blur(20px) saturate(1.2); backdrop-filter: blur(20px) saturate(1.2);
       border: 1px solid rgba(255,255,255,0.10) !important; box-shadow: inset 0 1px 0 rgba(255,255,255,0.10), 0 14px 36px rgba(0,0,0,0.38);}
/* page head with the junction scene */
.page-head {display: flex; align-items: center; justify-content: space-between; gap: 36px; margin-bottom: 22px;}
.page-head .head-copy {min-width: 0; flex: 1 1 auto;}
.scene {flex: none; width: 360px; height: 148px; position: relative; overflow: hidden; border-radius: 16px;
        background-color: rgba(30,31,33,0.55); background-image: linear-gradient(180deg, rgba(255,255,255,0.07), rgba(255,255,255,0.022));
        border: 1px solid rgba(255,255,255,0.10); box-shadow: inset 0 1px 0 rgba(255,255,255,0.10), 0 14px 36px rgba(0,0,0,0.38);}
.scene svg {display: block; width: 100%; height: 100%;}
.scene .road {fill: rgba(241,238,227,0.055);}
.scene .lane {fill: none; stroke: rgba(241,238,227,0.34); stroke-width: 1.5; stroke-dasharray: 7 9; animation: lane 1.1s linear infinite;}
.scene .car {fill: #f1eee3;}
.scene .car-b .car {fill: #c2beaf;}
.scene .car-a {animation: drive-x 6s linear infinite;}
.scene .car-b {animation: drive-y 6s linear infinite .9s;}
.scene .halo, .scene .ring {transform-box: fill-box; transform-origin: center; opacity: 0;}
.scene .halo {fill: rgba(255,80,64,0.16); animation: halo 6s ease-out infinite;}
.scene .ring {fill: none; stroke: #ff5040; stroke-width: 2; animation: ring 6s ease-out infinite;}
.scene .tag {font-family: var(--mono); font-size: 8.5px; letter-spacing: .12em; text-transform: uppercase; fill: #ff5a4a; paint-order: stroke; stroke: rgba(21,22,23,.95); stroke-width: 5px; stroke-linejoin: round; opacity: 0; animation: tag 6s ease-out infinite;}
@keyframes lane {to {stroke-dashoffset: -16;}}
@keyframes drive-x {from {transform: translateX(-40px);} to {transform: translateX(400px);}}
@keyframes drive-y {from {transform: translateY(-40px);} to {transform: translateY(190px);}}
@keyframes halo {0%, 40% {opacity: 0; transform: scale(.4);} 52% {opacity: 1; transform: scale(1);} 72%, 100% {opacity: 0; transform: scale(1.35);}}
@keyframes ring {0%, 42% {opacity: 0; transform: scale(.3);} 52% {opacity: .95; transform: scale(.75);} 70%, 100% {opacity: 0; transform: scale(1.5);}}
@keyframes tag {0%, 46% {opacity: 0;} 54%, 68% {opacity: 1;} 80%, 100% {opacity: 0;}}
@media (max-width: 1100px) {.scene {display: none;}}
@media (prefers-reduced-motion: reduce) {.scene * {animation: none !important;}}
[data-testid="stSidebar"] .brand {font-size: 17px; font-weight: 700; letter-spacing: -0.005em; color: var(--paint); margin: 0 0 3px 0;}
[data-testid="stSidebar"] .brand-s {font-size: 13px; color: #a39f93; margin-bottom: 10px;}
@media (max-width: 760px) {
  .kpis {grid-template-columns: 1fr 1fr;}
  .kpi {border-left: none; border-top: 1px solid rgba(241,238,227,0.10);}
  .kpi:nth-child(-n+2) {border-top: none;}
  .kpi:nth-child(even) {border-left: 1px solid rgba(241,238,227,0.10);}
}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


# ---------- data ----------
def scenes() -> list[str]:
    if not OUT.exists():
        return []
    return sorted(p.name for p in OUT.iterdir() if (p / "events.csv").exists())


def scene_label(name: str) -> str:
    base, _, seed = name.rpartition("_s")
    if base and seed.isdigit():
        return f"{base.replace('_', ' ').capitalize()} · seed {seed}"
    return name.replace("_", " ")


@st.cache_data
def load_events(scene: str) -> pd.DataFrame:
    ev = pd.read_csv(OUT / scene / "events.csv")
    ev["type_name"] = ev.conflict_type.map(TYPE_NAMES).fillna(ev.conflict_type.str.replace("_", " "))
    ev["reason"] = ev.summary.str.split(": ", n=1).str[-1].str.capitalize()
    ev["label"] = ev.apply(lambda r: f"Risk {r.risk_peak:.0f}% · {r.type_name} · at {fmt_time(r.t_peak)}"
                           f" · vehicles #{int(r.track_id_a)} and #{int(r.track_id_b)}", axis=1)
    return ev


@st.cache_data
def load_trajectories(scene: str) -> pd.DataFrame:
    return pd.read_csv(OUT / scene / "trajectories.csv")


@st.cache_data
def load_counterfactuals(scene: str) -> pd.DataFrame | None:
    path = OUT / scene / "counterfactuals.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def load_min_intervention(scene: str) -> pd.DataFrame | None:
    path = OUT / scene / "min_intervention.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def load_result(name: str) -> pd.DataFrame | None:
    """A table from evaluation/results/ (written by scripts/evaluate.py and compare_models.py)."""
    path = Path(__file__).resolve().parents[2] / "evaluation" / "results" / name
    return pd.read_csv(path, index_col=0) if path.exists() else None


def parse_factors(text: str) -> dict[str, float]:
    """factors is stored as a dict repr with np.float64(...) wrappers."""
    try:
        return {k: float(v) for k, v in ast.literal_eval(re.sub(r"np\.float64\(([^)]*)\)", r"\1", text)).items()}
    except (ValueError, SyntaxError):
        return {}


def current_scene() -> str | None:
    scene = st.session_state.get("scene")
    if not scene or not (OUT / scene / "events.csv").exists():
        st.info("No results yet. Run `scripts/run_video.py` or `scripts/run_simulation.py` first, "
                "then pick a scene in the sidebar.")
        st.stop()
    return scene


# ---------- formatting ----------
def fmt_time(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"


def fmt_ttc(v: float) -> str:
    return "—" if not math.isfinite(v) else f"{v:.1f} s"


def pill(level: str) -> str:
    return f'<span class="pill {level}">{level.capitalize()} risk</span>'


# ---------- layout pieces ----------
JUNCTION_SCENE = """<div class="scene" aria-hidden="true"><svg viewBox="0 0 360 148" preserveAspectRatio="xMidYMid slice" focusable="false">
<rect class="road" x="0" y="56" width="360" height="36"/><rect class="road" x="162" y="0" width="36" height="148"/>
<path class="lane" d="M0 74H156M204 74H360"/><path class="lane" d="M180 0V50M180 98V148"/>
<circle class="halo" cx="180" cy="74" r="36"/><circle class="ring" cx="180" cy="74" r="30"/>
<g class="car-a"><rect class="car" x="-16" y="67" width="32" height="14" rx="4"/></g>
<g class="car-b"><rect class="car" x="173" y="-16" width="14" height="32" rx="4"/></g>
<text class="tag" x="180" y="22" text-anchor="middle">conflict point</text></svg></div>"""


def header(title: str, subline: str, scene: bool = False):
    if scene:   # title + subline on the left, the animated junction illustration on the right
        st.markdown(f'<div class="page-head"><div class="head-copy"><h1>{title}</h1>'
                    f'<p class="sub">{subline}</p></div>{JUNCTION_SCENE}</div>', unsafe_allow_html=True)
        return
    st.title(title)
    st.markdown(f'<p class="sub">{subline}</p>', unsafe_allow_html=True)


def kpis(items: list[tuple[str, str, str]], lead: int = 0):
    """items: (label, value, note). lead: index of the figure that answers the page's question."""
    cells = "".join(
        f'<div class="kpi{" lead" if i == lead else ""}{" danger" if tone == "danger" else ""}"><div class="l">{l}</div>'
        f'<div class="v">{v}</div><div class="n">{n}</div></div>'
        for i, (l, v, n, *rest) in enumerate(items) for tone in [rest[0] if rest else ""])
    st.markdown(f'<div class="kpis" style="--n:{len(items)}">{cells}</div>', unsafe_allow_html=True)


def note(html: str):
    st.markdown(f'<div class="note">{html}</div>', unsafe_allow_html=True)


def section(title: str, finding: str = ""):
    st.markdown(f'<p class="sec-t">{title}</p>' + (f'<p class="sec-f">{finding}</p>' if finding else ""),
                unsafe_allow_html=True)


_panel_n = 0


def panel():
    """White bordered card; keys must be unique per run so count them."""
    global _panel_n
    _panel_n += 1
    return st.container(border=True, key=f"panel_{_panel_n}")


def chart(fig: go.Figure, height: int = 280, legend: bool = False, ygrid: bool = True):
    fig.update_layout(
        height=height, margin=dict(l=(fig.layout.meta or {}).get("left", 4), r=12, t=28 if legend else 8, b=4),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=INK_2), showlegend=legend,
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", title_text="", font_size=13),
        hoverlabel=dict(bgcolor="#303234", bordercolor=LINE, font=dict(family=FONT, size=13, color=INK)),
        bargap=0.22, hovermode="closest")
    fig.update_xaxes(automargin=True, showgrid=False, zeroline=False, linecolor=ROAD, ticks="", title_font_size=12,
                     title_font_color=MUTED)
    fig.update_yaxes(automargin=True, showgrid=ygrid, gridcolor=GRID, zeroline=False, showline=False, ticks="", title_font_size=12,
                     title_font_color=MUTED, nticks=6)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def ref_line(fig: go.Figure, x: float, text: str, color: str | None = None):
    fig.add_vline(x=x, line=dict(color=color or MUTED, width=1.5 if color else 1, dash="dash"))
    fig.add_annotation(x=x, y=1, yref="paper", text=text, showarrow=False, xanchor="left", xshift=4,
                       yanchor="top", font=dict(size=12, color=color or INK_2), bgcolor="rgba(21,22,23,0.9)")


def bar_list(labels, values, height: int = 240, suffix: str = "") -> go.Figure:
    """Sorted horizontal bars, one hue, value printed at the bar end."""
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=ACCENT,
                           text=[f"{v:,.0f}{suffix}" for v in values], textposition="outside",
                           cliponaxis=False, textfont=dict(color=INK, size=12),
                           hovertemplate="%{y}: %{x:,.0f}" + suffix + "<extra></extra>"))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=13, color=INK), ticksuffix="  ")
    fig.update_xaxes(showticklabels=False, range=[0, max(values) * 1.18 if len(values) else 1])
    fig.update_layout(meta={"left": 20 + 7 * max((len(str(l)) for l in labels), default=0)})
    return fig
