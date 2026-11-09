"""Shared look, data loaders and plain-language helpers for every dashboard page."""
import ast
import math
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

OUT = Path(__file__).resolve().parents[2] / "outputs"   # repo root, whatever folder Streamlit was started from

# One accent for data, status colours only for risk level, neutrals for everything else.
ACCENT = "#d6d4dc"           # ice silver
ACCENT_2 = "#f0a020"          # marigold: second vehicle when two are drawn together
HIGH = "#ef5a42"
MEDIUM = "#f0a020"
INK, INK_2, MUTED = "#e7e6e9", "#c3bfca", "#9a93a3"
GRID, LINE, ROAD = "rgba(231,230,233,0.10)", "rgba(231,230,233,0.20)", "rgba(231,230,233,0.28)"
LEVEL_COLORS = {"high": HIGH, "medium": MEDIUM}
FONT = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"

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
TTC_DANGER = 1.5      # configs/risk.yaml baseline.ttc_threshold_s
LEVEL_CUTS = {"medium": 60, "high": 80}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600&display=swap');
:root {--serif: 'Fraunces', Georgia, 'Times New Roman', serif;}
[data-testid="stApp"], [data-testid="stAppViewContainer"] {
  background:
    repeating-linear-gradient(90deg, rgba(231,230,233,0.03) 0 1px, transparent 1px 180px),
    radial-gradient(560px 460px at 84% 12%, rgba(240,160,32,0.20), transparent 68%),
    radial-gradient(360px 300px at 68% 30%, rgba(247,183,51,0.10), transparent 70%),
    radial-gradient(640px 520px at 96% 62%, rgba(120,60,130,0.28), transparent 70%),
    #1a0c20;
  background-attachment: fixed;
}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {
  background:
    radial-gradient(280px 240px at 18% 108%, rgba(240,160,32,0.22), transparent 70%),
    linear-gradient(185deg, #24102b 0%, #12060f 100%);
}
::selection {background: rgba(240,160,32,0.45); color: #1a0c20;}
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1240px;}
h1 {font-family: var(--serif) !important; font-size: 40px !important; font-weight: 500 !important;
    letter-spacing: -0.015em !important; line-height: 1.1 !important; padding-bottom: 0 !important; color: #f3f1f5;}
h1::after {content: ""; display: block; width: 56px; height: 3px; margin-top: 14px; border-radius: 2px;
           background: linear-gradient(90deg, #f7b733, #f0a020 60%, transparent);}
.eyebrow {font-size: 11.5px; font-weight: 600; letter-spacing: 0.22em; text-transform: uppercase; color: #f0a020;
          margin: 0 0 8px 0;}
.sub {color: #c3bfca; font-size: 16px; line-height: 1.6; max-width: 70ch; margin: 14px 0 26px 0;}
.kpis {display: grid; grid-template-columns: repeat(var(--n), 1fr); background: rgba(42,21,49,0.72);
       backdrop-filter: blur(10px); border: 1px solid rgba(231,230,233,0.12); border-radius: 14px;
       margin-bottom: 18px; box-shadow: 0 2px 10px rgba(0,0,0,.35);}
.kpi {padding: 16px 20px; border-left: 1px solid rgba(231,230,233,0.12); min-width: 0;}
.kpi:first-child {border-left: none;}
.kpi .l {font-size: 11.5px; font-weight: 600; letter-spacing: 0.14em; text-transform: uppercase; color: #b4aebd;}
.kpi .v {font-family: var(--serif); font-size: 30px; font-weight: 500; letter-spacing: -0.01em; color: #e7e6e9; margin-top: 4px; line-height: 1.2;
         white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.kpi.lead {background: linear-gradient(150deg, #3a1d40 0%, #22102a 100%); border-radius: 14px 0 0 14px;}
.kpi.lead .l {color: #f0a020;}
.kpi.lead .n {color: rgba(231,230,233,0.72);}
.kpi.lead .v {font-size: 40px; color: #f7b733;}
.kpi .n {font-size: 13px; color: #9a93a3; margin-top: 2px;}
.sec-t {font-family: var(--serif); font-size: 22px; font-weight: 500; letter-spacing: -0.005em; color: #f3f1f5; margin: 8px 0 0 0;}
.sec-f {font-size: 14.5px; color: #b4aebd; margin: 3px 0 8px 0;}
.pill {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12px;
       font-weight: 500; white-space: nowrap;}
.pill.high {background: rgba(239,90,66,0.22); color: #ffb3a3;}
.pill.medium {background: rgba(240,160,32,0.22); color: #ffd488;}
.note {background: rgba(42,21,49,0.72); border: 1px solid rgba(231,230,233,0.12); border-radius: 14px;
       padding: 14px 18px; font-size: 15px; color: #e7e6e9; margin-bottom: 18px; line-height: 1.55;
       border-left: 4px solid #f0a020;}
.note b {font-weight: 600;}
[class*="st-key-panel"] {background: rgba(42,21,49,0.72); border-radius: 14px;}
[data-testid="stSidebar"] .brand {font-family: var(--serif); font-size: 21px; font-weight: 500; letter-spacing: -0.01em; color: #e7e6e9; margin: 0 0 2px 0;}
[data-testid="stSidebar"] .brand-s {font-size: 13px; color: rgba(231,230,233,0.64); margin-bottom: 8px;}
@media (max-width: 760px) {
  .kpis {grid-template-columns: 1fr 1fr;}
  .kpi {border-left: none; border-top: 1px solid rgba(231,230,233,0.12);}
  .kpi:nth-child(-n+2) {border-top: none;}
  .kpi:nth-child(even) {border-left: 1px solid rgba(231,230,233,0.12);}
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
def header(title: str, subline: str):
    st.markdown('<p class="eyebrow">Traffic conflict analysis</p>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="sub">{subline}</p>', unsafe_allow_html=True)


def kpis(items: list[tuple[str, str, str]], lead: int = 0):
    """items: (label, value, note). lead: index of the figure that answers the page's question."""
    cells = "".join(
        f'<div class="kpi{" lead" if i == lead else ""}"><div class="l">{l}</div>'
        f'<div class="v">{v}</div><div class="n">{n}</div></div>'
        for i, (l, v, n) in enumerate(items))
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
        hoverlabel=dict(bgcolor="#2a1531", bordercolor=LINE, font=dict(family=FONT, size=13, color=INK)),
        bargap=0.22, hovermode="closest")
    fig.update_xaxes(automargin=True, showgrid=False, zeroline=False, linecolor=ROAD, ticks="", title_font_size=12,
                     title_font_color=MUTED)
    fig.update_yaxes(automargin=True, showgrid=ygrid, gridcolor=GRID, zeroline=False, showline=False, ticks="", title_font_size=12,
                     title_font_color=MUTED, nticks=6)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def ref_line(fig: go.Figure, x: float, text: str):
    fig.add_vline(x=x, line=dict(color=MUTED, width=1, dash="dash"))
    fig.add_annotation(x=x, y=1, yref="paper", text=text, showarrow=False, xanchor="left", xshift=4,
                       yanchor="top", font=dict(size=12, color=INK_2), bgcolor="rgba(26,12,32,0.9)")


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
