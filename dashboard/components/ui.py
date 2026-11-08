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
ACCENT = "#4a2752"           # deep aubergine
ACCENT_2 = "#f0a020"          # marigold: second vehicle when two are drawn together
HIGH = "#d4462f"
MEDIUM = "#f0a020"
INK, INK_2, MUTED = "#26132b", "#57475b", "#6c5f70"
GRID, LINE, ROAD = "#e6e1e8", "#d9d2dc", "#cfc8d2"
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
[data-testid="stApp"], [data-testid="stAppViewContainer"] {
  background:
    repeating-linear-gradient(90deg, rgba(38,19,43,0.045) 0 1px, transparent 1px 180px),
    radial-gradient(560px 460px at 84% 12%, rgba(242,140,30,0.38), transparent 68%),
    radial-gradient(360px 300px at 68% 30%, rgba(247,183,51,0.26), transparent 70%),
    radial-gradient(640px 520px at 96% 62%, rgba(58,29,64,0.26), transparent 70%),
    radial-gradient(520px 420px at 52% 98%, rgba(242,118,42,0.20), transparent 70%),
    #e7e6e9;
  background-attachment: fixed;
}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {
  background:
    radial-gradient(280px 240px at 18% 108%, rgba(240,160,32,0.34), transparent 70%),
    linear-gradient(185deg, #3a1d40 0%, #1f0d24 100%);
}
::selection {background: rgba(240,160,32,0.35); color: #26132b;}
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1240px;}
h1 {font-size: 26px !important; font-weight: 650 !important; letter-spacing: 0 !important; padding-bottom: 0 !important;
    color: #26132b;}
.sub {color: #57475b; font-size: 15px; margin: 2px 0 22px 0;}
.kpis {display: grid; grid-template-columns: repeat(var(--n), 1fr); background: rgba(255,255,255,0.62);
       backdrop-filter: blur(10px); border: 1px solid rgba(38,19,43,0.10); border-radius: 14px;
       margin-bottom: 18px; box-shadow: 0 1px 2px rgba(38,19,43,.05), 0 2px 8px rgba(38,19,43,.05);}
.kpi {padding: 16px 20px; border-left: 1px solid rgba(38,19,43,0.10); min-width: 0;}
.kpi:first-child {border-left: none;}
.kpi .l {font-size: 13px; color: #57475b;}
.kpi .v {font-size: 24px; font-weight: 600; color: #26132b; margin-top: 4px; line-height: 1.2;
         white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.kpi.lead {background: linear-gradient(150deg, #3a1d40 0%, #22102a 100%); border-radius: 14px 0 0 14px;}
.kpi.lead .l, .kpi.lead .n {color: rgba(244,238,245,0.7);}
.kpi.lead .v {font-size: 32px; color: #f7b733;}
.kpi .n {font-size: 13px; color: #6c5f70; margin-top: 2px;}
.sec-t {font-size: 16px; font-weight: 600; color: #26132b; margin: 0;}
.sec-f {font-size: 14px; color: #57475b; margin: 2px 0 6px 0;}
.pill {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12px;
       font-weight: 500; white-space: nowrap;}
.pill.high {background: #fbe2da; color: #8c2513;}
.pill.medium {background: #fcefd1; color: #7a4a00;}
.note {background: rgba(255,255,255,0.62); border: 1px solid rgba(38,19,43,0.10); border-radius: 14px;
       padding: 14px 18px; font-size: 15px; color: #26132b; margin-bottom: 18px; line-height: 1.55;
       border-left: 4px solid #f0a020;}
.note b {font-weight: 600;}
[class*="st-key-panel"] {background: rgba(255,255,255,0.62); border-radius: 14px;}
[data-testid="stSidebar"] .brand {font-size: 15px; font-weight: 650; color: #f4eef5; margin: 0 0 2px 0;}
[data-testid="stSidebar"] .brand-s {font-size: 13px; color: rgba(244,238,245,0.64); margin-bottom: 8px;}
@media (max-width: 760px) {
  .kpis {grid-template-columns: 1fr 1fr;}
  .kpi {border-left: none; border-top: 1px solid rgba(38,19,43,0.10);}
  .kpi:nth-child(-n+2) {border-top: none;}
  .kpi:nth-child(even) {border-left: 1px solid rgba(38,19,43,0.10);}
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
        hoverlabel=dict(bgcolor="white", bordercolor=LINE, font=dict(family=FONT, size=13, color=INK)),
        bargap=0.22, hovermode="closest")
    fig.update_xaxes(automargin=True, showgrid=False, zeroline=False, linecolor=ROAD, ticks="", title_font_size=12,
                     title_font_color=MUTED)
    fig.update_yaxes(automargin=True, showgrid=ygrid, gridcolor=GRID, zeroline=False, showline=False, ticks="", title_font_size=12,
                     title_font_color=MUTED, nticks=6)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def ref_line(fig: go.Figure, x: float, text: str):
    fig.add_vline(x=x, line=dict(color=MUTED, width=1, dash="dash"))
    fig.add_annotation(x=x, y=1, yref="paper", text=text, showarrow=False, xanchor="left", xshift=4,
                       yanchor="top", font=dict(size=12, color=INK_2), bgcolor="rgba(255,255,255,0.9)")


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
