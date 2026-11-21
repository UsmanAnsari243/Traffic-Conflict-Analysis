"""Streamlit dashboard. Run with: streamlit run dashboard/app.py"""
import streamlit as st

from components import ui

st.set_page_config(page_title="Traffic Conflict Analysis", layout="wide")
ui.inject_css()

pages = [
    st.Page("pages/0_Overview.py", title="Overview", icon=":material/space_dashboard:", default=True),
    st.Page("pages/1_Video_Analysis.py", title="Event explorer", icon=":material/search:", url_path="events"),
    st.Page("pages/4_Hotspots.py", title="Hotspots", icon=":material/location_on:", url_path="hotspots"),
    st.Page("pages/3_Counterfactuals.py", title="What-if analysis", icon=":material/alt_route:", url_path="what-if"),
    st.Page("pages/2_Simulation_Scenarios.py", title="Compare scenarios", icon=":material/compare_arrows:", url_path="scenarios"),
    st.Page("pages/5_Model_Evidence.py", title="Model evidence", icon=":material/verified:", url_path="evidence"),
]
nav = st.navigation(pages)

with st.sidebar:
    st.markdown('<p class="brand">Traffic Conflict Analysis</p>'
                '<p class="brand-s">Spots near misses before they become crashes</p>', unsafe_allow_html=True)
    scenes = ui.scenes()
    if scenes:
        if st.session_state.get("scene") not in scenes:
            st.session_state.scene = scenes[0]
        st.selectbox("Scene", scenes, key="scene", format_func=ui.scene_label,
                     help="A recorded video or simulation run that has been analysed.")
    with st.expander("What the terms mean"):
        st.markdown(
            "**Conflict event** — two road users on course to hit each other. "
            "Flagged before anything happens, so no crash is needed.\n\n"
            "**Risk score** — how likely the model thinks the encounter is a real near miss, 0–100%. "
            f"{ui.LEVEL_CUTS['medium']}% or more is *medium*, {ui.LEVEL_CUTS['high']}% or more is *high*. "
            "The score is calibrated: 60% means about 6 in 10 such moments really were near misses.\n\n"
            f"**Time to collision (TTC)** — seconds until they would hit if nobody braked or steered. "
            f"Under {ui.TTC_DANGER} s is dangerous.\n\n"
            "**Conflict types** — crossing paths, head-on, rear-end, or an unsafe lane merge.\n\n"
            "**What-if analysis** — the event replayed with one vehicle slowed by 20% or delayed by 1 s, "
            "to see whether that would have defused it.")

nav.run()
