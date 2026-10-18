"""Original vs modified scenario and risk reduction."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

scene = st.session_state.get("scene")
path = Path("outputs") / str(scene) / "counterfactuals.csv"
if not path.exists():
    st.info("Pick a scene on the main page first.")
    st.stop()
cf = pd.read_csv(path)
st.title("What could have reduced the risk?")
long = cf.melt(id_vars=["event_id", "intervention"], value_vars=["risk_before", "risk_after"],
               var_name="when", value_name="risk")
st.plotly_chart(px.bar(long, x="event_id", y="risk", color="when", barmode="group",
                       facet_row="intervention"), width="stretch")
best = cf.loc[cf.groupby("event_id").reduction_pct.idxmax()]
st.dataframe(best[["event_id", "vehicle", "intervention", "params", "risk_before",
                   "risk_after", "reduction_pct"]], width="stretch")
