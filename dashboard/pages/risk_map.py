import pandas as pd
import streamlit as st

from dashboard import data, logic
from dashboard.components.maps import legend_html, polygon_deck


def render():
    st.header("Risk map")
    df = data.load_walkforward()
    if df is None:
        st.warning("results/risk_walkforward is not in the repository yet.")
        return
    years = sorted(int(y) for y in df.year.unique())
    best = int(df.groupby("year").y.sum().idxmax())
    year = st.selectbox("Year", years, index=years.index(best))
    ydf = df[df.year == year]
    peak = ydf.groupby("date").y.sum().idxmax()
    weeks = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in sorted(ydf.date.unique())]
    week = st.select_slider("Reference week", options=weeks, value=pd.Timestamp(peak).strftime("%Y-%m-%d"), key=f"week_{year}")
    mode = st.radio("Colour by", ["Forecast category", "Observed outcome (known only afterwards)"], horizontal=True)
    wk = ydf[ydf.date == pd.Timestamp(week)]
    records = logic.map_records(wk, "observed" if mode.startswith("Observed") else "forecast")
    st.pydeck_chart(polygon_deck(records, data.load_outline()))
    st.markdown(legend_html(), unsafe_allow_html=True)
    st.caption(f"Forecast for the 7 days after {week}, made with data up to that day by a model trained on EARLIER years only "
               "(out-of-sample). Cells are 0.25° summaries; the province outline is from geoBoundaries.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Cells by category")
        st.dataframe(logic.week_summary(wk))
    with c2:
        st.subheader("Ten highest probabilities")
        st.dataframe(logic.top_cells(wk))
