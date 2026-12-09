import streamlit as st

from dashboard import data, logic
from dashboard.components.maps import polygon_deck


def render():
    st.header("Historical events")
    df = data.load_walkforward()
    if df is None:
        st.warning("results/risk_walkforward is not in the repository yet.")
        return
    years = sorted(int(y) for y in df.year.unique())
    lo, hi = st.slider("Years", years[0], years[-1], (years[0], years[-1]))
    sub = df[(df.year >= lo) & (df.year <= hi)]
    st.subheader("Active cell-weeks per year")
    ya = logic.yearly_activity(sub)
    st.bar_chart(ya.set_index("year")["active_cell_weeks"])
    st.caption("An active cell-week = at least one qualifying MODIS (Terra) detection in a 0.25° cell during the following 7 days. "
               "FIRMS shows detections, not every fire.")
    st.subheader("Where activity concentrates")
    act = logic.activity_by_cell(sub)
    st.pydeck_chart(polygon_deck(logic.share_records(act), data.load_outline()))
    st.caption("Share of weeks with activity in each cell over the selected years (darker = more often).")
    st.subheader("Weekly timeline")
    wa = logic.weekly_activity(sub)
    st.line_chart(wa.set_index("date")["active_cells"])
