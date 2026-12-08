import streamlit as st

from dashboard import data, paths

FIGURES = [
    ("fig_trend.png", "What is changing? Annual and dry-season rainfall with Sen's slope"),
    ("fig_anomaly.png", "Unusually dry months (robust z-score)"),
    ("fig_dryspell.png", "Longest dry spell per year"),
    ("fig_fire_link.png", "How much? Aug-Oct rainfall vs fire detections"),
    ("fig_fire_density_province.png", "Where? Fire detections inside South Sumatra"),
    ("fig_fire_trend.png", "Where is activity changing? Per-cell Sen's slope"),
]


def render():
    st.header("Trend Detective")
    st.markdown("The four challenge questions: **what** is changing, **where**, **how much**, and is it **statistically significant**? "
                "These are the regional results of the Space Apps submission (GPM IMERG rainfall and FIRMS MODIS detections, 2001-2024).")
    folder = paths.RESULTS / "trend"
    table = folder / "trend_table.csv"
    shown = False
    if table.exists():
        import pandas as pd
        st.subheader("Trend tests (Mann-Kendall and Sen's slope)")
        st.dataframe(pd.read_csv(table))
        shown = True
    for name, caption in FIGURES:
        p = folder / name
        if p.exists():
            st.image(str(p), caption=caption)
            shown = True
    if not shown:
        st.info("The trend tables and figures have not been exported to results/trend/ yet.")
    st.caption("Correlation is not causation. A long-term rainfall trend that is not significant does not mean dry extremes do not matter.")
