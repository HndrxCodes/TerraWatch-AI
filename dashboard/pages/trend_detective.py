import streamlit as st

from dashboard import paths

# Figures already committed by the Space Apps submission live in results/figures/ (older layout: results/trend/).
FIGURES = [
    ("fig_trend.png", "What is changing? Annual and dry-season rainfall with Sen's slope"),
    ("fig_anomaly.png", "Unusually dry months (robust z-score)"),
    ("fig_dryspell.png", "Longest dry spell per year"),
    ("fig_fire_link.png", "How much? Aug-Oct rainfall vs fire detections"),
    ("fig_fire_density_province.png", "Where? Fire detections inside South Sumatra"),
]


def _folder():
    for name in ("figures", "trend"):
        p = paths.RESULTS / name
        if p.exists():
            return p
    return paths.RESULTS / "figures"


def render():
    st.header("Trend Detective")
    st.markdown("The four challenge questions: **what** is changing, **where**, **how much**, and is it **statistically significant**? "
                "Regional analysis from the Space Apps submission (GPM IMERG rainfall, FIRMS MODIS Terra detections, 2001-2024).")
    a, b = st.columns(2)
    with a:
        st.markdown("**What changed?**  \nNo significant long-term trend in rainfall (Mann-Kendall p = 0.91). Dry extremes stand out.")
        st.markdown("**Where?**  \nFire detections cluster in space: 37% of detections fall in 10% of the cells.")
    with b:
        st.markdown("**How much?**  \nSen's slope +1.7 mm/yr (95% CI -29 to +25); dry spells up to 35 days.")
        st.markdown("**Significant?**  \nTrend: no. Dry years vs fire: yes. Aug-Oct rainfall vs fire detections, Spearman rho = -0.92 over 24 years "
                    "(p < 0.001; province-only check -0.91). 42% of all detections fell in three years (2006, 2015, 2019).")
    st.caption("Numbers as reported in the submission. Correlation is not causation, and a rainfall trend that is not significant "
               "does not mean dry extremes do not matter.")
    folder = _folder()
    table = folder / "trend_table.csv"
    if table.exists():
        import pandas as pd
        st.subheader("Trend tests (Mann-Kendall and Sen's slope)")
        st.dataframe(pd.read_csv(table))
    shown = False
    for name, caption in FIGURES:
        p = folder / name
        if p.exists():
            st.image(str(p), caption=caption)
            shown = True
    if not shown:
        st.info("The submission figures were not found in results/figures/.")
