import streamlit as st

from dashboard import data
from dashboard.components.maps import legend_html


def render():
    st.title("TerraWatch AI")
    st.caption("NASA Space Apps 2026 Jakarta · Be An Earth System Trend Detective · South Sumatra prototype")
    st.markdown("**What is changing, where is it changing, why does it matter, and what might happen next?** "
                "TerraWatch AI links NASA rainfall, soil wetness and satellite fire detections to estimate, for every 0.25° cell, "
                "the chance of **at least one satellite-detected fire in the next 7 days**.")
    m = data.load_json("final_metrics.json")
    if m is None:
        st.warning("Model results are not in the repository yet (results/final_metrics.json).")
    else:
        st.subheader(f"Out-of-sample skill, {m['years'][0]}-{m['years'][1]} (each year predicted from earlier years only)")
        a, b, c, d = st.columns(4)
        a.metric("PR-AUC", f"{m['PR_AUC']:.2f}", f"no skill = {m['positive_rate']:.2f}", delta_color="off")
        b.metric("ROC-AUC", f"{m['ROC_AUC']:.2f}")
        c.metric("Brier score", f"{m['Brier_calibrated']:.3f}", f"always guessing the base rate = {m['Brier_base_rate']:.3f}", delta_color="off")
        d.metric("Cell-weeks tested", f"{m['rows']:,}")
        st.caption(f"Reference points: previous-week persistence PR-AUC {m['PR_AUC_persistence']:.2f}; each cell's own seasonal history "
                   f"{m['PR_AUC_cell_climatology']:.2f}.")
    rel = data.load_csv("reliability_by_category.csv")
    if rel is not None:
        st.subheader("How often activity really followed each category")
        st.markdown(legend_html(), unsafe_allow_html=True)
        r = rel.copy()
        r["mean_predicted"] = (100 * r.mean_predicted).round(1)
        r["observed_rate"] = (100 * r.observed_rate).round(1)
        r["share_of_rows"] = (100 * r.share_of_rows).round(1)
        st.dataframe(r.rename(columns={"mean_predicted": "predicted_%", "observed_rate": "observed_%", "share_of_rows": "share_of_cell_weeks_%"}))
        st.caption("Categories are provisional display classes, not validated operational thresholds. Observed = at least one detection in the next 7 days.")
    st.info("This is a probability of **satellite-detected fire activity**, not of ignition, and not proof that a fire will or will not happen. "
            "See the Limitations page.")
