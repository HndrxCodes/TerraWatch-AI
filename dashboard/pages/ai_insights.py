import streamlit as st

from dashboard import data


def render():
    st.header("AI insights")
    m = data.load_json("final_metrics.json")
    if m:
        st.subheader("Does the model beat simple rules?")
        st.bar_chart({"PR-AUC": {"TerraWatch model": m["PR_AUC"], "Cell's own seasonal history": m["PR_AUC_cell_climatology"],
                                 "Persistence (fire last week)": m["PR_AUC_persistence"], "No skill (base rate)": m["positive_rate"]}})
        st.caption("Out-of-sample, walk-forward. PR-AUC suits rare events: a model with no skill scores the base rate.")
    per_year = data.load_csv("per_year_metrics.csv")
    if per_year is not None:
        st.subheader("Skill varies strongly between years")
        st.bar_chart(per_year.set_index("year")["PR_AUC"])
        st.dataframe(per_year)
        st.caption("Quiet years have few active cell-weeks, so absolute precision stays low even when the model beats chance.")
    img = data.image_path("fig_reliability_cells.png")
    if img:
        st.subheader("Reliability")
        st.image(img, caption="Dots near the dotted line mean predicted probabilities match observed frequencies (out-of-sample).")
    shap_tab = data.load_csv("shap_summary.csv", index_col=0)
    if shap_tab is not None:
        st.subheader("Which inputs move the model score?")
        st.bar_chart(shap_tab["mean_abs_shap"])
        st.caption("Mean |SHAP| explains the MODEL's behaviour, not physical causes. Rainfall over 30-90 days and the time since the "
                   "last detection in a cell matter most.")
        shap_img = data.image_path("fig_shap_cells.png")
        if shap_img:
            st.image(shap_img)
    pred = data.load_latest_predictions()
    if pred is not None:
        st.subheader("Latest per-cell estimate with drivers")
        if "in_training_period" in pred.columns and bool(pred["in_training_period"].iloc[0]):
            st.warning("This date lies inside the training period, so these numbers are in-sample: use them to see the format, not as skill.")
        cols = [c for c in ["cell_id", "fire_probability_7d", "risk_category", "top_drivers", "reference_date", "model_version"] if c in pred.columns]
        st.dataframe(pred.sort_values("fire_probability_7d", ascending=False)[cols].head(15))
        st.caption("Drivers list the inputs that pushed the score up. They contributed to the model's estimate; they did not cause a fire.")
