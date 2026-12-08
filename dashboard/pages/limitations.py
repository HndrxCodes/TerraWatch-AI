import streamlit as st


def render():
    st.header("Limitations and sources")
    st.markdown("""
**What the number means.** The probability is for at least one qualifying FIRMS detection (MODIS Terra, confidence ≥ 50, vegetation-fire type)
in a 0.25° cell during the next 7 days. It is not an ignition forecast and not a guarantee.

**Honest limits**
- FIRMS is not ground truth: not every fire is detected and no detection does not prove no fire.
- Cells are summaries. Rainfall comes from 0.1° pixels, soil wetness from a 0.625°×0.5° reanalysis (neighbouring cells share values), so spatial detail is limited.
- Correlation is not causation, and SHAP explains the model, not causes.
- Skill differs a lot between years, and precision in quiet years is low.
- Probabilities for past dates inside the training period are in-sample. Skill is claimed only from the walk-forward results.
- Calibration was fitted across years, so real forecast calibration may be slightly worse.
- Not included yet: SMAP, MODIS vegetation, GEOS-FP forecasts and near-real-time inputs (IMERG Early/Late, FIRMS NRT).

**Data**
- NASA GPM IMERG Final Daily V07 (rain), NASA MERRA-2 M2TMNXLND V5.12.4 (soil wetness), NASA FIRMS MODIS C6.1 (Terra).
- geoBoundaries (province outline), not NASA.
- Peatland: Greifswald Mire Centre (2022), Global Peatland Map 2.0, CC BY-NC-SA 4.0. Used in experiments, not in the final model.
""")
