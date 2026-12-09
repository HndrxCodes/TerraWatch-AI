"""TerraWatch AI dashboard. Run from the repo root:  streamlit run app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from dashboard.pages import ai_insights, historical_events, limitations, overview, risk_map, trend_detective

PAGES = {"Overview": overview, "Risk map": risk_map, "Trend Detective": trend_detective,
         "AI insights": ai_insights, "Historical events": historical_events, "Limitations": limitations}


def main():
    st.set_page_config(page_title="TerraWatch AI", layout="wide")
    page = st.radio("Page", list(PAGES), horizontal=True, label_visibility="collapsed")
    PAGES[page].render()


if __name__ == "__main__":
    main()
