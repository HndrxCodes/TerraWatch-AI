"""Cached loaders. Every loader returns None when its file is missing, so a page can explain what is missing."""
import json

import streamlit as st

from dashboard import logic, paths


@st.cache_data(show_spinner=False)
def load_walkforward():
    p = logic.find_table(paths.RESULTS, "risk_walkforward")
    return logic.read_table(p) if p else None


@st.cache_data(show_spinner=False)
def load_csv(name, index_col=None):
    import pandas as pd
    p = paths.RESULTS / name
    return pd.read_csv(p, index_col=index_col) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_json(name):
    p = paths.RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_outline():
    p = paths.CONFIG / "region.geojson"
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_latest_predictions():
    files = sorted(paths.RESULTS.glob("predictions_*.csv"))
    return logic.read_table(files[-1]) if files else None


def image_path(name):
    p = paths.RESULTS / name
    return str(p) if p.exists() else None
