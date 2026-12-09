"""SHAP explanations of the Random Forest. They describe how inputs moved the MODEL's raw score (before Platt
calibration); they do not establish causes. Write "contributed to the model's elevated estimate", never "caused"."""
import numpy as np

FEATURE_LABELS = {
    "log_fire_7d": "fire detections in the cell, last 7 days", "log_fire_30d": "fire detections in the cell, last 30 days",
    "log_fire_90d": "fire detections in the cell, last 90 days", "log_fire_365d": "fire detections in the cell, last year",
    "days_since_fire": "days since the last detection in the cell",
    "rain_7d": "rainfall, last 7 days", "rain_30d": "rainfall, last 30 days", "rain_60d": "rainfall, last 60 days",
    "rain_90d": "rainfall, last 90 days", "dry_run": "consecutive dry days", "sm_prev": "soil wetness, previous month",
    "doy_sin": "time of year", "doy_cos": "time of year", "lat": "cell location (where activity is usual)",
    "lon": "cell location (where activity is usual)", "frac_inside": "share of the cell inside the province",
    "peat_frac": "peat-dominated share of the cell", "peat_mosaic_frac": "peat-in-soil-mosaic share of the cell",
}


def _class1(sv):
    """Normalise the different shapes SHAP returns to (rows, features) for the positive class."""
    if isinstance(sv, list):
        return np.asarray(sv[1])
    sv = np.asarray(sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv


def shap_matrix(model, X):
    import shap                                           # imported lazily: optional dependency
    return _class1(shap.TreeExplainer(model).shap_values(X, check_additivity=False))


def mean_abs_shap(cols, sv):
    import pandas as pd
    return pd.Series(np.abs(sv).mean(axis=0), index=list(cols)).sort_values(ascending=False)


def top_drivers(cols, sv, k=3):
    """Per row: the k inputs that pushed the score UP the most, as a short text."""
    out = []
    for row in np.asarray(sv):
        order = np.argsort(-row)[:k]
        out.append("; ".join(f"{FEATURE_LABELS.get(cols[j], cols[j])} ({row[j]:+.2f})" for j in order if row[j] > 0) or "no input raised the score")
    return out
