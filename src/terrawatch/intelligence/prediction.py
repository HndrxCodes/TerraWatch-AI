"""Final cell-level model: Random Forest + Platt calibration, saved as ONE bundle with its metadata (spec 10.10).

Honest use:
  * the probability is for >= 1 qualifying FIRMS detection in a 0.25 degree cell during the next 7 days;
    it is not an ignition forecast and not proof that a fire will or will not occur;
  * the final model is trained on ALL weeks, so its predictions for past dates are in-sample. Skill is only
    claimed from the walk-forward table (train on earlier years, predict the next one);
  * Platt scaling is fitted on those out-of-sample walk-forward predictions.
"""
import datetime as dt

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from ..evaluation.risk import RISK_EDGES, RISK_LABELS, risk_category
from ..evaluation.validation import _logit, rf_model
from ..features.labels import CELL_HISTORY, CELL_STATIC, SEASON

MODEL_VERSION = "cells-rf-v1"
ENV_COLUMNS = ["rain_7d", "rain_30d", "rain_60d", "rain_90d", "dry_run", "sm_prev"]
TARGET = ("at least one qualifying FIRMS MODIS detection (Terra, confidence >= 50, type 0) in the 0.25 degree cell "
          "during days t+1 ... t+7")
DATA_SOURCES = {
    "fire": "NASA FIRMS MODIS Collection 6.1 (Terra), confidence >= 50, type 0",
    "rain": "GPM IMERG Final Daily V07 (GPM_3IMERGDF), mean of 0.1 degree pixels per cell",
    "soil": "MERRA-2 M2TMNXLND V5.12.4, GWETPROF, monthly, 0.625x0.5 degree source cell per cell (no interpolation)",
}


def final_feature_columns(columns):
    missing = [c for c in ENV_COLUMNS if c not in columns]
    if missing:
        raise ValueError(f"Dataset lacks environmental columns {missing}: build it with --precip and --sm")
    return SEASON + CELL_STATIC + CELL_HISTORY + ENV_COLUMNS


def fit_platt(p, y):
    return LogisticRegression().fit(_logit(np.asarray(p, float)).reshape(-1, 1), np.asarray(y))


def train_final(D, cols, n_estimators=300, seed=0):
    return rf_model(n_estimators, seed).fit(D[cols], D.y)


def make_bundle(model, platt, cols, D, wf_years, metrics, reliability):
    return {
        "model_version": MODEL_VERSION, "model": model, "platt": platt, "features": list(cols),
        "horizon_days": 7, "target": TARGET, "data_sources": DATA_SOURCES,
        "risk_edges": RISK_EDGES, "risk_labels": RISK_LABELS,
        "reference_dates": [str(D.date.min().date()), str(D.date.max().date())],
        "labels_through": str((D.date.max() + dt.timedelta(days=7)).date()),
        "n_training_rows": int(len(D)), "walk_forward_years": [int(wf_years[0]), int(wf_years[-1])],
        "walk_forward_metrics": metrics, "reliability": reliability,
        "calibration": "Platt scaling fitted on walk-forward out-of-sample predictions",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "caveat": "Probability of satellite-detected fire activity, not of ignition. Past dates are in-sample.",
    }


def save_bundle(bundle, path):
    joblib.dump(bundle, path, compress=3)             # a Random Forest on ~150k rows is large; compression keeps it manageable


def load_bundle(path):
    return joblib.load(path)


def predict(bundle, X):
    feats = bundle["features"]
    missing = [c for c in feats if c not in X.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    if X[feats].isna().any().any():
        raise ValueError("Missing feature values: never impute with zeros, drop the affected cells/dates instead")
    p = bundle["model"].predict_proba(X[feats])[:, 1]
    pc = bundle["platt"].predict_proba(_logit(p).reshape(-1, 1))[:, 1]
    out = X[["date", "cell_id", "lat", "lon"]].copy()
    out["p_raw"] = p
    out["fire_probability_7d"] = pc
    out["risk_category"] = np.asarray(risk_category(pc, bundle["risk_edges"], bundle["risk_labels"])).astype(str)
    return out
