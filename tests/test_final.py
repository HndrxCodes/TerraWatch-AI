"""Tests for the final model pieces. SYNTHETIC data only (code tests, never results)."""
import json, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from test_features import synthetic, KW
from terrawatch.evaluation.risk import RISK_LABELS, risk_category, reliability_by_category
from terrawatch.evaluation.maps import plot_risk_map
from terrawatch.features.labels import SEASON, CELL_STATIC, CELL_HISTORY, build_cell_dataset, score_features
from terrawatch.intelligence import explainability as ex
from terrawatch.intelligence.prediction import final_feature_columns, fit_platt, make_bundle, predict, train_final, save_bundle, load_bundle
from terrawatch.preprocessing.gridded import save_matrix

ENV = ["rain_7d", "rain_30d", "rain_60d", "rain_90d", "dry_run", "sm_prev"]


def env_tables(grid, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2001-01-01", "2005-12-31")
    P = pd.DataFrame(rng.gamma(0.6, 6.0, (len(days), len(grid))), index=days, columns=grid.cell_id.values)
    S = pd.DataFrame(rng.uniform(0.3, 0.9, (60, len(grid))), index=pd.period_range("2001-01", periods=60, freq="M"), columns=grid.cell_id.values)
    return P, S


def test_risk_edges():
    p = [0.0, 0.049, 0.05, 0.149, 0.15, 0.29, 0.30, 0.49, 0.50, 1.0]
    assert list(risk_category(p)) == ["Low", "Low", "Moderate", "Moderate", "Elevated", "Elevated", "High", "High", "Very high", "Very high"]
    r = reliability_by_category(pd.DataFrame({"pc": p, "y": [0, 0, 0, 1, 0, 0, 1, 1, 1, 1]}))
    assert r.rows.sum() == 10 and list(r.category) == RISK_LABELS


def test_score_features_equal_training_features():
    det, grid, spec = synthetic()
    P, S = env_tables(grid)
    D = build_cell_dataset(det, grid, spec, precip=P, sm_monthly=S, **KW)
    dates = pd.to_datetime(np.sort(D.date.unique())[[5, 40, 90]])
    X = score_features(det, grid, spec, dates, P, S, data_start=KW["data_start"])
    cols = SEASON + CELL_STATIC + CELL_HISTORY + ENV
    m = D.merge(X, on=["date", "cell_id"], suffixes=("", "_s"))
    assert len(m) == len(X) == len(dates) * len(grid)
    for c in cols:
        assert np.allclose(m[c], m[c + "_s"]), f"training and scoring disagree on {c}"


def small_bundle():
    det, grid, spec = synthetic()
    P, S = env_tables(grid)
    D = build_cell_dataset(det, grid, spec, precip=P, sm_monthly=S, **KW)
    cols = final_feature_columns(D.columns)
    model = train_final(D, cols, n_estimators=20)
    platt = fit_platt(model.predict_proba(D[cols])[:, 1], D.y)
    return D, make_bundle(model, platt, cols, D, [2004, 2005], {"PR_AUC": 0.1}, [{"category": "Low", "observed_rate": 0.1}])


def test_bundle_roundtrip_and_guards():
    D, b = small_bundle()
    with tempfile.TemporaryDirectory() as d:
        save_bundle(b, Path(d) / "m.joblib")
        b2 = load_bundle(Path(d) / "m.joblib")
    out = predict(b2, D.head(60))
    assert out.fire_probability_7d.between(0, 1).all() and set(out.risk_category) <= set(RISK_LABELS)
    bad = D.head(5).copy(); bad.loc[bad.index[0], "rain_30d"] = np.nan
    for X in (bad, D.head(5).drop(columns=["rain_30d"])):
        try:
            predict(b2, X); raise AssertionError("must refuse missing inputs")
        except ValueError:
            pass
    assert b2["horizon_days"] == 7 and b2["model_version"] and b2["labels_through"]


def test_shap_helpers_without_shap():
    a = np.arange(12, dtype=float).reshape(4, 3)
    assert ex._class1([a * 0, a]).shape == (4, 3) and ex._class1(np.stack([a * 0, a], axis=2)).shape == (4, 3)
    sv = np.array([[0.30, -0.10, 0.05], [-0.2, -0.1, -0.3]])
    txt = ex.top_drivers(["rain_90d", "dry_run", "doy_sin"], sv, k=2)
    assert txt[0].startswith("rainfall, last 90 days (+0.30)") and "time of year (+0.05)" in txt[0]
    assert txt[1] == "no input raised the score"


def test_map_smoke():
    df = pd.DataFrame({"lat": [-2.1, -2.1, -2.4], "lon": [102.1, 102.4, 102.1],
                       "risk_category": ["Low", "High", "Very high"], "y": [0, 1, 1]})
    with tempfile.TemporaryDirectory() as d:
        plot_risk_map(df, Path(d) / "m.png", "t", None, "y")
        assert (Path(d) / "m.png").stat().st_size > 1000


def run(args, cwd):
    r = subprocess.run([sys.executable] + [str(a) for a in args], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, f"{args[0]} failed:\n{r.stdout[-1500:]}\n{r.stderr[-2500:]}"
    return r.stdout


def test_scripts_end_to_end_on_synthetic_data():
    det, grid, spec = synthetic()
    P, S = env_tables(grid)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "region.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [{
            "type": "Feature", "properties": {"shapeName": "South Sumatra"},
            "geometry": {"type": "Polygon", "coordinates": [[[102, -3], [103, -3], [103, -2], [102, -2], [102, -3]]]}}]}))
        fm = det.assign(satellite="Terra", confidence=80, type=0, acq_time="0530")
        fm["acq_date"] = fm.acq_date.dt.strftime("%Y-%m-%d")
        fm.to_csv(d / "fires.csv", index=False)
        pf, sf = save_matrix(P, d / "p.parquet"), save_matrix(S, d / "s.parquet")
        out = run([ROOT / "scripts/build_dataset.py", "--firms", d / "fires.csv", "--region", d / "region.geojson",
                   "--precip", pf, "--sm", sf, "--out", d / "data/features/cell_weekly.parquet"], d)
        data = next((d / "data/features").glob("cell_weekly.*"))
        run([ROOT / "scripts/train_model.py", "--data", data, "--region", d / "region.geojson", "--trees", 20,
             "--first-year", 2004, "--last-year", 2005, "--models", d / "models", "--results", d / "results"], d)
        for f in ("models/terrawatch_cells_v1.joblib", "results/reliability_by_category.csv", "results/per_year_metrics.csv",
                  "results/final_metrics.json", "results/fig_reliability_cells.png"):
            assert (d / f).exists(), f
        assert list((d / "results").glob("risk_walkforward.*")) and len(list((d / "results").glob("map_*.png"))) == 3
        run([ROOT / "scripts/generate_predictions.py", "--bundle", d / "models/terrawatch_cells_v1.joblib", "--firms", d / "fires.csv",
             "--region", d / "region.geojson", "--precip", pf, "--sm", sf, "--date", "2005-06-15", "--no-explain", "--out", d / "results"], d)
        pred = pd.read_csv(d / "results/predictions_2005-06-15.csv")
        assert len(pred) == len(grid) and pred.fire_probability_7d.between(0, 1).all()
        assert {"model_version", "generated_at_utc", "last_rain_date", "walk_forward_observed_rate", "in_training_period"} <= set(pred.columns)
        assert (d / "results/risk_map_2005-06-15.png").exists()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
