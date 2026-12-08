"""Dashboard tests with FAKE streamlit/pydeck modules (neither is installed in the test sandbox) and SYNTHETIC results.
They catch logic errors and missing-file crashes; they do not prove the real Streamlit rendering."""
import json, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd


class FakeSt:
    def __init__(self):
        self.calls, self.override = [], {}
    def __getattr__(self, name):
        def f(*a, **k):
            self.calls.append((name, a, k))
        return f
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def cache_data(self, *a, **k):
        return a[0] if a and callable(a[0]) else (lambda fn: fn)
    def selectbox(self, label, options, index=0, **k):
        return list(options)[index]
    def radio(self, label, options, index=0, **k):
        return self.override.get("radio", list(options)[index])
    def select_slider(self, label, options, value=None, **k):
        return value if value is not None else list(options)[0]
    def slider(self, label, min_value=None, max_value=None, value=None, **k):
        return value
    def columns(self, spec, **k):
        return [FakeSt() for _ in range(spec if isinstance(spec, int) else len(spec))]
    def called(self, name):
        return [c for c in self.calls if c[0] == name]


class FakePdk:
    class Layer:
        def __init__(self, kind, **kw): self.kind, self.kw = kind, kw
    class ViewState:
        def __init__(self, **kw): self.kw = kw
    class Deck:
        def __init__(self, layers=None, **kw): self.layers, self.kw = layers, kw


fake_st, fake_pdk = FakeSt(), FakePdk()
sys.modules["streamlit"], sys.modules["pydeck"] = fake_st, fake_pdk

from dashboard import logic, paths                                   # noqa: E402
from dashboard.pages import ai_insights, historical_events, limitations, overview, risk_map, trend_detective   # noqa: E402
from dashboard import app as dash_app                                # noqa: E402

CATS = ["Low", "Moderate", "Elevated", "High", "Very high"]


def make_results(root):
    res, cfg = root / "results", root / "config"
    (res / "trend").mkdir(parents=True), cfg.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for yr in (2014, 2015):
        for wk in range(3):
            for cid in range(6):
                p = float(rng.random() * 0.8)
                rows.append({"date": f"{yr}-09-{1 + 7 * wk:02d}", "cell_id": cid, "lat": -3 - 0.25 * (cid // 3), "lon": 103 + 0.25 * (cid % 3),
                             "year": yr, "y": int(rng.random() < p), "p_raw": p, "fire_probability_7d": p,
                             "risk_category": CATS[min(int(p * 5 / 0.8), 4)]})
    pd.DataFrame(rows).to_csv(res / "risk_walkforward.csv", index=False)
    pd.DataFrame({"category": CATS, "rows": [50, 20, 10, 6, 2], "mean_predicted": [.01, .08, .2, .4, .7], "observed_rate": [.01, .09, .22, .41, .7],
                  "share_of_rows": [.57, .23, .11, .07, .02]}).to_csv(res / "reliability_by_category.csv", index=False)
    pd.DataFrame({"year": [2014, 2015], "active_cell_weeks": [5, 9], "rows": [18, 18], "PR_AUC": [0.4, 0.6]}).to_csv(res / "per_year_metrics.csv", index=False)
    pd.Series({"rain_60d": 0.07, "days_since_fire": 0.06}, name="mean_abs_shap").to_csv(res / "shap_summary.csv")
    (res / "final_metrics.json").write_text(json.dumps({"PR_AUC": 0.52, "ROC_AUC": 0.91, "Brier_calibrated": 0.033, "Brier_base_rate": 0.048,
        "positive_rate": 0.05, "rows": 103873, "PR_AUC_cell_climatology": 0.21, "PR_AUC_persistence": 0.23, "years": [2010, 2024]}))
    pd.DataFrame({"cell_id": [1, 2], "fire_probability_7d": [0.3, 0.1], "risk_category": ["High", "Moderate"], "top_drivers": ["rain (+0.1)", "x"],
                  "reference_date": ["2024-12-31"] * 2, "model_version": ["v1"] * 2, "in_training_period": [True, True]}).to_csv(res / "predictions_2024-12-31.csv", index=False)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name in ("fig_reliability_cells.png", "fig_shap_cells.png", "trend/fig_trend.png"):
        fig = plt.figure(figsize=(1, 1)); fig.savefig(res / name); plt.close(fig)
    pd.DataFrame({"Series": ["Annual total"], "p-value": [0.91]}).to_csv(res / "trend" / "trend_table.csv", index=False)
    (cfg / "region.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    paths.RESULTS, paths.CONFIG = res, cfg


def test_logic_functions():
    from terrawatch.evaluation.risk import RISK_LABELS
    assert logic.RISK_LABELS == RISK_LABELS
    wk = pd.DataFrame({"cell_id": [1, 2, 3], "lat": [-3, -3, -3.25], "lon": [103, 103.25, 103], "fire_probability_7d": [0.6, 0.02, 0.2],
                       "risk_category": ["Very high", "Low", "Elevated"], "y": [1, 0, 1]})
    f, o = logic.map_records(wk, "forecast"), logic.map_records(wk, "observed")
    assert f[0]["color"][:3] == list(logic.CAT_RGB["Very high"]) and o[0]["color"][0] == 177 and o[1]["color"][0] == 235
    assert f[0]["prob_pct"] == "60%" and f[0]["observed"] == "yes" and len(f[0]["polygon"]) == 4
    s = logic.week_summary(wk)
    assert list(s.category) == CATS and s.set_index("category").loc["Very high", "active"] == 1
    t = logic.top_cells(wk, 2)
    assert list(t.cell_id) == [1, 3] and t.iloc[0]["probability_%"] == 60.0
    assert logic.ramp(0) == list(logic.CAT_RGB["Low"]) and logic.ramp(1) == list(logic.CAT_RGB["Very high"]) and logic.ramp(float("nan")) == logic.ramp(0)


def test_pages_render_with_results():
    with tempfile.TemporaryDirectory() as d:
        make_results(Path(d))
        for page in (overview, risk_map, trend_detective, ai_insights, historical_events, limitations):
            fake_st.calls.clear()
            page.render()
            assert fake_st.called("header") or fake_st.called("title")
            assert not fake_st.called("warning") or page is ai_insights, page.__name__          # only the in-sample notice may warn
        fake_st.calls.clear(); risk_map.render()
        deck = fake_st.called("pydeck_chart")[0][1][0]
        assert len(deck.layers[0].kw["data"]) == 6 and len(deck.layers) == 2          # 6 cells + province outline
        fake_st.calls.clear(); historical_events.render()
        assert len(fake_st.called("pydeck_chart")) == 1 and len(fake_st.called("bar_chart")) == 1
        fake_st.calls.clear(); trend_detective.render()
        assert len(fake_st.called("image")) == 1 and fake_st.called("dataframe")
        fake_st.calls.clear(); ai_insights.render()
        assert fake_st.called("warning") and len(fake_st.called("bar_chart")) >= 3        # in-sample warning + charts


def test_pages_do_not_crash_when_results_are_missing():
    with tempfile.TemporaryDirectory() as d:
        paths.RESULTS, paths.CONFIG = Path(d) / "results", Path(d) / "config"
        for page in (overview, risk_map, trend_detective, ai_insights, historical_events, limitations):
            fake_st.calls.clear(); page.render()


def test_app_routes_to_pages():
    with tempfile.TemporaryDirectory() as d:
        make_results(Path(d))
        for name in dash_app.PAGES:
            fake_st.override["radio"] = name
            fake_st.calls.clear(); dash_app.main()
            assert fake_st.called("set_page_config")
        fake_st.override.clear()


def test_export_region_script():
    feats = [{"type": "Feature", "properties": {"shapeName": "Riau"}, "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}},
             {"type": "Feature", "properties": {"shapeName": "South Sumatra"}, "geometry": {"type": "Polygon", "coordinates": [[[2, 2], [3, 2], [3, 3], [2, 2]]]}}]
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "adm1.geojson"
        src.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
        r = subprocess.run([sys.executable, str(ROOT / "scripts/export_region.py"), "--src", str(src), "--out", str(Path(d) / "c/region.geojson")], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        out = json.loads((Path(d) / "c/region.geojson").read_text())
        assert [f["properties"]["shapeName"] for f in out["features"]] == ["South Sumatra"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
