"""Risk per cell for one reference date, with model version, data freshness, calibrated uncertainty and SHAP drivers.

Usage: python scripts/generate_predictions.py --firms <fires.csv> --region config/region.geojson \
         --precip data/processed/cell_precip_daily.parquet --sm data/processed/cell_sm_monthly.parquet [--date 2024-12-31]
WARNING: a date inside the training period is IN-SAMPLE. Use results/risk_walkforward for any claim about skill.
"""
import argparse, sys, datetime as dt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from terrawatch.evaluation.maps import plot_risk_map
from terrawatch.features.labels import score_features
from terrawatch.ingestion.firms import load_firms
from terrawatch.intelligence import explainability as ex
from terrawatch.intelligence.prediction import load_bundle, predict
from terrawatch.preprocessing.gridded import load_matrix
from terrawatch.preprocessing.spatial import build_grid, load_polygons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="models/trained/terrawatch_cells_v1.joblib")
    ap.add_argument("--firms", required=True)
    ap.add_argument("--region", default="config/region.geojson")
    ap.add_argument("--precip", required=True)
    ap.add_argument("--sm", required=True)
    ap.add_argument("--date", default=None, help="reference date; default = latest day with rain and fire data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-explain", action="store_true")
    a = ap.parse_args()

    bundle = load_bundle(a.bundle)
    det = load_firms(a.firms)
    polys = load_polygons(a.region)
    grid, spec = build_grid(polys)
    precip, sm = load_matrix(a.precip)[list(grid.cell_id)], load_matrix(a.sm)
    sm.index = pd.PeriodIndex(sm.index, freq="M")
    sm = sm[list(grid.cell_id)]

    last_rain, last_fire = precip.dropna(how="all").index.max(), det.acq_date.max()
    date = pd.Timestamp(a.date) if a.date else min(last_rain, last_fire)
    X = score_features(det, grid, spec, [date], precip, sm)
    if X.empty:
        sys.exit(f"No cell has complete inputs on {date.date()} (rain or soil missing): no prediction made.")
    pred = predict(bundle, X)
    cols = bundle["features"]
    if not a.no_explain:
        try:
            pred["top_drivers"] = ex.top_drivers(cols, ex.shap_matrix(bundle["model"], X[cols]))
        except Exception as e:
            print(f"SHAP drivers skipped ({type(e).__name__}: {e})")

    rel = pd.DataFrame(bundle["reliability"])[["category", "observed_rate"]].rename(
        columns={"category": "risk_category", "observed_rate": "walk_forward_observed_rate"})
    pred = pred.merge(rel, on="risk_category", how="left")
    pred["reference_date"] = date.date()
    pred["horizon_days"] = bundle["horizon_days"]
    pred["model_version"] = bundle["model_version"]
    pred["generated_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    pred["last_rain_date"], pred["last_fire_detection_date"] = last_rain.date(), last_fire.date()
    pred["last_soil_month"] = str(sm.index.max())
    pred["in_training_period"] = date <= pd.Timestamp(bundle["labels_through"])

    Path(a.out).mkdir(parents=True, exist_ok=True)
    csv = Path(a.out) / f"predictions_{date.date()}.csv"
    pred.to_csv(csv, index=False)
    plot_risk_map(pred, Path(a.out) / f"risk_map_{date.date()}.png",
                  f"Risk for the 7 days after {date.date()} ({bundle['model_version']})", polys)
    print(f"Saved {len(pred)} cells -> {csv}")
    print(pred.risk_category.value_counts().to_string())
    if pred.in_training_period.iloc[0]:
        print("WARNING: this date is inside the training period, so the numbers are in-sample (not forecast skill).")


if __name__ == "__main__":
    main()
