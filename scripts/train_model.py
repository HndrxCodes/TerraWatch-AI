"""Final model: out-of-sample risk table, calibration, reliability, saved bundle, SHAP summary, example maps.

Usage (repo root):
  python scripts/train_model.py --data data/features/cell_weekly_peat.parquet --region config/region.geojson [--trees 200]
Outputs: models/trained/terrawatch_cells_v1.joblib, results/{risk_walkforward, reliability_by_category, per_year_metrics,
         shap_summary}.csv, results/final_metrics.json, results/fig_reliability_cells.png, results/map_*.png
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from terrawatch.evaluation.validation import walk_forward_cells, platt_by_year, CLIM, PERSIST
from terrawatch.evaluation.risk import reliability_by_category, risk_category
from terrawatch.evaluation.maps import plot_risk_map
from terrawatch.intelligence import explainability as ex
from terrawatch.intelligence.prediction import final_feature_columns, fit_platt, make_bundle, save_bundle, train_final
from terrawatch.preprocessing.spatial import load_polygons


def write_table(df, path):
    try:
        df.to_parquet(path, index=False)
        return str(path)
    except ImportError:
        alt = str(path).rsplit(".", 1)[0] + ".csv"
        df.to_csv(alt, index=False)
        return alt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/features/cell_weekly_peat.parquet")
    ap.add_argument("--region", default=None, help="province geojson, only used to draw outlines on the maps")
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--first-year", type=int, default=2010)
    ap.add_argument("--last-year", type=int, default=2024)
    ap.add_argument("--models", default="models/trained")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    Path(a.models).mkdir(parents=True, exist_ok=True)
    res = Path(a.results)
    res.mkdir(parents=True, exist_ok=True)

    D = pd.read_parquet(a.data) if a.data.endswith(".parquet") else pd.read_csv(a.data, parse_dates=["date"])
    cols = final_feature_columns(D.columns)
    years = list(range(a.first_year, a.last_year + 1))
    print(f"Rows {len(D)} | features {len(cols)} | walk-forward years {years[0]}-{years[-1]} | trees {a.trees}")

    pooled = walk_forward_cells(D, {"final": cols}, years=years, n_estimators=a.trees)
    wf = pooled["final"]
    cal = platt_by_year(wf)
    cal["risk_category"] = np.asarray(risk_category(cal.pc)).astype(str)

    metrics = {
        "PR_AUC": average_precision_score(cal.y, cal.p), "ROC_AUC": roc_auc_score(cal.y, cal.p),
        "Brier_calibrated": brier_score_loss(cal.y, cal.pc), "Brier_base_rate": brier_score_loss(cal.y, np.full(len(cal), cal.y.mean())),
        "positive_rate": float(cal.y.mean()), "rows": int(len(cal)),
        "PR_AUC_cell_climatology": average_precision_score(pooled[CLIM].y, pooled[CLIM].p),
        "PR_AUC_persistence": average_precision_score(pooled[PERSIST].y, pooled[PERSIST].p),
        "years": [years[0], years[-1]],
    }
    metrics = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in metrics.items()}
    print("WALK-FORWARD (out-of-sample):", json.dumps(metrics))

    rel = reliability_by_category(cal, "pc")
    rel["category"] = rel["category"].astype(str)
    rel.to_csv(res / "reliability_by_category.csv", index=False)
    print("\nHow often activity followed each category (out-of-sample):")
    print(rel.to_string(index=False))

    per_year = []
    for yr, d in cal.groupby("year"):
        row = {"year": int(yr), "active_cell_weeks": int(d.y.sum()), "rows": len(d)}
        row["PR_AUC"] = round(average_precision_score(d.y, d.p), 3) if d.y.nunique() == 2 else np.nan
        per_year.append(row)
    pd.DataFrame(per_year).to_csv(res / "per_year_metrics.csv", index=False)
    print("\nPer-year PR-AUC (strong year-to-year variation is expected):")
    print(pd.DataFrame(per_year).to_string(index=False))

    tab = cal.merge(D[["date", "cell_id", "lat", "lon"]], on=["date", "cell_id"], how="left")
    tab = tab.rename(columns={"p": "p_raw", "pc": "fire_probability_7d"})[
        ["date", "cell_id", "lat", "lon", "year", "y", "p_raw", "fire_probability_7d", "risk_category"]]
    print("\nSaved walk-forward risk table:", write_table(tab, res / "risk_walkforward.parquet"))

    final = train_final(D, cols, a.trees)
    bundle = make_bundle(final, fit_platt(wf.p, wf.y), cols, D, years, metrics, rel.to_dict("records"))
    out = Path(a.models) / "terrawatch_cells_v1.joblib"
    save_bundle(bundle, out)
    print("Saved model bundle:", out)

    b = pd.cut(cal.pc, [0, .02, .05, .10, .15, .30, .50, 1.0001], include_lowest=True)
    g = cal.groupby(b, observed=True).agg(n=("y", "size"), pred=("pc", "mean"), obs=("y", "mean"))
    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=170)
    top = max(float(g[["pred", "obs"]].max().max()), 0.1) * 1.1
    ax.plot([0, top], [0, top], "k:", lw=0.8)
    ax.scatter(g.pred, g.obs, s=20 + 400 * g.n / g.n.max(), c="#c0392b", alpha=0.8)
    ax.set_xlabel("calibrated probability (out-of-sample)")
    ax.set_ylabel("observed share of active cell-weeks")
    ax.set_title("Reliability, walk-forward (dot size = rows)", fontsize=9)
    plt.tight_layout()
    plt.savefig(res / "fig_reliability_cells.png")
    plt.close(fig)

    try:
        sample = D.sample(min(3000, len(D)), random_state=0)
        sv = ex.shap_matrix(final, sample[cols])
        imp = ex.mean_abs_shap(cols, sv)
        imp.rename("mean_abs_shap").to_csv(res / "shap_summary.csv")
        print("\nMean |SHAP| (influence on the model score, not causes):")
        print(imp.round(3).to_string())
        import shap
        shap.summary_plot(sv, sample[cols], show=False, max_display=len(cols))
        plt.tight_layout()
        plt.savefig(res / "fig_shap_cells.png", dpi=170)
        plt.close()
    except Exception as e:                                # shap is optional: never block the model on it
        print(f"\nSHAP skipped ({type(e).__name__}: {e})")

    polys = load_polygons(a.region) if a.region else None
    by_year = tab.groupby("year").y.sum().sort_values(ascending=False)
    picks = []
    for yr in by_year.index[:2]:
        wk = tab[tab.year == yr].groupby("date").y.sum()
        picks.append((wk.idxmax(), "chosen for the most observed activity in the year (best case, not typical)"))
    dates = np.sort(tab.date.unique())
    picks.append((pd.Timestamp(np.random.default_rng(0).choice(dates)), "randomly chosen week"))
    for d, why in picks:
        sub = tab[tab.date == d]
        plot_risk_map(sub, res / f"map_{pd.Timestamp(d).date()}.png",
                      f"Week after {pd.Timestamp(d).date()}: forecast from a model trained on earlier years only\n({why})", polys, "y")
        print("Saved map for", pd.Timestamp(d).date(), "-", why)
    (res / "final_metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
