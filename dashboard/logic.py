"""Pure dashboard logic (no Streamlit import), so it can be unit-tested offline."""
from pathlib import Path

import numpy as np
import pandas as pd

RISK_LABELS = ["Low", "Moderate", "Elevated", "High", "Very high"]      # same order as terrawatch.evaluation.risk
CAT_RGB = {"Low": (255, 247, 188), "Moderate": (254, 196, 79), "Elevated": (254, 153, 41),
           "High": (217, 95, 14), "Very high": (153, 52, 4)}
GRID_RES = 0.25


def find_table(folder, stem):
    for ext in (".parquet", ".csv"):
        p = Path(folder) / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def read_table(path):
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def cell_polygon(lat, lon, res=GRID_RES):
    h = res / 2
    return [[lon - h, lat - h], [lon + h, lat - h], [lon + h, lat + h], [lon - h, lat + h]]


def ramp(t):
    """0..1 -> light yellow .. dark brown (same palette as the risk categories)."""
    t = float(np.clip(0 if pd.isna(t) else t, 0, 1))
    a, b = np.array(CAT_RGB["Low"]), np.array(CAT_RGB["Very high"])
    return [int(v) for v in (a + (b - a) * t)]


def map_records(week, mode="forecast"):
    """Records for ONE reference week. mode 'forecast' colours by risk category; 'observed' by what happened."""
    rows = []
    for r in week.itertuples():
        y = getattr(r, "y", np.nan)
        known = not pd.isna(y)
        if mode == "observed" and known:
            color = [177, 0, 38, 200] if y == 1 else [235, 235, 235, 170]
        else:
            color = [*CAT_RGB.get(r.risk_category, (200, 200, 200)), 200]
        rows.append({"polygon": cell_polygon(r.lat, r.lon), "color": color, "cell_id": int(r.cell_id),
                     "prob_pct": f"{100 * r.fire_probability_7d:.0f}%", "risk_category": r.risk_category,
                     "observed": ("yes" if y == 1 else "no") if known else "n/a"})
    return rows


def share_records(act, col="share"):
    vmax = max(float(act[col].max()), 1e-9)
    return [{"polygon": cell_polygon(r.lat, r.lon), "color": [*ramp(getattr(r, col) / vmax), 200], "cell_id": int(r.cell_id),
             "prob_pct": f"{100 * getattr(r, col):.0f}% of weeks", "risk_category": "-", "observed": "-"}
            for r in act.itertuples()]


def week_summary(week):
    g = week.groupby("risk_category").agg(cells=("cell_id", "size"), active=("y", "sum")) if "y" in week.columns \
        else week.groupby("risk_category").agg(cells=("cell_id", "size"))
    g = g.reindex(RISK_LABELS).fillna(0).astype(int)
    if "active" in g.columns:
        g["share_active"] = (g.active / g.cells.replace(0, np.nan)).round(3)
    return g.reset_index().rename(columns={"risk_category": "category"})


def top_cells(week, n=10):
    cols = [c for c in ["cell_id", "lat", "lon", "fire_probability_7d", "risk_category", "y"] if c in week.columns]
    out = week.sort_values("fire_probability_7d", ascending=False).head(n)[cols].copy()
    out["fire_probability_7d"] = (100 * out.fire_probability_7d).round(1)
    return out.rename(columns={"fire_probability_7d": "probability_%", "y": "observed_active"})


def activity_by_cell(df):
    g = df.groupby(["cell_id", "lat", "lon"], as_index=False).agg(weeks=("y", "size"), active_weeks=("y", "sum"))
    g["share"] = g.active_weeks / g.weeks
    return g


def yearly_activity(df):
    g = df.groupby("year").agg(active_cell_weeks=("y", "sum"), share_active=("y", "mean"), mean_probability=("fire_probability_7d", "mean"))
    return g.reset_index()


def weekly_activity(df):
    g = df.groupby("date").agg(active_cells=("y", "sum"), mean_probability=("fire_probability_7d", "mean"))
    return g.reset_index()
