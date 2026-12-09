"""Risk categories and their reliability. The categories are PROVISIONAL display classes (spec 10.10), not
scientifically validated operational thresholds. With ~5% of cell-weeks active, probabilities above 40% are rare,
so the spec's 20/40/60/80% cut-points would label almost everything "Low". These edges are fixed in advance
(multiples of the base rate) and every release reports how often activity actually followed each category."""
import numpy as np
import pandas as pd

RISK_EDGES = [0.0, 0.05, 0.15, 0.30, 0.50, 1.0 + 1e-9]
RISK_LABELS = ["Low", "Moderate", "Elevated", "High", "Very high"]


def risk_category(p, edges=RISK_EDGES, labels=RISK_LABELS):
    return pd.cut(np.asarray(p, float), bins=edges, labels=labels, right=False, include_lowest=True)


def reliability_by_category(df, pcol="pc", edges=RISK_EDGES, labels=RISK_LABELS):
    """How often a high-activity week really followed each category (out-of-sample rows only)."""
    cat = pd.Series(risk_category(df[pcol].values, edges, labels), index=df.index, name="category")
    g = df.assign(category=cat).groupby("category", observed=False)
    out = g.agg(rows=("y", "size"), mean_predicted=(pcol, "mean"), observed_rate=("y", "mean"))
    out["share_of_rows"] = out.rows / max(out.rows.sum(), 1)
    return out.round(4).reset_index()
