"""Static risk maps (matplotlib) for reports and slides; the Streamlit page can reuse the same colours."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

from ..config import GRID_RES

CAT_COLORS = {"Low": "#fff7bc", "Moderate": "#fec44f", "Elevated": "#fe9929", "High": "#d95f0e", "Very high": "#993404"}


def _outline(ax, polys):
    for poly in polys or []:
        for ring in poly:
            ax.plot(ring[:, 0], ring[:, 1], color="k", lw=0.7)


def plot_risk_map(df, path, title, polys=None, observed_col=None, res=GRID_RES):
    """df: lat, lon, risk_category (and optional 0/1 column `observed_col` drawn as a second panel)."""
    panels = 2 if observed_col else 1
    fig, axs = plt.subplots(1, panels, figsize=(5.2 * panels, 5.0), dpi=170, squeeze=False)
    for r in df.itertuples():
        axs[0, 0].add_patch(Rectangle((r.lon - res / 2, r.lat - res / 2), res, res, fc=CAT_COLORS.get(r.risk_category, "#cccccc"), ec="#999999", lw=0.2))
        if observed_col:
            hit = getattr(r, observed_col) == 1
            axs[0, 1].add_patch(Rectangle((r.lon - res / 2, r.lat - res / 2), res, res, fc="#b10026" if hit else "#f2f2f2", ec="#999999", lw=0.2))
    for j, ax in enumerate(axs[0]):
        ax.set_xlim(df.lon.min() - res, df.lon.max() + res)
        ax.set_ylim(df.lat.min() - res, df.lat.max() + res)
        ax.set_aspect("equal")
        ax.set_xlabel("longitude")
        ax.set_title("7-day forecast category" if j == 0 else "Observed: any detection in the next 7 days", fontsize=9)
        _outline(ax, polys)
    axs[0, 0].legend(handles=[Patch(fc=c, ec="#999999", label=k) for k, c in CAT_COLORS.items()], fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.14), ncol=5, frameon=False)
    fig.suptitle(title, fontsize=9)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)
