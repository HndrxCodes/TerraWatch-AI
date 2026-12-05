"""Static per-cell layers (do not change over time). Peat first."""
import warnings

import numpy as np
import pandas as pd

from .spatial import inside


def peat_cell_fractions(win, west, north, sx, sy, polys, grid, spec, peat_class=1, mosaic_class=2):
    """Share of PROVINCE pixels in each grid cell that are peat dominated / peat in soil mosaic.
    Only pixels whose center lies inside the province count, so open water, other provinces and the part of a
    cell outside the province never dilute (or inflate) the fraction. This is a ~1 km summary, not a finer map."""
    n_r, n_c = win.shape
    lon = west + (np.arange(n_c) + 0.5) * sx
    lat = north - (np.arange(n_r) + 0.5) * sy
    LON, LAT = np.meshgrid(lon, lat)
    lon_f, lat_f, val = LON.ravel(), LAT.ravel(), win.ravel()
    ix = np.floor((lon_f - spec.x0) / spec.res).astype(int)
    iy = np.floor((lat_f - spec.y0) / spec.res).astype(int)
    cid = np.where((ix >= 0) & (ix < spec.nx) & (iy >= 0) & (iy < spec.ny), iy * spec.nx + ix, -1)
    sel = (cid >= 0) & np.isin(cid, grid.cell_id.values)
    sel[sel] = inside(polys, np.column_stack([lon_f[sel], lat_f[sel]]))
    df = pd.DataFrame({"cell_id": cid[sel], "peat": val[sel] == peat_class, "mosaic": val[sel] == mosaic_class})
    g = df.groupby("cell_id").agg(peat_frac=("peat", "mean"), peat_mosaic_frac=("mosaic", "mean"), n_pix=("peat", "size"))
    out = g.reindex(grid.cell_id.values)
    n_missing = int(out.n_pix.isna().sum())
    if n_missing:
        warnings.warn(f"{n_missing} cells have no raster pixel inside the province: peat fractions set to 0 there.")
    out["n_pix"] = out.n_pix.fillna(0).astype(int)
    out[["peat_frac", "peat_mosaic_frac"]] = out[["peat_frac", "peat_mosaic_frac"]].fillna(0.0)
    out.index.name = "cell_id"
    return out.reset_index()
