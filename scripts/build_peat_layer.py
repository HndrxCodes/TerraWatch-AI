"""Per-cell peat fractions from the Global Peatland Map 2.0 GeoTIFF -> data/processed/cell_peat.csv

Usage: python scripts/build_peat_layer.py --tif <peatGPA22WGS_2cl.tif> --region config/region.geojson
Data: Greifswald Mire Centre (2022) Global Peatland Map 2.0, UNEP Global Peatlands Assessment. CC BY-NC-SA 4.0.
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from terrawatch.ingestion.peat import read_peat_window
from terrawatch.preprocessing.spatial import load_polygons, build_grid
from terrawatch.preprocessing.static_layers import peat_cell_fractions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tif", required=True)
    ap.add_argument("--region", default="config/region.geojson")
    ap.add_argument("--out", default="data/processed/cell_peat.csv")
    a = ap.parse_args()

    polys = load_polygons(a.region)
    grid, spec = build_grid(polys)
    win, west, north, sx, sy = read_peat_window(a.tif)
    print(f"Window {win.shape} | values {dict(zip(*[x.tolist() for x in np.unique(win, return_counts=True)]))}")
    peat = peat_cell_fractions(win, west, north, sx, sy, polys, grid, spec)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    peat.to_csv(a.out, index=False)
    print(f"Saved {len(peat)} cells -> {a.out} | pixels per cell {peat.n_pix.min()}-{peat.n_pix.max()}")
    print(f"Cells with >0 peat-dominated share: {(peat.peat_frac > 0).sum()} | >=50%: {(peat.peat_frac >= 0.5).sum()} | >=20%: {(peat.peat_frac >= 0.2).sum()}")
    print("peat_frac quantiles (0, 25, 50, 75, 90, 100%):", np.round(np.quantile(peat.peat_frac, [0, .25, .5, .75, .9, 1]), 2).tolist())


if __name__ == "__main__":
    main()
