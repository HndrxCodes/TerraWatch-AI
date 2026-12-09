"""Offline tests for the peat layer. SYNTHETIC rasters only (code tests, not results)."""
import sys, tempfile, warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from test_features import synthetic, KW
from terrawatch.ingestion.peat import read_peat_window
from terrawatch.preprocessing.static_layers import peat_cell_fractions
from terrawatch.features.labels import build_cell_dataset

WEST, NORTH, RES, N = 101.9, -1.9, 0.01, 120            # raster window over the synthetic square (lon 102-103, lat -3..-2)


def raster():
    win = np.full((N, N), 255, np.uint8)
    lon = WEST + (np.arange(N) + 0.5) * RES
    lat = NORTH - (np.arange(N) + 0.5) * RES
    LON, LAT = np.meshgrid(lon, lat)
    inside_sq = (LON > 102) & (LON < 103) & (LAT > -3) & (LAT < -2)
    win[(LON >= 102.0) & (LON < 102.125) & (LAT >= -3.0) & (LAT < -2.75)] = 1           # left half of cell (102.0-102.25, -3.0..-2.75)
    win[(LON >= 102.125) & (LON < 102.25) & (LAT >= -3.0) & (LAT < -2.75)] = 255
    win[(LON >= 102.5) & (LON < 102.75) & (LAT >= -2.5) & (LAT < -2.25)] = 2           # a full mosaic cell
    win[~inside_sq] = 1                                                                # peat OUTSIDE the province must be ignored
    return win


def test_fractions_use_only_province_pixels():
    _, grid, spec = synthetic()
    square = [[np.array([[102.0, -3.0], [103.0, -3.0], [103.0, -2.0], [102.0, -2.0], [102.0, -3.0]])]]
    out = peat_cell_fractions(raster(), WEST, NORTH, RES, RES, square, grid, spec).set_index("cell_id")
    a = int(np.floor((-3.0 - spec.y0) / spec.res) * spec.nx + np.floor((102.0 - spec.x0) / spec.res))
    b = int(np.floor((-2.5 - spec.y0) / spec.res) * spec.nx + np.floor((102.5 - spec.x0) / spec.res))
    assert abs(out.loc[a, "peat_frac"] - 0.5) < 0.05 and out.loc[a, "peat_mosaic_frac"] == 0
    assert out.loc[b, "peat_mosaic_frac"] > 0.95 and out.loc[b, "peat_frac"] == 0
    others = out.drop(index=[a, b])
    assert (others.peat_frac == 0).all() and (others.peat_mosaic_frac == 0).all()      # outside-province peat ignored
    assert out.n_pix.min() >= 600


def test_reader_uses_geotiff_tags():
    from PIL import Image, TiffImagePlugin
    win = raster()
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    ifd[33550], ifd.tagtype[33550] = (RES, RES, 0.0), 12
    ifd[33922], ifd.tagtype[33922] = (0.0, 0.0, 0.0, WEST, NORTH, 0.0), 12
    ifd[34735], ifd.tagtype[34735] = (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326), 3
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "peat.tif"
        Image.fromarray(win).save(path, tiffinfo=ifd, compression="tiff_lzw")
        got, west, north, sx, sy = read_peat_window(path, bbox=(102.0, -3.0, 103.0, -2.0), pad=0.05)
    assert abs(sx - RES) < 1e-9 and west >= WEST and north <= NORTH
    i0, j0 = int(round((west - WEST) / RES)), int(round((NORTH - north) / RES))
    assert np.array_equal(got, win[j0:j0 + got.shape[0], i0:i0 + got.shape[1]])          # window equals the same cut from the source


def test_reader_rejects_non_geotiff():
    from PIL import Image
    with tempfile.TemporaryDirectory() as d:
        Image.fromarray(np.zeros((10, 10), np.uint8)).save(Path(d) / "plain.tif")
        try:
            read_peat_window(Path(d) / "plain.tif")
            raise AssertionError("must reject a TIFF without georeferencing")
        except ValueError:
            pass


def test_static_columns_are_tiled_per_cell():
    det, grid, spec = synthetic()
    static = pd.DataFrame({"cell_id": grid.cell_id.values, "peat_frac": np.linspace(0, 1, len(grid)), "peat_mosaic_frac": 0.1})
    D = build_cell_dataset(det, grid, spec, static=static, **KW)
    m = D.drop_duplicates("cell_id").set_index("cell_id")
    assert np.allclose(m.loc[grid.cell_id, "peat_frac"].values, static.peat_frac.values)
    assert (D.groupby("cell_id").peat_frac.nunique() == 1).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
