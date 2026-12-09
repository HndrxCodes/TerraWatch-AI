"""Global Peatland Map 2.0 (Greifswald Mire Centre, UNEP 2022): GeoTIFF, WGS 84, ~1 km, uint8.
Values: 1 = peat dominated, 2 = peat in soil mosaic, 255 = nodata. NOTE: nodata means "not mapped as peat" AND
open water together, so it must never be read as "land without peat" unless the pixel is inside the province.
Licence CC BY-NC-SA 4.0 (credit, non-commercial, share-alike). Georeferencing is read from the GeoTIFF tags;
the sidecar .tfw uses decimal commas and is ignored."""
import numpy as np

from ..config import BBOX

TAG_PIXEL_SCALE, TAG_TIEPOINT, TAG_GEOKEYS = 33550, 33922, 34735


def read_peat_window(tif_path, bbox=BBOX, pad=0.3):
    """Reads only the study window. Returns (array uint8, west, north, pixel_width, pixel_height) where west/north
    are the outer edges of the window. Needs Pillow only (no rasterio/GDAL)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None                       # the global raster is ~550 M pixels
    img = Image.open(tif_path)
    tags = img.tag_v2
    if TAG_PIXEL_SCALE not in tags or TAG_TIEPOINT not in tags:
        raise ValueError("Not a GeoTIFF with pixel-scale and tiepoint tags: is this the raster, not the readme?")
    sx, sy = tags[TAG_PIXEL_SCALE][:2]
    tp = tags[TAG_TIEPOINT]
    if (tp[0], tp[1]) != (0, 0):
        raise ValueError("Unexpected tiepoint: only an upper-left tiepoint at pixel (0, 0) is supported")
    x0, y0 = tp[3], tp[4]
    keys = list(tags.get(TAG_GEOKEYS, ()))
    for i in range(4, len(keys) - 3, 4):                # GeoKey 1025: 1 = PixelIsArea, 2 = PixelIsPoint
        if keys[i] == 1025 and keys[i + 3] == 2:
            x0, y0 = x0 - sx / 2, y0 + sy / 2
    w, s, e, n = bbox
    c0, c1 = max(int(np.floor((w - pad - x0) / sx)), 0), min(int(np.ceil((e + pad - x0) / sx)), img.width)
    r0, r1 = max(int(np.floor((y0 - (n + pad)) / sy)), 0), min(int(np.ceil((y0 - (s - pad)) / sy)), img.height)
    if c1 <= c0 or r1 <= r0:
        raise ValueError("The study box lies outside the raster")
    return np.array(img.crop((c0, r0, c1, r1))), x0 + c0 * sx, y0 - r0 * sy, sx, sy
