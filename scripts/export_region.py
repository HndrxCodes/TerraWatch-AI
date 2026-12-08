"""Cut the South Sumatra feature out of the full geoBoundaries ADM1 file -> config/region.geojson (small, for the dashboard).
Usage: python scripts/export_region.py --src <geoBoundaries-IDN-ADM1*.geojson> --out config/region.geojson
Data: geoBoundaries (non-NASA): check its licence and credit it."""
import argparse, json, re
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="config/region.geojson")
    a = ap.parse_args()
    feats = json.load(open(a.src))["features"]
    pat = re.compile(r"(sumat.*(selatan|south))|(south.*sumat)", re.I)
    sel = [f for f in feats if pat.search(str(f.get("properties", {}).get("shapeName", "")))]
    if not sel:
        raise SystemExit("South Sumatra not found. Names: " + str([f.get("properties", {}).get("shapeName") for f in feats]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"type": "FeatureCollection", "features": sel}, open(a.out, "w"))
    print(f"Saved {len(sel)} feature(s) -> {a.out} ({Path(a.out).stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
