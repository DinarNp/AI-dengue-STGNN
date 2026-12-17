"""
Monthly NDVI per regency from Google Earth Engine (MODIS MOD13A3), 2013-2025.

Dataset : MODIS/061/MOD13A3  (Terra, monthly composite, 1 km, Feb 2000 - present)
Band    : NDVI, stored as integer x 10000 -> multiplied by 0.0001 here (real NDVI, -0.2..1)
Quality : SummaryQA (0 good, 1 marginal, 2 snow/ice, 3 cloudy). Only pixels with
          SummaryQA 0 or 1 are used, so the regional mean excludes cloudy pixels.

Area per regency (--mode):
  gaul   (default) the FAO GAUL 2015 level-2 boundary that contains the regency's
         coordinate, i.e. the mean NDVI over the whole kabupaten/kota. The matched
         GAUL name is printed and saved so you can check it.
  buffer a circle of --radius-km around the coordinate.

Output (in this folder):
  gee_ndvi_monthly_<start>_<end>.csv          Region, Year, Month, NDVI, NDVI_pixels, NDVI_filled
  dinkes_nasa_power_ndvi_monthly_<start>_<end>.csv
                                              dinkes_nasa_power_monthly_<start>_<end>.csv + NDVI
                                              (written only if that file exists)
Months with no usable pixel are filled by linear interpolation within the region and
marked NDVI_filled = 1.

One-time setup (conda env "explain-dengue" already has earthengine-api, pandas, openpyxl):
  1. Sign up for Earth Engine and register a Google Cloud project for it
     (noncommercial/research use is free): https://earthengine.google.com
  2. In your own Terminal:
       conda activate explain-dengue
       earthengine authenticate
     This opens a browser to sign in and saves credentials to ~/.config/earthengine/.

Usage (from the repository root, with explain-dengue active):
  python dinkes_2013_2025/fetch_gee_ndvi_monthly.py --project YOUR_CLOUD_PROJECT_ID
  ... --mode buffer --radius-km 5
  ... --input other_file.xlsx      (any CSV/XLSX with Region, Latitude, Longitude)
"""

import argparse
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT = os.path.join(HERE, "data_monthly_3kab_2013_2025_DINKES.xlsx")
COLLECTION = "MODIS/061/MOD13A3"
GAUL = "FAO/GAUL/2015/level2"


def load_regions(path):
    df = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
    return df.groupby("Region")[["Latitude", "Longitude"]].first().reset_index()


def build_areas(ee, regions, mode, radius_km):
    feats, matched = [], {}
    gaul = ee.FeatureCollection(GAUL)
    for _, r in regions.iterrows():
        point = ee.Geometry.Point([float(r["Longitude"]), float(r["Latitude"])])
        if mode == "gaul":
            unit = gaul.filterBounds(point).first()
            props = unit.toDictionary(["ADM2_NAME", "ADM1_NAME"]).getInfo()
            matched[r["Region"]] = f"{props.get('ADM2_NAME')} ({props.get('ADM1_NAME')})"
            geom = ee.Feature(unit).geometry()
        else:
            matched[r["Region"]] = f"{radius_km} km buffer"
            geom = point.buffer(radius_km * 1000)
        feats.append(ee.Feature(geom, {"Region": r["Region"]}))
    return ee.FeatureCollection(feats), matched


def fetch(ee, areas, start, end):
    def qa_masked_ndvi(img):
        qa = img.select("SummaryQA")                          # 0 good, 1 marginal, 2 snow/ice, 3 cloudy
        ndvi = img.select("NDVI").multiply(0.0001).updateMask(qa.lte(1)).rename("NDVI")
        return ndvi.set("system:time_start", img.get("system:time_start"))

    reducer = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True)

    def per_month(img):
        date = ee.Date(img.get("system:time_start"))
        stats = img.reduceRegions(collection=areas, reducer=reducer, scale=1000)
        return stats.map(lambda f: f.set({"Year": date.get("year"), "Month": date.get("month")})
                         .setGeometry(None))

    col = (ee.ImageCollection(COLLECTION)
           .filterDate(f"{start}-01-01", f"{end + 1}-01-01")
           .map(qa_masked_ndvi))
    rows = col.map(per_month).flatten().getInfo()["features"]
    return pd.DataFrame([{
        "Region": f["properties"]["Region"],
        "Year": int(f["properties"]["Year"]),
        "Month": int(f["properties"]["Month"]),
        "NDVI": f["properties"].get("mean"),
        "NDVI_pixels": int(f["properties"].get("count") or 0),
    } for f in rows])


def complete_and_fill(df, regions, start, end):
    grid = pd.MultiIndex.from_product(
        [regions["Region"], range(start, end + 1), range(1, 13)],
        names=["Region", "Year", "Month"]).to_frame(index=False)
    df = grid.merge(df, on=["Region", "Year", "Month"], how="left")
    df["NDVI_pixels"] = df["NDVI_pixels"].fillna(0).astype(int)
    df = df.sort_values(["Region", "Year", "Month"]).reset_index(drop=True)
    df["NDVI_filled"] = df["NDVI"].isna().astype(int)
    df["NDVI"] = df.groupby("Region")["NDVI"].transform(
        lambda s: s.interpolate(limit_direction="both"))
    df["NDVI"] = df["NDVI"].round(4)
    return df


def main():
    ap = argparse.ArgumentParser(description="Monthly MODIS NDVI per regency from Earth Engine")
    ap.add_argument("--project", required=True, help="Google Cloud project registered for Earth Engine")
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--start", type=int, default=2013)
    ap.add_argument("--end", type=int, default=2025)
    ap.add_argument("--mode", choices=["gaul", "buffer"], default="gaul")
    ap.add_argument("--radius-km", type=float, default=5.0)
    ap.add_argument("--outdir", default=HERE)
    args = ap.parse_args()

    import ee
    ee.Initialize(project=args.project)

    regions = load_regions(args.input)
    areas, matched = build_areas(ee, regions, args.mode, args.radius_km)
    print("Areas used:")
    for region, name in matched.items():
        print(f"  {region:20s} -> {name}")

    print(f"Fetching {COLLECTION} NDVI {args.start}-{args.end} ...")
    ndvi = complete_and_fill(fetch(ee, areas, args.start, args.end), regions, args.start, args.end)
    ndvi["Area"] = ndvi["Region"].map(matched)

    out = os.path.join(args.outdir, f"gee_ndvi_monthly_{args.start}_{args.end}.csv")
    ndvi.to_csv(out, index=False)
    print(f"Saved -> {out}")
    print(ndvi.groupby("Region").agg(NDVI_mean=("NDVI", "mean"), NDVI_min=("NDVI", "min"),
                                     NDVI_max=("NDVI", "max"), months_filled=("NDVI_filled", "sum"))
          .round(3).to_string())

    climate = os.path.join(args.outdir, f"dinkes_nasa_power_monthly_{args.start}_{args.end}.csv")
    if os.path.exists(climate):
        merged = pd.read_csv(climate).merge(
            ndvi[["Region", "Year", "Month", "NDVI", "NDVI_filled"]],
            on=["Region", "Year", "Month"], how="left")
        mpath = os.path.join(args.outdir, f"dinkes_nasa_power_ndvi_monthly_{args.start}_{args.end}.csv")
        merged.to_csv(mpath, index=False)
        print(f"Saved cases + climate + NDVI -> {mpath}")


if __name__ == "__main__":
    main()
