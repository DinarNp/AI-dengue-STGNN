"""
Fetch 2026 climate (NASA POWER) and NDVI (GEE MODIS MOD13A3) for the 5 kabupaten,
at the same coordinates / boundaries as dinkes_nasa_power_ndvi_monthly_2013_2025.csv.
These are the input drivers for the recursive Jan-Dec 2026 forecast.

Months that are not published yet are filled with that kabupaten's 2020-2025 mean for
the same calendar month, and flagged in <column>_filled.

Output: drivers_2026.csv  (Region, Year, Month, Latitude, Longitude, climate..., NDVI, *_filled)

Usage (from repo root, env explain-dengue):
    python dinkes_2013_2025/5kab/fetch_drivers_2026.py --project explain-dengue-516521
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from fetch_gee_ndvi_monthly import build_areas, fetch as fetch_ndvi  # noqa: E402
from fetch_nasa_power_monthly import fetch_nasa_power_monthly  # noqa: E402

HIST = os.path.join(HERE, "dinkes_nasa_power_ndvi_monthly_2013_2025.csv")
YEAR = 2026
LAST_MONTH = 11   # Dec 2026 inputs are not needed (they would only feed Jan 2027)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    args = ap.parse_args()

    hist = pd.read_csv(HIST)
    regions = hist.groupby("Region")[["Latitude", "Longitude"]].first().reset_index()

    frames = []
    for _, r in regions.iterrows():
        print(f"NASA POWER {r.Region} ({r.Latitude}, {r.Longitude}) {YEAR}")
        df = fetch_nasa_power_monthly(r.Latitude, r.Longitude, YEAR, YEAR)
        df.insert(0, "Region", r.Region)
        df["Latitude"], df["Longitude"] = r.Latitude, r.Longitude
        frames.append(df)
    clim = pd.concat(frames, ignore_index=True)
    clim = clim[clim.Month <= LAST_MONTH]

    import ee
    ee.Initialize(project=args.project)
    areas, _ = build_areas(ee, regions, "gaul", 5)
    ndvi = fetch_ndvi(ee, areas, YEAR, YEAR)
    print(f"NDVI months returned: {sorted(ndvi.Month.unique())}")
    out = clim.merge(ndvi[["Region", "Year", "Month", "NDVI"]], on=["Region", "Year", "Month"], how="left")

    # climatology fill from 2020-2025
    clim_ref = hist[hist.Year.between(2020, 2025)].groupby(["Region", "Month"]).mean(numeric_only=True)
    cols = [c for c in out.columns if c not in ("Region", "Year", "Month", "Latitude", "Longitude")]
    for c in cols:
        miss = out[c].isna()
        out[f"{c}_filled"] = miss.astype(int)
        if miss.any():
            out.loc[miss, c] = [clim_ref.loc[(r, m), c] for r, m in zip(out.Region[miss], out.Month[miss])]
            print(f"  {c}: filled {miss.sum()} values with 2020-2025 monthly mean "
                  f"(months {sorted(out.Month[miss].unique())})")
    out = out.loc[:, (out != 0).any() | ~out.columns.str.endswith("_filled")]  # drop all-zero flags
    path = os.path.join(HERE, "drivers_2026.csv")
    out.to_csv(path, index=False)
    print(f"Saved -> {path}  ({len(out)} rows)")


if __name__ == "__main__":
    main()
