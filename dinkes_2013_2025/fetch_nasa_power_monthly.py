"""
Fetch monthly climate data from NASA POWER for the regencies in the DINKES
dataset and save it (and a merged cases + climate table) to CSV.

API docs: https://power.larc.nasa.gov/docs/services/api/temporal/monthly/

Endpoint : GET https://power.larc.nasa.gov/api/temporal/monthly/point
Params   : parameters, community, latitude, longitude, start (YYYY), end (YYYY), format
No API key is needed. One request returns every month of every year in the
range, so one call per regency is enough (the webapp's OpenWeather pipeline
needs one call per day instead).

Response layout:
    properties.parameter.<PARAM>.<YYYYMM> = value
    Month "13" (e.g. "202413") is the annual value and is skipped here.
    Missing values are -999 (header.fill_value).

Output columns use the same names as webapp_restructured
(app/services/data_pipeline.py -> _fetch_openweather_month), so the data can
be compared with or loaded next to the OpenWeather data:

    NASA POWER param  -> column               notes
    T2M_MIN           -> Temperature_Min      lowest daily min in the month (C)
    T2M_MAX           -> Temperature_Max      highest daily max in the month (C)
    T2M               -> Temperature_Avg      monthly mean (C)
    RH2M              -> Humidity             %
    PRECTOTCORR       -> Precipitation_Total  mean daily total, mm/day (same as
                                              the webapp's mean of daily totals)
    PRECTOTCORR_SUM   -> Precipitation_Sum    monthly total, mm
    PS                -> Pressure             converted kPa -> hPa
    WS10M             -> Wind_Speed           m/s at 10 m
    WD10M             -> Wind_Direction       degrees
    CLOUD_AMT         -> Cloud_Cover          %

Note: Temperature_Min/Max are NASA POWER's monthly T2M_MIN/T2M_MAX as-is
(the month's lowest/highest values), not an average of daily min/max.

Usage:
    python fetch_nasa_power_monthly.py
    python fetch_nasa_power_monthly.py --start 2013 --end 2025
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://power.larc.nasa.gov/api/temporal/monthly/point"
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT = os.path.join(HERE, "data_monthly_3kab_2013_2025_DINKES.xlsx")

# NASA POWER parameter -> webapp column name
PARAM_MAP = {
    "T2M_MIN": "Temperature_Min",
    "T2M_MAX": "Temperature_Max",
    "T2M": "Temperature_Avg",
    "RH2M": "Humidity",
    "PRECTOTCORR": "Precipitation_Total",
    "PRECTOTCORR_SUM": "Precipitation_Sum",
    "PS": "Pressure",
    "WS10M": "Wind_Speed",
    "WD10M": "Wind_Direction",
    "CLOUD_AMT": "Cloud_Cover",
}


def fetch_nasa_power_monthly(lat, lon, start_year, end_year,
                             community="AG", retries=3, delay=5):
    """Return a DataFrame with Year, Month and one column per climate variable."""
    params = {
        "parameters": ",".join(PARAM_MAP),
        "community": community,
        "latitude": lat,
        "longitude": lon,
        "start": start_year,
        "end": end_year,
        "format": "JSON",
    }

    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(BASE_URL, params=params, timeout=120)
            if resp.status_code == 200:
                break
            print(f"  NASA POWER {resp.status_code} (attempt {attempt}): {resp.text[:200]}")
        except requests.RequestException as e:
            print(f"  NASA POWER error (attempt {attempt}): {e}")
        time.sleep(delay * attempt)
    else:
        raise RuntimeError(f"NASA POWER request failed for lat={lat}, lon={lon}")

    data = resp.json()
    fill_value = data.get("header", {}).get("fill_value", -999.0)
    param_data = data["properties"]["parameter"]

    rows = {}
    for param, series in param_data.items():
        col = PARAM_MAP.get(param, param)
        for yyyymm, value in series.items():
            year, month = int(yyyymm[:4]), int(yyyymm[4:])
            if month == 13:  # annual value
                continue
            rows.setdefault((year, month), {})[col] = (
                np.nan if value == fill_value else value
            )

    df = pd.DataFrame(
        [{"Year": y, "Month": m, **vals} for (y, m), vals in sorted(rows.items())]
    )
    if "Pressure" in df:
        df["Pressure"] = (df["Pressure"] * 10).round(2)  # kPa -> hPa (matches OpenWeather)
    return df


def main():
    parser = argparse.ArgumentParser(description="Fetch NASA POWER monthly climate data")
    parser.add_argument("--input", default=DEFAULT_INPUT,
                        help="DINKES Excel file with Region, Latitude, Longitude")
    parser.add_argument("--start", type=int, default=None, help="Start year")
    parser.add_argument("--end", type=int, default=None, help="End year")
    parser.add_argument("--outdir", default=HERE)
    parser.add_argument("--delay", type=float, default=1.5,
                        help="Seconds to wait between regencies")
    args = parser.parse_args()

    cases = pd.read_excel(args.input)
    start = args.start or int(cases["Year"].min())
    end = args.end or int(cases["Year"].max())
    regions = cases.groupby("Region")[["Latitude", "Longitude"]].first().reset_index()

    frames = []
    for _, r in regions.iterrows():
        print(f"Fetching {r['Region']} ({r['Latitude']:.4f}, {r['Longitude']:.4f}) {start}-{end}")
        df = fetch_nasa_power_monthly(r["Latitude"], r["Longitude"], start, end)
        df.insert(0, "Region", r["Region"])
        df.insert(3, "Latitude", r["Latitude"])
        df.insert(4, "Longitude", r["Longitude"])
        frames.append(df)
        print(f"  {len(df)} months")
        time.sleep(args.delay)

    climate = pd.concat(frames, ignore_index=True)
    climate_path = os.path.join(args.outdir, f"nasa_power_monthly_{start}_{end}.csv")
    climate.to_csv(climate_path, index=False)
    print(f"Saved climate data -> {climate_path}")

    merged = cases.merge(
        climate.drop(columns=["Latitude", "Longitude"]),
        on=["Region", "Year", "Month"], how="left",
    )
    merged_path = os.path.join(args.outdir, f"dinkes_nasa_power_monthly_{start}_{end}.csv")
    merged.to_csv(merged_path, index=False)
    print(f"Saved merged cases + climate -> {merged_path}")

    missing = merged[list(c for c in PARAM_MAP.values() if c in merged)].isna().sum()
    if missing.any():
        print("Missing values per column:\n", missing[missing > 0])


if __name__ == "__main__":
    main()
