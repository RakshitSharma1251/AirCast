"""
Step 1 - Extract REAL government data: CPCB (Central Pollution Control Board, India) hourly AQI.

Source : CPCB AQI repository (airquality.cpcb.gov.in), consolidated for ~550 stations by Vivek / Vonter
         https://github.com/Vonter/india-cpcb-aqi   (hourly AQI, 2017-2023, wide format: one row per station-day)
Output : data/clean/aqi_hourly.csv  ->  station, timestamp, aqi   (one tidy hourly series per station)

If the download fails, save the file by hand as data/raw/cpcb-aqi.csv.gz (link above, data/cpcb-aqi.csv.gz).
"""
import re, requests, pandas as pd, numpy as np
from pathlib import Path

URL = "https://github.com/Vonter/india-cpcb-aqi/raw/refs/heads/main/data/cpcb-aqi.csv.gz"
RAW, CLEAN = Path("data/raw/cpcb-aqi.csv.gz"), Path("data/clean")
CITIES = ["Delhi", "Lucknow", "Ludhiana", "Bengaluru", "Hyderabad", "Chennai", "Mumbai", "Kolkata"]  # best station per city
EXTRA_DELHI = 1          # also keep N more Delhi stations (multi-station comparison)
MIN_HOURS = 25000        # drop stations with too little data to forecast


def main():
    RAW.parent.mkdir(parents=True, exist_ok=True); CLEAN.mkdir(parents=True, exist_ok=True)
    if not RAW.exists():
        print("Downloading CPCB hourly AQI dataset (~18 MB)…")
        r = requests.get(URL, timeout=300, headers={"User-Agent": "Mozilla/5.0"}); r.raise_for_status()
        RAW.write_bytes(r.content)
    w = pd.read_csv(RAW, parse_dates=["Date"])
    hrs = [c for c in w.columns if re.fullmatch(r"\d\d:00:00", c)]
    w["n"] = w[hrs].notna().sum(axis=1)
    rank = w.groupby(["City", "Station Name"]).n.sum().reset_index().sort_values("n", ascending=False)
    rank = rank[rank.n >= MIN_HOURS]
    keep = [rank[rank.City == c].head(1) for c in CITIES] + [rank[rank.City == "Delhi"].iloc[1:1 + EXTRA_DELHI]]
    keep = pd.concat(keep).drop_duplicates("Station Name")

    frames = []
    for city, name in zip(keep.City, keep["Station Name"]):
        s = w[w["Station Name"] == name]
        long = s.melt(id_vars="Date", value_vars=hrs, var_name="h", value_name="aqi")
        long["timestamp"] = long.Date + pd.to_timedelta(long.h)
        long = long.set_index("timestamp").sort_index()
        long["aqi"] = long.aqi.where((long.aqi >= 1) & (long.aqi <= 500))        # AQI scale is 0-500
        long = long[long.aqi.notna()]
        long.insert(0, "station", f"{city} - {name}")
        frames.append(long[["station", "aqi"]])
        print(f"OK  {frames[-1].station.iloc[0]:62s} {len(long):6,} hourly values  {long.index.min():%Y-%m-%d} -> {long.index.max():%Y-%m-%d}")
    out = pd.concat(frames)
    out.index.name = "timestamp"
    out.reset_index().to_csv(CLEAN / "aqi_hourly.csv", index=False)
    print(f"\nSaved data/clean/aqi_hourly.csv  ({len(out):,} rows, {out.station.nunique()} stations)")


if __name__ == "__main__":
    main()
