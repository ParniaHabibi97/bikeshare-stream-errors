from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from detectors import CITY_BOUNDS, get_col, haversine_m

EXTRACTED_DIR = Path("data/extracted")
RESULTS_DIR = Path("results")


def quick_diagnostics():
    print("=" * 70)
    print("DIAGNOSTIC 1: Missing station_id by rideable_type (Bluebikes & Divvy, 1 sample month)")
    for sys_name, fname in [
        ("bluebikes", "202507-bluebikes-tripdata.parquet"),
        ("divvy", "202507-divvy-tripdata.parquet"),
    ]:
        p = EXTRACTED_DIR / sys_name / fname
        if p.exists():
            df = pd.read_parquet(p)
            miss = df["start_station_id"].isna() | df["end_station_id"].isna()
            tbl = pd.crosstab(df["rideable_type"], miss, margins=True)
            tbl.columns = ["has_station", "missing_station", "total"]
            print(f"\n[{sys_name} - {fname}]")
            print(tbl.to_string())

    print("\n" + "=" * 70)
    print("DIAGNOSTIC 2: Top station pairs causing impossible speed (>45 km/h) in Bergen")
    bergen_files = sorted((EXTRACTED_DIR / "bergen").glob("*.parquet"))
    if bergen_files:
        bdf = pd.concat([pd.read_parquet(f) for f in bergen_files], ignore_index=True)
        s_lat = pd.to_numeric(bdf["start_station_latitude"], errors="coerce")
        s_lng = pd.to_numeric(bdf["start_station_longitude"], errors="coerce")
        e_lat = pd.to_numeric(bdf["end_station_latitude"], errors="coerce")
        e_lng = pd.to_numeric(bdf["end_station_longitude"], errors="coerce")
        dist_m = haversine_m(s_lat, s_lng, e_lat, e_lng)
        speed = (dist_m / 1000.0) / (bdf["duration_sec"] / 3600.0)
        imp = bdf[(bdf["duration_sec"] > 0) & (dist_m > 500) & (speed > 45)].copy()
        imp["dist_m"] = dist_m[imp.index].round(1)
        imp["speed_kmh"] = speed[imp.index].round(1)
        print(f"Total impossible-speed trips in Bergen: {len(imp)}")
        print("\nTop 10 station pairs:")
        top_pairs = (
            imp.groupby(["start_station_name", "end_station_name"])
            .agg(count=("duration_sec", "size"), median_dur_s=("duration_sec", "median"), median_speed=("speed_kmh", "median"))
            .sort_values("count", ascending=False)
            .head(10)
        )
        print(top_pairs.to_string())

    print("\n" + "=" * 70)
    print("DIAGNOSTIC 3: Why does Indego have 41,621 duplicate_tuple?")
    indego_files = sorted((EXTRACTED_DIR / "indego").glob("*.parquet"))
    if indego_files:
        idf = pd.read_parquet(indego_files[0])
        print("Sample raw timestamps in Indego:")
        print(idf[["trip_id", "start_time", "end_time", "start_station", "end_station", "duration"]].head(5).to_string())
        dup_mask = idf.duplicated(subset=["started_at", "ended_at", "start_station", "end_station"], keep=False)
        print(f"\nSample rows flagged as duplicate_tuple in {indego_files[0].name}:")
        print(
            idf.loc[dup_mask, ["trip_id", "start_time", "end_time", "start_station", "end_station", "bike_id", "duration"]]
            .sort_values(["start_time", "start_station"])
            .head(8)
            .to_string()
        )


def build_stratified_audit_sample(n_per_type: int = 15, seed: int = 42):
    """
    نمونه طبقه‌بندی‌شده از خطاهای واقعی (از برگن + یک ماه Bluebikes + یک فصل Indego)
    برای ممیزی دستی و محاسبه Precision/Recall در RQ1 می‌سازد.
    """
    rng = np.random.default_rng(seed)
    samples = []

    sources = [
        ("bergen", sorted((EXTRACTED_DIR / "bergen").glob("*.parquet"))),
        ("bluebikes", [EXTRACTED_DIR / "bluebikes" / "202507-bluebikes-tripdata.parquet"]),
        ("indego", [EXTRACTED_DIR / "indego" / "indego-trips-2025-q3.parquet"]),
    ]

    for system, files in sources:
        files = [f for f in files if f.exists()]
        if not files:
            continue
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

        s_id = get_col(df, ["start_station_id", "start_station"]).astype("string")
        e_id = get_col(df, ["end_station_id", "end_station"]).astype("string")
        s_lat = pd.to_numeric(get_col(df, ["start_lat", "start_station_latitude"]), errors="coerce")
        s_lng = pd.to_numeric(get_col(df, ["start_lng", "start_lon", "start_station_longitude"]), errors="coerce")
        e_lat = pd.to_numeric(get_col(df, ["end_lat", "end_station_latitude"]), errors="coerce")
        e_lng = pd.to_numeric(get_col(df, ["end_lng", "end_lon", "end_station_longitude"]), errors="coerce")
        dur = df["duration_sec"]

        valid_coords = s_lat.notna() & s_lng.notna() & e_lat.notna() & e_lng.notna()
        dist_m = pd.Series(np.nan, index=df.index)
        dist_m.loc[valid_coords] = haversine_m(
            s_lat[valid_coords], s_lng[valid_coords], e_lat[valid_coords], e_lng[valid_coords]
        )
        speed_kmh = (dist_m / 1000.0) / (dur / 3600.0)
        lat_min, lat_max, lon_min, lon_max = CITY_BOUNDS[system]

        rules = {
            "missing_station_id": s_id.isna() | e_id.isna(),
            "missing_coords": ~valid_coords,
            "neg_or_zero_duration": dur <= 0,
            "out_of_bounds_coords": valid_coords & (
                ~s_lat.between(lat_min, lat_max) | ~s_lng.between(lon_min, lon_max)
                | ~e_lat.between(lat_min, lat_max) | ~e_lng.between(lon_min, lon_max)
            ),
            "impossible_speed_45kmh": (dur > 0) & (dist_m > 500) & (speed_kmh > 45),
            "very_short_under_60s": (dur > 0) & (dur < 60),
            "long_over_2h": dur > 7200,
        }

        for err_type, mask in rules.items():
            idx = df.index[mask].to_numpy()
            if len(idx) == 0:
                continue
            take = min(n_per_type, len(idx))
            chosen = rng.choice(idx, size=take, replace=False)
            for i in chosen:
                samples.append({
                    "system": system,
                    "source_file": df.at[i, "source_file"],
                    "flagged_error_type": err_type,
                    "started_at": df.at[i, "started_at"],
                    "ended_at": df.at[i, "ended_at"],
                    "duration_sec": dur.at[i],
                    "distance_m": round(float(dist_m.at[i]), 1) if pd.notna(dist_m.at[i]) else np.nan,
                    "speed_kmh": round(float(speed_kmh.at[i]), 1) if pd.notna(speed_kmh.at[i]) else np.nan,
                    "start_station_id": s_id.at[i],
                    "end_station_id": e_id.at[i],
                    "rideable_type": df.at[i, "rideable_type"] if "rideable_type" in df.columns else "",
                    "audit_label": "",  # confirmed | plausible_but_rare | not_assessable
                    "notes": "",
                })

    out_path = RESULTS_DIR / "audit_sample.csv"
    pd.DataFrame(samples).to_csv(out_path, index=False)
    print("\n" + "=" * 70)
    print(f"Audit sample saved to: {out_path} ({len(samples)} rows)")


if __name__ == "__main__":
    quick_diagnostics()
    build_stratified_audit_sample(n_per_type=15)