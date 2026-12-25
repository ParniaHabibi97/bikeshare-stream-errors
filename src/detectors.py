from __future__ import annotations

import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

EXTRACTED_DIR = Path("data/extracted")
RESULTS_DIR = Path("results")

# محدوده جغرافیایی تقریبی هر شهر (lat_min, lat_max, lon_min, lon_max)
CITY_BOUNDS = {
    "baywheels": (37.10, 38.00, -122.60, -121.70),
    "bergen": (60.20, 60.55, 5.10, 5.55),
    "bluebikes": (42.15, 42.60, -71.35, -70.85),
    "capitalbikeshare": (38.70, 39.20, -77.45, -76.80),
    "citibike_jc": (40.50, 41.00, -74.25, -73.70),
    "divvy": (41.60, 42.15, -87.95, -87.45),
    "indego": (39.80, 40.20, -75.35, -74.90),
    "oslo": (59.80, 60.05, 10.55, 10.95),
}

DISGUISED_VALUES = {"0", "0.0", "null", "none", "nan", "n/a", "na", "unknown", "-"}


def get_col(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    for c in candidates:
        if c in df.columns:
            return df[c]
    return pd.Series(pd.NA, index=df.index, dtype="string")


def haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    """محاسبه فاصله خط مستقیم بین دو مختصات بر حسب متر."""
    r = 6_371_000.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def expected_period_from_filename(filename: str) -> tuple[int, set[int]] | None:
    """سال و ماه(های) مورد انتظار را از نام فایل استخراج می‌کند."""
    name = filename.lower()
    # حالت 202501-...
    m = re.search(r"(202[0-9])(0[1-9]|1[0-2])", name)
    if m:
        return int(m.group(1)), {int(m.group(2))}
    # حالت 01 2025.parquet (نروژ)
    m = re.search(r"(0[1-9]|1[0-2])\s+(202[0-9])", name)
    if m:
        return int(m.group(2)), {int(m.group(1))}
    # حالت 2025-q1 (Indego)
    m = re.search(r"(202[0-9])[-_]?q([1-4])", name)
    if m:
        year, q = int(m.group(1)), int(m.group(2))
        return year, set(range((q - 1) * 3 + 1, q * 3 + 1))
    return None


def analyze_file(
    path: Path,
    system: str,
    station_names_map: dict[str, set[str]],
) -> tuple[dict, list[dict]]:
    df = pd.read_parquet(path)
    n = len(df)
    if n == 0:
        return {"system": system, "file": path.name, "rows": 0}, []

    # تطبیق نام ستون‌ها در هر ۳ پلتفرم
    trip_id = get_col(df, ["ride_id", "trip_id"]).astype("string")
    s_id = get_col(df, ["start_station_id", "start_station"]).astype("string")
    e_id = get_col(df, ["end_station_id", "end_station"]).astype("string")
    s_name = get_col(df, ["start_station_name"]).astype("string")
    e_name = get_col(df, ["end_station_name"]).astype("string")

    s_lat = pd.to_numeric(get_col(df, ["start_lat", "start_station_latitude"]), errors="coerce")
    s_lng = pd.to_numeric(get_col(df, ["start_lng", "start_lon", "start_station_longitude"]), errors="coerce")
    e_lat = pd.to_numeric(get_col(df, ["end_lat", "end_station_latitude"]), errors="coerce")
    e_lng = pd.to_numeric(get_col(df, ["end_lng", "end_lon", "end_station_longitude"]), errors="coerce")
    
    started = df["started_at"]
    ended = df["ended_at"]
    dur = df["duration_sec"]

    # 1. Missing Values
    m_missing_station = s_id.isna() | (s_id.str.strip() == "") | e_id.isna() | (e_id.str.strip() == "")
    m_missing_coords = s_lat.isna() | s_lng.isna() | e_lat.isna() | e_lng.isna()

    # 2. Disguised Missing Values
    m_zero_coords = (
        ((s_lat.abs() < 1e-4) & (s_lng.abs() < 1e-4))
        | ((e_lat.abs() < 1e-4) & (e_lng.abs() < 1e-4))
    )
    m_disguised_id = (
        s_id.str.strip().str.lower().isin(DISGUISED_VALUES)
        | e_id.str.strip().str.lower().isin(DISGUISED_VALUES)
    )
    m_disguised = m_zero_coords | m_disguised_id

    # 3. Domain Constraint Violations
    m_neg_zero_dur = dur <= 0

    lat_min, lat_max, lon_min, lon_max = CITY_BOUNDS[system]
    valid_s = s_lat.notna() & s_lng.notna() & ~((s_lat.abs() < 1e-4) & (s_lng.abs() < 1e-4))
    valid_e = e_lat.notna() & e_lng.notna() & ~((e_lat.abs() < 1e-4) & (e_lng.abs() < 1e-4))
    m_oob_coords = (
        (valid_s & (~s_lat.between(lat_min, lat_max) | ~s_lng.between(lon_min, lon_max)))
        | (valid_e & (~e_lat.between(lat_min, lat_max) | ~e_lng.between(lon_min, lon_max)))
    )

    period = expected_period_from_filename(path.name)
    if period and started.notna().any():
        exp_year, exp_months = period
        m_out_of_period = started.notna() & (
            (started.dt.year != exp_year) | (~started.dt.month.isin(exp_months))
        )
    else:
        m_out_of_period = pd.Series(False, index=df.index)

    # 4. Attribute Dependency Violations
    both_coords = valid_s & valid_e
    dist_m = pd.Series(np.nan, index=df.index, dtype="float64")
    if both_coords.any():
        dist_m.loc[both_coords] = haversine_m(
            s_lat[both_coords].to_numpy(),
            s_lng[both_coords].to_numpy(),
            e_lat[both_coords].to_numpy(),
            e_lng[both_coords].to_numpy(),
        )
    speed_kmh = (dist_m / 1000.0) / (dur / 3600.0)
    # سرعت بالای ۴۵ کیلومتر بر ساعت برای مسافت بالای ۵۰۰ متر
    m_impossible_speed = (dur > 0) & (dist_m > 500.0) & (speed_kmh > 45.0)

    if "duration_reported_sec" in df.columns:
        rep = df["duration_reported_sec"]
        if system == "indego":
            # در Indego ستون duration بر حسب دقیقه گزارش می‌شود
            m_dur_mismatch = rep.notna() & dur.notna() & ((rep * 60.0 - dur).abs() > 60.0)
        else:
            m_dur_mismatch = rep.notna() & dur.notna() & ((rep - dur).abs() > 2.0)
    else:
        m_dur_mismatch = pd.Series(False, index=df.index)

    # 5. FD Violation (ثبت جفت‌های station_id -> station_name برای تحلیل در کل سیستم)
    if s_name.notna().any():
        for sid, sname in zip(s_id.dropna(), s_name.loc[s_id.notna()]):
            if pd.notna(sname) and str(sname).strip():
                station_names_map.setdefault(str(sid).strip(), set()).add(str(sname).strip())
        for eid, ename in zip(e_id.dropna(), e_name.loc[e_id.notna()]):
            if pd.notna(ename) and str(ename).strip():
                station_names_map.setdefault(str(eid).strip(), set()).add(str(ename).strip())

    # 6. Duplicate Tuples
    if trip_id.notna().any():
        m_dup_id = trip_id.notna() & trip_id.duplicated(keep="first")
    else:
        m_dup_id = pd.Series(False, index=df.index)
    m_dup_tuple = pd.DataFrame(
        {"s": started, "e": ended, "sid": s_id, "eid": e_id}
    ).duplicated(keep="first")

    # 7. Outlier Indicators
    m_very_short = (dur > 0) & (dur < 60.0)
    m_long_2h = dur > 7200.0
    m_long_24h = dur > 86400.0

    # 8. Streaming Indicators (بررسی ترتیب رسیدن رکوردها و قطعی‌های روزانه)
    valid_ts = started.dropna()
    out_of_order_count = int((valid_ts.diff().dt.total_seconds() < 0).sum()) if len(valid_ts) > 1 else 0

    daytime_zero_hours = 0
    if len(valid_ts) > 0:
        hourly = valid_ts.dt.floor("h").value_counts().sort_index()
        full_idx = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h")
        hourly = hourly.reindex(full_idx, fill_value=0)
        daytime = hourly[(hourly.index.hour >= 8) & (hourly.index.hour <= 20)]
        daytime_zero_hours = int((daytime == 0).sum())

    masks = {
        "missing_station_id": m_missing_station,
        "missing_coords": m_missing_coords,
        "disguised_missing": m_disguised,
        "neg_or_zero_duration": m_neg_zero_dur,
        "out_of_bounds_coords": m_oob_coords,
        "out_of_period_timestamp": m_out_of_period,
        "impossible_speed_45kmh": m_impossible_speed,
        "duration_mismatch": m_dur_mismatch,
        "duplicate_id": m_dup_id,
        "duplicate_tuple": m_dup_tuple,
        "very_short_under_60s": m_very_short,
        "long_over_2h": m_long_2h,
        "long_over_24h": m_long_24h,
    }

    row_summary = {
        "system": system,
        "file": path.name,
        "rows": n,
        "out_of_order_raw": out_of_order_count,
        "daytime_zero_hours": daytime_zero_hours,
    }
    for err_name, mask in masks.items():
        row_summary[err_name] = int(mask.sum())

    # توزیع ساعتی خطاها (0..23) برای پروفایل واقعی RQ3
    hourly_rows: list[dict] = []
    hours = started.dt.hour
    for err_name, mask in masks.items():
        if mask.any():
            counts = hours[mask].value_counts()
            for hr, cnt in counts.items():
                if pd.notna(hr):
                    hourly_rows.append({
                        "system": system,
                        "error_type": err_name,
                        "hour": int(hr),
                        "count": int(cnt),
                    })

    return row_summary, hourly_rows


def run_system(system: str) -> tuple[list[dict], list[dict], dict]:
    sys_dir = EXTRACTED_DIR / system
    files = sorted(sys_dir.glob("*.parquet"))
    if not files:
        return [], [], {}

    station_names_map: dict[str, set[str]] = {}
    file_rows: list[dict] = []
    hourly_all: list[dict] = []

    for f in tqdm(files, desc=f"Detecting {system}"):
        summary, hourly = analyze_file(f, system, station_names_map)
        file_rows.append(summary)
        hourly_all.extend(hourly)

    # تعداد ایستگاه‌هایی که بیش از یک نام مختلف داشته‌اند (FD Violation)
    fd_stations = sum(1 for names in station_names_map.values() if len(names) > 1)
    fd_info = {
        "system": system,
        "unique_stations": len(station_names_map),
        "stations_with_multiple_names": fd_stations,
    }
    return file_rows, hourly_all, fd_info


def main():
    parser = argparse.ArgumentParser(description="Run real-world error detectors on extracted Parquet streams.")
    parser.add_argument("systems", nargs="*", help="Optional system names (default: all).")
    args = parser.parse_args()

    systems = args.systems or sorted(p.name for p in EXTRACTED_DIR.iterdir() if p.is_dir())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_file_rows: list[dict] = []
    all_hourly: list[dict] = []
    all_fd: list[dict] = []

    for system in systems:
        f_rows, h_rows, fd_info = run_system(system)
        all_file_rows.extend(f_rows)
        all_hourly.extend(h_rows)
        if fd_info:
            all_fd.append(fd_info)

    file_df = pd.DataFrame(all_file_rows)
    file_df.to_csv(RESULTS_DIR / "error_counts_by_file.csv", index=False)

    num_cols = [c for c in file_df.columns if c not in {"system", "file"}]
    sys_df = file_df.groupby("system", as_index=False)[num_cols].sum()
    fd_df = pd.DataFrame(all_fd)
    sys_df = sys_df.merge(fd_df, on="system", how="left")
    sys_df.to_csv(RESULTS_DIR / "error_summary_by_system.csv", index=False)

    if all_hourly:
        hourly_df = (
            pd.DataFrame(all_hourly)
            .groupby(["system", "error_type", "hour"], as_index=False)["count"]
            .sum()
        )
        hourly_df.to_csv(RESULTS_DIR / "error_hourly_profile.csv", index=False)

    print(f"\nSaved results to: {RESULTS_DIR.resolve()}")
    print("\n=== Error Summary by System (counts) ===")
    key_cols = [
        "system", "rows", "missing_station_id", "missing_coords", "disguised_missing",
        "neg_or_zero_duration", "out_of_bounds_coords", "impossible_speed_45kmh",
        "duplicate_tuple", "stations_with_multiple_names"
    ]
    print(sys_df[key_cols].to_string(index=False))


if __name__ == "__main__":
    main()