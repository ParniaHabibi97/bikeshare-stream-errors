from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from detectors import CITY_BOUNDS, haversine_m

CLEANED_DIR = Path("data/cleaned")
INJECTED_DIR = Path("data/injected")
RESULTS_DIR = Path("results")


def pick_indices(
    candidate_idx: np.ndarray,
    hours: np.ndarray,
    n_errors: int,
    hourly_probs: list[float],
    mode: str,
    burst_fraction: float,
    mean_burst_len: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """انتخاب اندیس ردیف‌ها برای تزریق خطا در سه حالت: uniform، profile، یا burst."""
    if n_errors <= 0 or len(candidate_idx) == 0:
        return np.array([], dtype=int)
    n_errors = min(n_errors, len(candidate_idx))

    if mode == "uniform":
        return np.sort(rng.choice(candidate_idx, size=n_errors, replace=False))

    cand_hours = hours[candidate_idx]
    h_probs = np.array(hourly_probs, dtype=float)
    hour_counts = np.bincount(cand_hours, minlength=24).astype(float)
    weights = np.zeros(len(candidate_idx), dtype=float)
    for h in range(24):
        if hour_counts[h] > 0 and h_probs[h] > 0:
            weights[cand_hours == h] = h_probs[h] / hour_counts[h]

    if weights.sum() <= 0:
        weights = np.ones(len(candidate_idx), dtype=float)
    weights /= weights.sum()

    if burst_fraction <= 0.05 or n_errors < 5:
        return np.sort(rng.choice(candidate_idx, size=n_errors, replace=False, p=weights))

    n_burst_target = int(round(n_errors * min(burst_fraction, 0.85)))
    chosen_pos: set[int] = set()
    b_len_mean = max(2.0, float(mean_burst_len))

    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    batch_size = max(64, n_burst_target)
    pool = np.searchsorted(cdf, rng.random(batch_size))
    pool_i = 0

    attempts = 0
    while len(chosen_pos) < n_burst_target and attempts < n_errors * 5:
        attempts += 1
        if pool_i >= len(pool):
            pool = np.searchsorted(cdf, rng.random(batch_size))
            pool_i = 0
        start_pos = min(int(pool[pool_i]), len(candidate_idx) - 1)
        pool_i += 1
        b_len = max(2, int(rng.poisson(b_len_mean)))
        for offset in range(b_len):
            p = start_pos + offset
            if p < len(candidate_idx) and len(chosen_pos) < n_burst_target:
                chosen_pos.add(p)

    remaining = n_errors - len(chosen_pos)
    if remaining > 0:
        avail_mask = np.ones(len(candidate_idx), dtype=bool)
        if chosen_pos:
            avail_mask[list(chosen_pos)] = False
        avail_pos = np.flatnonzero(avail_mask)
        avail_w = weights[avail_pos]
        if avail_w.sum() <= 0:
            avail_w = np.ones(len(avail_pos), dtype=float)
        avail_w /= avail_w.sum()
        extra = rng.choice(avail_pos, size=min(remaining, len(avail_pos)), replace=False, p=avail_w)
        chosen_pos.update(int(x) for x in extra)

    selected_pos = sorted(chosen_pos)
    return np.sort(candidate_idx[selected_pos])


def shift_ts(ts: pd.Series, seconds: np.ndarray) -> pd.Series:
    """ثانیه‌ها را با دقت میلی‌ثانیه (بدون خطای نانوثانیه) به تاریخ اضافه می‌کند."""
    delta = pd.to_timedelta(np.round(seconds * 1000).astype("int64"), unit="ms")
    res = ts + delta
    if hasattr(ts.dt, "unit"):
        res = res.dt.as_unit(ts.dt.unit)
    return res


def drop_outage_windows(
    df: pd.DataFrame,
    rng: np.random.Generator,
    n_windows: int = 3,
    window_hours: int = 2,
) -> tuple[pd.DataFrame, list[dict]]:
    """حذف کامل سفرها در چند پنجره روزانه (۸ تا ۲۰) برای شبیه‌سازی قطع فید (missing_tuple_window)."""
    started = pd.to_datetime(df["started_at"], errors="coerce")
    hr = started.dt.floor("h")
    vc = hr.value_counts().sort_index()
    daytime_busy = vc[(vc.index.hour >= 9) & (vc.index.hour <= 18 - window_hours) & (vc >= 15)]
    if len(daytime_busy) == 0:
        return df, []

    chosen_starts: list[pd.Timestamp] = []
    cand_hours = daytime_busy.index.to_list()
    rng.shuffle(cand_hours)
    for ts_h in cand_hours:
        if all(abs((ts_h - prev).total_seconds()) >= 48 * 3600 for prev in chosen_starts):
            chosen_starts.append(ts_h)
        if len(chosen_starts) >= n_windows:
            break

    keep_mask = np.ones(len(df), dtype=bool)
    dropped_windows: list[dict] = []
    for w_start in sorted(chosen_starts):
        w_end = w_start + pd.Timedelta(hours=window_hours)
        in_w = (started >= w_start) & (started < w_end)
        cnt = int(in_w.sum())
        if cnt > 0:
            keep_mask &= ~in_w.to_numpy()
            dropped_windows.append({
                "start": w_start.isoformat(),
                "end": w_end.isoformat(),
                "dropped_rows": cnt,
            })

    return df.loc[keep_mask].reset_index(drop=True), dropped_windows


def inject_out_of_order_arrivals(
    df: pd.DataFrame,
    n_ooo: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, int]:
    """تاخیر در ترتیب ورود رکوردها (arr_diff < 0) بدون تغییر started_at."""
    n = len(df)
    if n_ooo <= 0 or n < 100:
        df["stream_arrival_idx"] = np.arange(n, dtype=np.int64)
        return df, 0

    started_ns = pd.to_datetime(df["started_at"], errors="coerce").astype("int64").to_numpy()
    clean_mask = (~df["gt_is_error"]).to_numpy()
    # جلوگیری از انتخاب رکوردهای ابتدایی/انتهایی یا دارای تایم‌استمپ 1970
    valid_yr = (pd.to_datetime(df["started_at"], errors="coerce").dt.year > 1971).fillna(False).to_numpy()

    candidates = np.flatnonzero(clean_mask & valid_yr)
    candidates = candidates[(candidates >= 50) & (candidates < n - 60)]
    if len(candidates) == 0:
        df["stream_arrival_idx"] = np.arange(n, dtype=np.int64)
        return df, 0

    rng.shuffle(candidates)
    moves: list[tuple[int, int]] = []  # (orig_pos, insert_after_pos)
    occupied: set[int] = set()

    for pos in candidates:
        if len(moves) >= n_ooo:
            break
        delay = int(rng.integers(5, 45))
        target = pos + delay
        if target >= n - 2:
            continue
        # تضمین اینکه started_at[target] > started_at[pos] تا arr_diff < 0 قطعی باشد
        if started_ns[target] <= started_ns[pos]:
            continue
        # جلوگیری از تداخل دو جابه‌جایی مجاور
        span = range(pos - 1, target + 2)
        if any(p in occupied for p in span):
            continue
        moves.append((int(pos), int(target)))
        occupied.update(span)

    if not moves:
        df["stream_arrival_idx"] = np.arange(n, dtype=np.int64)
        return df, 0

    moved_set = {src for src, _ in moves}
    insert_map: dict[int, int] = {tgt: src for src, tgt in moves}

    new_order: list[int] = []
    for i in range(n):
        if i not in moved_set:
            new_order.append(i)
        if i in insert_map:
            new_order.append(insert_map[i])

    df = df.iloc[new_order].reset_index(drop=True)
    # برچسب‌گذاری دقیق رکوردهای جابه‌جا شده در موقعیت جدیدشان
    # چون هر src دقیقاً بعد از tgt قرار گرفته و started[src] < started[tgt] است
    new_pos_of_moved = [idx for idx, orig_i in enumerate(new_order) if orig_i in moved_set]
    existing_types = df["gt_error_types"].to_numpy(dtype=object)
    for p in new_pos_of_moved:
        prev = str(existing_types[p]) if existing_types[p] else ""
        parts = set(prev.split(";")) if prev else set()
        parts.add("out_of_order_arrival")
        existing_types[p] = ";".join(sorted(parts))
    df["gt_error_types"] = existing_types
    df.loc[new_pos_of_moved, "gt_is_error"] = True
    df["stream_arrival_idx"] = np.arange(len(df), dtype=np.int64)
    return df, len(new_pos_of_moved)


def inject_dataset(
    df_clean: pd.DataFrame,
    profile: dict,
    system: str,
    variant: str,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """یک دیتاست بنچمارک با برچسب دقیق Ground Truth تولید می‌کند."""
    rng = np.random.default_rng(seed)
    df = df_clean.copy().reset_index(drop=True)

    is_extended = variant == "stream_extended"
    multi_error = variant in ("profile_multi_error", "stream_extended")
    mode = "uniform" if variant == "uniform_1x" else "profile"
    scale = 2.0 if variant == "profile_2x" else 1.0
    force_burst = 0.45 if variant == "profile_burst" else None

    dropped_windows: list[dict] = []
    if is_extended:
        df, dropped_windows = drop_outage_windows(df, rng, n_windows=3, window_hours=2)

    n_rows = len(df)
    hours = df["started_at"].dt.hour.fillna(0).astype(int).to_numpy()
    orig_ts = df["started_at"].copy()  # حفظ ترتیب اصلی برای مرتب‌سازی امن پس از duplicate_tuple

    # نام ستون‌های متناظر هر سیستم
    s_id_col = next((c for c in ["start_station_id", "start_station"] if c in df.columns), None)
    e_id_col = next((c for c in ["end_station_id", "end_station"] if c in df.columns), None)
    s_lat_col = next((c for c in ["start_lat", "start_station_latitude"] if c in df.columns), None)
    s_lng_col = next((c for c in ["start_lng", "start_lon", "start_station_longitude"] if c in df.columns), None)
    e_lat_col = next((c for c in ["end_lat", "end_station_latitude"] if c in df.columns), None)
    e_lng_col = next((c for c in ["end_lng", "end_lon", "end_station_longitude"] if c in df.columns), None)

    for c in (s_lat_col, s_lng_col, e_lat_col, e_lng_col):
        if c:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["duration_sec"] = pd.to_numeric(df["duration_sec"], errors="coerce").astype("float64")
    if "duration_reported_sec" in df.columns:
        df["duration_reported_sec"] = pd.to_numeric(df["duration_reported_sec"], errors="coerce").astype("float64")

    dist_m = haversine_m(
        df[s_lat_col].to_numpy(),
        df[s_lng_col].to_numpy(),
        df[e_lat_col].to_numpy(),
        df[e_lng_col].to_numpy(),
    )

    labels: list[set[str]] = [set() for _ in range(n_rows)]
    touched_dur = np.zeros(n_rows, dtype=bool)
    touched_ts = np.zeros(n_rows, dtype=bool)
    touched_station = np.zeros(n_rows, dtype=bool)

    def add_label(indices: np.ndarray, err_name: str):
        for i in indices:
            labels[int(i)].add(err_name)

    errors_cfg = profile["errors"]
    overall_h_probs = profile["overall_hourly_probs"]
    injected_counts: dict[str, int] = {}

    # ۱. تزریق impossible_speed_45kmh
    cfg = errors_cfg.get("impossible_speed_45kmh", {})
    rate_imp = cfg.get("rate", 0.0)
    if is_extended:
        rate_imp = max(rate_imp, 0.0005)
    n_imp = int(round(rate_imp * n_rows * scale))
    if n_imp > 0:
        cand = np.flatnonzero(np.isfinite(dist_m) & (dist_m > 600.0) & (df["duration_sec"] > 60.0))
        b_frac = force_burst if force_burst is not None else cfg.get("burst_stats", {}).get("burst_fraction", 0.0)
        b_len = cfg.get("burst_stats", {}).get("mean_burst_len", 2.0)
        idx = pick_indices(cand, hours, n_imp, cfg.get("hourly_probs", overall_h_probs), mode, b_frac, b_len, rng)

        if mode == "profile" and cfg.get("empirical_duration_samples"):
            emp = np.array(cfg["empirical_duration_samples"], dtype=float)
            new_durs = rng.choice(emp, size=len(idx), replace=True)
        else:
            new_durs = rng.uniform(5.0, 40.0, size=len(idx))

        max_dur_for_50kmh = (dist_m[idx] / 1000.0) / 50.0 * 3600.0
        new_durs = np.minimum(new_durs, np.maximum(2.0, max_dur_for_50kmh * 0.85))

        df.loc[idx, "duration_sec"] = new_durs
        df.loc[idx, "ended_at"] = shift_ts(df.loc[idx, "started_at"], new_durs)
        if "duration_reported_sec" in df.columns:
            df.loc[idx, "duration_reported_sec"] = np.round(new_durs / 60.0) if system == "indego" else np.round(new_durs)
        touched_dur[idx] = True
        touched_ts[idx] = True
        add_label(idx, "impossible_speed_45kmh")
        injected_counts["impossible_speed_45kmh"] = len(idx)

    # ۲. تزریق fd_station_name
    cfg = errors_cfg.get("fd_station_name", {})
    n_fd = int(round(cfg.get("rate", 0.0) * n_rows * scale))
    if n_fd > 0 and s_id_col and "start_station_name" in df.columns:
        df["start_station_name"] = df["start_station_name"].astype("string")
        if "end_station_name" in df.columns:
            df["end_station_name"] = df["end_station_name"].astype("string")
        if mode == "uniform":
            cand = np.flatnonzero(df["start_station_name"].notna().to_numpy())
            idx = pick_indices(cand, hours, n_fd, overall_h_probs, "uniform", 0.0, 1.0, rng)
            df.loc[idx, "start_station_name"] = df.loc[idx, "start_station_name"] + " (renamed)"
            add_label(idx, "fd_station_name")
            injected_counts["fd_station_name"] = len(idx)
        else:
            vc = df[s_id_col].value_counts()
            chosen_stations = []
            acc = 0
            for sid, cnt in vc.items():
                chosen_stations.append(sid)
                acc += cnt
                if acc >= n_fd:
                    break
            mask_st = df[s_id_col].isin(chosen_stations)
            cand = np.flatnonzero(mask_st.to_numpy())
            idx = cand[: min(n_fd, len(cand))]
            df.loc[idx, "start_station_name"] = df.loc[idx, "start_station_name"] + " (legacy)"
            add_label(idx, "fd_station_name")
            injected_counts["fd_station_name"] = len(idx)

    # ۳. تزریق missing_coords
    cfg = errors_cfg.get("missing_coords", {})
    rate_mc = cfg.get("rate", 0.0)
    if multi_error and rate_mc == 0.0:
        rate_mc = 0.0006
    n_mc = int(round(rate_mc * n_rows * scale))
    if n_mc > 0 and e_lat_col and e_lng_col:
        cand = np.flatnonzero(~touched_dur)
        b_frac = force_burst if force_burst is not None else cfg.get("burst_stats", {}).get("burst_fraction", 0.0)
        b_len = cfg.get("burst_stats", {}).get("mean_burst_len", 2.0)
        idx = pick_indices(cand, hours, n_mc, cfg.get("hourly_probs", overall_h_probs), mode, b_frac, b_len, rng)
        df.loc[idx, e_lat_col] = np.nan
        df.loc[idx, e_lng_col] = np.nan
        add_label(idx, "missing_coords")

        co_timeout = cfg.get("co_occurs_with_25h_timeout_rate", 0.0)
        if mode == "profile":
            if system == "indego":
                if e_id_col:
                    df[e_id_col] = df[e_id_col].astype("string")
                    df.loc[idx, e_id_col] = "3000"
                    touched_station[idx] = True
            elif co_timeout > 0.5 or (multi_error and cfg.get("rate", 0.0) == 0.0):
                if e_id_col:
                    df[e_id_col] = df[e_id_col].astype("string")
                    df.loc[idx, e_id_col] = pd.NA
                    touched_station[idx] = True
                timeout_durs = rng.uniform(89970.0, 89999.0, size=len(idx))
                df.loc[idx, "duration_sec"] = timeout_durs
                df.loc[idx, "ended_at"] = shift_ts(df.loc[idx, "started_at"], timeout_durs)
                if "duration_reported_sec" in df.columns:
                    df.loc[idx, "duration_reported_sec"] = np.round(timeout_durs)
                touched_dur[idx] = True
                touched_ts[idx] = True
                add_label(idx, "classic_missing_station")
        injected_counts["missing_coords"] = len(idx)

    # ۴. تزریق neg_or_zero_duration (بدون تداخل با ردیف‌های دستکاری‌شده قبلی)
    cfg = errors_cfg.get("neg_or_zero_duration", {})
    rate_neg = cfg.get("rate", 0.0)
    if multi_error and rate_neg == 0.0:
       if is_extended:
        rate_neg = max(rate_neg, 0.0004)
        rate_neg = 0.0002
    n_neg = int(round(rate_neg * n_rows * scale))
    if n_neg > 0:
        cand = np.flatnonzero(~touched_dur & ~touched_ts)
        idx = pick_indices(cand, hours, n_neg, cfg.get("hourly_probs", overall_h_probs), mode, force_burst or 0.1, 2.0, rng)
        neg_durs = -rng.uniform(5.0, 3600.0, size=len(idx))
        df.loc[idx, "duration_sec"] = neg_durs
        df.loc[idx, "ended_at"] = shift_ts(df.loc[idx, "started_at"], neg_durs)
        if "duration_reported_sec" in df.columns:
            df.loc[idx, "duration_reported_sec"] = np.round(neg_durs / 60.0) if system == "indego" else np.round(neg_durs)
        touched_dur[idx] = True
        touched_ts[idx] = True
        add_label(idx, "neg_or_zero_duration")
        injected_counts["neg_or_zero_duration"] = len(idx)

    # ۵. تزریق out_of_bounds_coords
    cfg = errors_cfg.get("out_of_bounds_coords", {})
    rate_oob = cfg.get("rate", 0.0)
    if multi_error and rate_oob == 0.0:
        rate_oob = 0.0002 if is_extended else 0.0001
    if is_extended:
        rate_oob = max(rate_oob, 0.0004)
        rate_oob = 0.0002 if is_extended else 0.0001
    n_oob = int(round(rate_oob * n_rows * scale))
    if n_oob > 0 and e_lat_col and e_lng_col:
        lat_min, lat_max, lon_min, lon_max = CITY_BOUNDS[system]
        cand = np.flatnonzero(df[e_lat_col].notna().to_numpy())
        idx = pick_indices(cand, hours, n_oob, cfg.get("hourly_probs", overall_h_probs), mode, force_burst or 0.1, 2.0, rng)
        half = len(idx) // 2
        df.loc[idx[:half], e_lat_col] = 0.0
        df.loc[idx[:half], e_lng_col] = 0.0
        df.loc[idx[half:], e_lat_col] = lat_max + rng.uniform(1.0, 5.0, size=len(idx) - half)
        df.loc[idx[half:], e_lng_col] = lon_max + rng.uniform(1.0, 5.0, size=len(idx) - half)
        add_label(idx, "out_of_bounds_coords")
        injected_counts["out_of_bounds_coords"] = len(idx)

    # --- خطاهای توسعه‌یافته مخصوص واریانت stream_extended ---
    if is_extended:
        # ۶. disguised_epoch_ts (تایم‌استمپ 1970-01-01)
        n_epoch = max(15, int(round(0.0005 * n_rows)))
        cand = np.flatnonzero(~touched_ts & ~touched_dur)
        idx = pick_indices(cand, hours, n_epoch, overall_h_probs, mode, 0.15, 2.0, rng)
        if len(idx) > 0:
            tz = df["started_at"].dt.tz
            epoch_ts = pd.Timestamp("1970-01-01 00:00:00", tz=tz)
            df.loc[idx, "started_at"] = epoch_ts
            df.loc[idx, "ended_at"] = shift_ts(df.loc[idx, "started_at"], df.loc[idx, "duration_sec"].to_numpy())
            touched_ts[idx] = True
            add_label(idx, "disguised_epoch_ts")
            injected_counts["disguised_epoch_ts"] = len(idx)

        # ۷. incorrect_ref_orphan_station (شناسه ناموجود در جدول مرجع ایستگاه‌ها)
        if e_id_col:
            n_orph = max(20, int(round(0.0008 * n_rows)))
            cand = np.flatnonzero(~touched_station)
            idx = pick_indices(cand, hours, n_orph, overall_h_probs, mode, 0.1, 2.0, rng)
            if len(idx) > 0:
                df[e_id_col] = df[e_id_col].astype("string")
                orphan_ids = [f"9999{100 + (k % 900)}" for k in range(len(idx))]
                df.loc[idx, e_id_col] = orphan_ids
                touched_station[idx] = True
                add_label(idx, "incorrect_ref_orphan_station")
                injected_counts["incorrect_ref_orphan_station"] = len(idx)

        # ۸. unit_mismatch_duration (اختلاف واحد دقیقه/ثانیه در duration_reported_sec)
        if "duration_reported_sec" in df.columns:
            n_unit = max(20, int(round(0.0008 * n_rows)))
            cand = np.flatnonzero(~touched_dur & df["duration_reported_sec"].notna().to_numpy() & (df["duration_sec"] > 10.0))
            idx = pick_indices(cand, hours, n_unit, overall_h_probs, mode, 0.2, 3.0, rng)
            if len(idx) > 0:
                # ضرب در ۶۰ برای ایجاد خطای واحد (مثلاً ثبت ثانیه به جای دقیقه یا برعکس)
                df.loc[idx, "duration_reported_sec"] = df.loc[idx, "duration_reported_sec"] * 60.0
                touched_dur[idx] = True
                add_label(idx, "unit_mismatch_duration")
                injected_counts["unit_mismatch_duration"] = len(idx)

        # ۹. stale_timestamp (قفل شدن تایم‌استمپ در رگبارهای ۳ تا ۶ تایی -> arr_diff == 0)
        n_stale_target = max(20, int(round(0.0008 * n_rows)))
        stale_indices: list[int] = []
        started_vals = df["started_at"].to_numpy()
        avail = np.flatnonzero(~touched_ts & ~touched_dur)
        avail = avail[(avail >= 10) & (avail < n_rows - 10)]
        rng.shuffle(avail)
        for p in avail:
            if len(stale_indices) >= n_stale_target:
                break
            b_len = int(rng.integers(3, 7))
            if p + b_len >= n_rows:
                continue
            if touched_ts[p : p + b_len].any() or touched_dur[p : p + b_len].any():
                continue
            # اگر قبلاً ردیف بعدی هم‌زمان بوده رد شو تا فقط ردیف‌های واقعاً قفل‌شده برچسب بخورند
            if started_vals[p + 1] == started_vals[p]:
                continue
            frozen_ts = df.loc[p, "started_at"]
            sub_idx = np.arange(p + 1, p + b_len)
            df.loc[sub_idx, "started_at"] = frozen_ts
            df.loc[sub_idx, "ended_at"] = shift_ts(df.loc[sub_idx, "started_at"], df.loc[sub_idx, "duration_sec"].to_numpy())
            touched_ts[p : p + b_len] = True
            stale_indices.extend(sub_idx.tolist())
        if stale_indices:
            s_arr = np.array(sorted(stale_indices), dtype=int)
            add_label(s_arr, "stale_timestamp")
            injected_counts["stale_timestamp"] = len(s_arr)

    # ثبت ستون‌های Ground Truth قبل از اضافه کردن ردیف‌های Duplicate
    df["gt_error_types"] = [";".join(sorted(s)) for s in labels]
    df["gt_is_error"] = [len(s) > 0 for s in labels]
    df["gt_variant"] = variant
    df["_orig_ts"] = orig_ts

    # ۱۰. تزریق duplicate_tuple
    cfg = errors_cfg.get("duplicate_tuple", {})
    rate_dup = cfg.get("rate", 0.0)
    if multi_error and rate_dup == 0.0:
        rate_dup = 0.0005
    n_dup = int(round(rate_dup * n_rows * scale))
    if n_dup > 0:
        cand = np.flatnonzero((~df["gt_is_error"]).to_numpy())
        idx = pick_indices(cand, hours, n_dup, cfg.get("hourly_probs", overall_h_probs), mode, force_burst or 0.25, 2.5, rng)
        dup_rows = df.iloc[idx].copy()
        dup_rows["gt_error_types"] = "duplicate_tuple"
        dup_rows["gt_is_error"] = True
        dup_rows["gt_variant"] = variant
        df = pd.concat([df, dup_rows], ignore_index=True)
        df = df.sort_values("_orig_ts", kind="mergesort", na_position="last").reset_index(drop=True)
        injected_counts["duplicate_tuple"] = len(dup_rows)

    df = df.drop(columns=["_orig_ts"])

    # ۱۱. تزریق out_of_order_arrival (فقط برای stream_extended، پس از مرتب‌سازی نهایی)
    if is_extended:
        n_ooo = max(30, int(round(0.002 * len(df))))
        df, actual_ooo = inject_out_of_order_arrivals(df, n_ooo, rng)
        if actual_ooo > 0:
            injected_counts["out_of_order_arrival"] = actual_ooo
        if dropped_windows:
            injected_counts["missing_tuple_window_rows"] = sum(w["dropped_rows"] for w in dropped_windows)
    else:
        df["stream_arrival_idx"] = np.arange(len(df), dtype=np.int64)

    meta = {
        "variant": variant,
        "rows": len(df),
        "total_error_rows": int(df["gt_is_error"].sum()),
        "error_rate_pct": round(float(df["gt_is_error"].mean()) * 100.0, 4),
        "injected_counts": injected_counts,
    }
    if dropped_windows:
        meta["dropped_windows"] = dropped_windows
    return df, meta


def main():
    parser = argparse.ArgumentParser(description="Inject realistic and baseline errors into cleaned stream (RQ3).")
    parser.add_argument("system", help="System name, e.g. bergen, bluebikes, or indego")
    parser.add_argument("--tag", default="all", help="Tag matching cleaned/profile files, e.g. all or 202507_202508_202509")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only-extended", action="store_true", help="Generate only the stream_extended benchmark variant.")
    args = parser.parse_args()

    clean_path = CLEANED_DIR / args.system / f"{args.system}_{args.tag}_cleaned.parquet"
    profile_path = RESULTS_DIR / f"error_profile_{args.system}_{args.tag}.json"

    if not clean_path.exists():
        raise FileNotFoundError(f"Cleaned file not found: {clean_path}")
    if not profile_path.exists():
        raise FileNotFoundError(f"Profile JSON not found: {profile_path}. Run profile_errors.py first.")

    df_clean = pd.read_parquet(clean_path)
    with open(profile_path, "r", encoding="utf-8") as f:
        profile = json.load(f)

    out_dir = INJECTED_DIR / args.system
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.only_extended:
        variants = ["stream_extended"]
    else:
        variants = [
            "profile_1x",
            "uniform_1x",
            "profile_2x",
            "profile_burst",
            "profile_multi_error",
            "stream_extended",
        ]

    summary = []
    for i, var in enumerate(variants):
        df_inj, meta = inject_dataset(df_clean, profile, args.system, var, seed=args.seed + i)
        out_file = out_dir / f"{args.system}_{args.tag}_{var}.parquet"
        df_inj.to_parquet(out_file, index=False)
        meta["file"] = str(out_file)
        summary.append(meta)
        print(
            f"[OK] {var:20s} -> {out_file.name} | "
            f"error_rows={meta['total_error_rows']:,} ({meta['error_rate_pct']:.3f}%) | "
            f"breakdown={meta['injected_counts']}"
        )

    if args.only_extended:
        manifest_path = RESULTS_DIR / f"injected_manifest_{args.system}_{args.tag}_extended.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved extended benchmark manifest to: {manifest_path}")
    else:
        manifest_path = RESULTS_DIR / f"injected_manifest_{args.system}_{args.tag}.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        ext_summary = [m for m in summary if m["variant"] == "stream_extended"]
        ext_manifest_path = RESULTS_DIR / f"injected_manifest_{args.system}_{args.tag}_extended.json"
        with open(ext_manifest_path, "w", encoding="utf-8") as f:
            json.dump(ext_summary, f, indent=2)
        print(f"\nSaved benchmark manifests to:\n  - {manifest_path}\n  - {ext_manifest_path}")


if __name__ == "__main__":
    main()