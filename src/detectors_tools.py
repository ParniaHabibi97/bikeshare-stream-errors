from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from detectors import CITY_BOUNDS, get_col, haversine_m
from evaluate_rq3 import calc_metrics, run_detectors

INJECTED_DIR = Path("data/injected")
RESULTS_DIR = Path("results")


def build_reference_station_set(df: pd.DataFrame, min_count: int = 5) -> set[str]:
    """Builds recurring station reference set (used by Pandera/GX reference checks)."""
    s_id = get_col(df, ["start_station_id", "start_station"]).dropna().astype("string").str.strip()
    e_id = get_col(df, ["end_station_id", "end_station"]).dropna().astype("string").str.strip()
    comb = pd.concat([s_id, e_id], ignore_index=True)
    vc = comb.value_counts()
    bad_tokens = {"", "0", "0.0", "-1", "-999", "3000", "3000.0", "null", "none", "nan", "unknown", "TEST_99"}
    return {
        str(k) for k, v in vc.items()
        if v >= min_count and str(k) not in bad_tokens and not str(k).startswith("9999")
    }


def build_stream_feature_matrix(df: pd.DataFrame, system: str) -> pd.DataFrame:
    """Builds multivariate stream features for IsolationForest, PyOD, and River."""
    s_id = get_col(df, ["start_station_id", "start_station"]).astype("string").str.strip()
    e_id = get_col(df, ["end_station_id", "end_station"]).astype("string").str.strip()
    s_lat = pd.to_numeric(get_col(df, ["start_lat", "start_station_latitude"]), errors="coerce")
    s_lng = pd.to_numeric(get_col(df, ["start_lng", "start_lon", "start_station_longitude"]), errors="coerce")
    e_lat = pd.to_numeric(get_col(df, ["end_lat", "end_station_latitude"]), errors="coerce")
    e_lng = pd.to_numeric(get_col(df, ["end_lng", "end_lon", "end_station_longitude"]), errors="coerce")

    valid = s_lat.notna() & s_lng.notna() & e_lat.notna() & e_lng.notna()
    dist_m = pd.Series(np.nan, index=df.index, dtype="float64")
    if valid.any():
        dist_m.loc[valid] = haversine_m(
            s_lat[valid].to_numpy(), s_lng[valid].to_numpy(),
            e_lat[valid].to_numpy(), e_lng[valid].to_numpy(),
        )
    dur = pd.to_numeric(df["duration_sec"], errors="coerce")
    spd = pd.Series(np.nan, index=df.index, dtype="float64")
    pos = (dur > 0) & dist_m.notna()
    spd.loc[pos] = (dist_m[pos] / 1000.0) / (dur[pos] / 3600.0)

    started = pd.to_datetime(df["started_at"], errors="coerce")
    arr_gap = started.diff().dt.total_seconds().fillna(0.0)
    is_disg_ts = (started.dt.year <= 1971).fillna(False).astype(float)
    is_miss = (~valid).astype(float)

    if "duration_reported_sec" in df.columns:
        rep = pd.to_numeric(df["duration_reported_sec"], errors="coerce")
        if system == "indego":
            rep = rep * 60.0
        dur_diff = (dur - rep).abs().fillna(0.0).clip(upper=1e7)
    else:
        dur_diff = pd.Series(0.0, index=df.index, dtype="float64")

    e_vc = e_id.value_counts()
    e_freq = e_id.map(e_vc).fillna(0.0).astype(float)
    med_dist = float(dist_m.median()) if dist_m.notna().any() else 0.0

    # Local hourly arrival density signal (helps catch count_jump spikes)
    hr_key = started.dt.floor("h")
    hr_counts = hr_key.map(hr_key.value_counts()).fillna(0.0).astype(float)

    return pd.DataFrame({
        "dur": np.sign(dur.fillna(0.0)) * np.log1p(dur.fillna(0.0).abs().clip(upper=1e8)),
        "dist": np.log1p(dist_m.fillna(med_dist).clip(lower=0.0)),
        "spd": np.log1p(spd.fillna(0.0).clip(lower=0.0, upper=1e5)),
        "hour": started.dt.hour.fillna(0).astype(float),
        "miss": is_miss,
        "dur_diff_log": np.log1p(dur_diff),
        "neg_arr_gap_log": np.log1p((-arr_gap).clip(lower=0.0)),
        "stale_zero_gap": (arr_gap == 0.0).astype(float),
        "disg_ts": is_disg_ts,
        "end_st_logfreq": np.log1p(e_freq),
        "hr_count_log": np.log1p(hr_counts),
    })


def run_pandera(df: pd.DataFrame, system: str, mode: str = "full") -> np.ndarray:
    """Runs Pandera declarative schema validation (mode='schema' or 'full')."""
    try:
        import pandera.pandas as pa
    except ImportError:
        import pandera as pa

    n = len(df)
    lat_min, lat_max, lon_min, lon_max = CITY_BOUNDS[system]

    s_id = get_col(df, ["start_station_id", "start_station"]).astype("string").str.strip()
    e_id = get_col(df, ["end_station_id", "end_station"]).astype("string").str.strip()
    s_name = get_col(df, ["start_station_name"]).astype("string")
    e_name = get_col(df, ["end_station_name"]).astype("string")
    s_lat = pd.to_numeric(get_col(df, ["start_lat", "start_station_latitude"]), errors="coerce").astype("float64")
    s_lng = pd.to_numeric(get_col(df, ["start_lng", "start_lon", "start_station_longitude"]), errors="coerce").astype("float64")
    e_lat = pd.to_numeric(get_col(df, ["end_lat", "end_station_latitude"]), errors="coerce").astype("float64")
    e_lng = pd.to_numeric(get_col(df, ["end_lng", "end_lon", "end_station_longitude"]), errors="coerce").astype("float64")
    dur = pd.to_numeric(df["duration_sec"], errors="coerce").astype("float64")
    started = pd.to_datetime(df["started_at"], errors="coerce")
    ended = pd.to_datetime(df["ended_at"], errors="coerce")

    work = pd.DataFrame({
        "start_lat": s_lat,
        "start_lng": s_lng,
        "end_lat": e_lat,
        "end_lng": e_lng,
        "duration_sec": dur,
        "start_year": started.dt.year.astype("float64"),
    }, index=pd.RangeIndex(n))

    col_rules = {
        "start_lat": pa.Column(float, pa.Check.in_range(lat_min, lat_max), nullable=False),
        "start_lng": pa.Column(float, pa.Check.in_range(lon_min, lon_max), nullable=False),
        "end_lat": pa.Column(float, pa.Check.in_range(lat_min, lat_max), nullable=False),
        "end_lng": pa.Column(float, pa.Check.in_range(lon_min, lon_max), nullable=False),
        "duration_sec": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "start_year": pa.Column(float, pa.Check.ge(2010.0), nullable=False),
    }

    wide_checks = []
    if mode == "full":
        ref_ids = build_reference_station_set(df, min_count=5)
        work["end_station_id"] = e_id.astype(object)
        col_rules["end_station_id"] = pa.Column(object, pa.Check.isin(ref_ids), nullable=False)

        # Precompute helper vectors cleanly for Pandera wide dataframe checks
        valid_c = s_lat.notna() & s_lng.notna() & e_lat.notna() & e_lng.notna()
        dist_m = pd.Series(np.nan, index=work.index, dtype="float64")
        if valid_c.any():
            dist_m.loc[valid_c] = haversine_m(
                s_lat[valid_c].to_numpy(), s_lng[valid_c].to_numpy(),
                e_lat[valid_c].to_numpy(), e_lng[valid_c].to_numpy(),
            )
        speed_kmh = (dist_m / 1000.0) / (dur / 3600.0)
        work["bad_speed"] = ((dur > 0) & (dist_m > 500.0) & (speed_kmh > 45.0)).fillna(False)

        if "duration_reported_sec" in df.columns:
            rep = pd.to_numeric(df["duration_reported_sec"], errors="coerce")
            rep_s = rep * 60.0 if system == "indego" else rep
            tol = 60.0 if system == "indego" else 2.0
            work["bad_unit_mismatch"] = (rep_s.notna() & dur.notna() & ((rep_s - dur).abs() > tol)).fillna(False)
        else:
            work["bad_unit_mismatch"] = False

        dup_dict = {"s": started, "e": ended, "sid": s_id, "eid": e_id}
        if "bike_id" in df.columns:
            dup_dict["bike_id"] = df["bike_id"]
        work["is_dup"] = pd.DataFrame(dup_dict).duplicated(keep="first").to_numpy()

        bad_fd = pd.Series(False, index=work.index)
        if s_name.notna().any():
            pairs = pd.concat([
                pd.DataFrame({"id": s_id, "name": s_name}),
                pd.DataFrame({"id": e_id, "name": e_name}),
            ], ignore_index=True).dropna()
            nu = pairs.groupby("id")["name"].nunique()
            bad_ids = set(nu[nu > 1].index)
            if bad_ids:
                bad_fd = (s_id.isin(bad_ids) | e_id.isin(bad_ids)).fillna(False)
        work["bad_fd"] = bad_fd.to_numpy()

        arr_diff = started.diff().dt.total_seconds()
        work["bad_ooo"] = (arr_diff < 0).fillna(False).to_numpy()
        work["bad_stale"] = (arr_diff == 0).fillna(False).to_numpy()

        wide_checks = [
            pa.Check(lambda d: ~d["bad_speed"], name="speed_le_45kmh"),
            pa.Check(lambda d: ~d["bad_unit_mismatch"], name="duration_unit_consistent"),
            pa.Check(lambda d: ~d["is_dup"], name="no_duplicate_tuple"),
            pa.Check(lambda d: ~d["bad_fd"], name="fd_station_name"),
            pa.Check(lambda d: ~d["bad_ooo"], name="monotonic_arrival_ts"),
            pa.Check(lambda d: ~d["bad_stale"], name="non_stale_ts"),
        ]

    schema = pa.DataFrameSchema(col_rules, checks=wide_checks, strict=False)
    flagged = np.zeros(n, dtype=bool)
    try:
        schema.validate(work, lazy=True)
    except pa.errors.SchemaErrors as err:
        fc = err.failure_cases
        if fc is not None and "index" in fc.columns:
            bad_idx = pd.to_numeric(fc["index"], errors="coerce").dropna().astype(int).to_numpy()
            bad_idx = bad_idx[(bad_idx >= 0) & (bad_idx < n)]
            flagged[bad_idx] = True
    return flagged


def run_great_expectations(df: pd.DataFrame, system: str, seed: int = 42) -> np.ndarray:
    """Runs Great Expectations row-level validation (supports GX 1.x and legacy 0.18)."""
    import great_expectations as gx

    n = len(df)
    lat_min, lat_max, lon_min, lon_max = CITY_BOUNDS[system]
    ref_ids = sorted(build_reference_station_set(df, min_count=5))

    s_lat = pd.to_numeric(get_col(df, ["start_lat", "start_station_latitude"]), errors="coerce").astype("float64")
    s_lng = pd.to_numeric(get_col(df, ["start_lng", "start_lon", "start_station_longitude"]), errors="coerce").astype("float64")
    e_lat = pd.to_numeric(get_col(df, ["end_lat", "end_station_latitude"]), errors="coerce").astype("float64")
    e_lng = pd.to_numeric(get_col(df, ["end_lng", "end_lon", "end_station_longitude"]), errors="coerce").astype("float64")
    dur = pd.to_numeric(df["duration_sec"], errors="coerce").astype("float64")
    started = pd.to_datetime(df["started_at"], errors="coerce")
    e_id = get_col(df, ["end_station_id", "end_station"]).astype("string").str.strip()
    e_id_obj = e_id.where(e_id.notna(), None).astype(object)

    gx_df = pd.DataFrame({
        "row_idx": np.arange(n, dtype=np.int64),
        "start_lat": s_lat.to_numpy(),
        "start_lng": s_lng.to_numpy(),
        "end_lat": e_lat.to_numpy(),
        "end_lng": e_lng.to_numpy(),
        "duration_sec": dur.to_numpy(),
        "start_year": started.dt.year.astype("float64").to_numpy(),
        "end_station_id": e_id_obj.to_numpy(),
    })

    flagged = np.zeros(n, dtype=bool)
    rf = {"result_format": "COMPLETE", "partial_unexpected_count": 0}

    def mark_from_res(res_obj):
        r = res_obj.result if hasattr(res_obj, "result") else res_obj.get("result", {})
        if isinstance(r, dict):
            u_idx = r.get("unexpected_index_list") or []
            for idx_item in u_idx:
                if isinstance(idx_item, dict):
                    i = idx_item.get("row_idx")
                else:
                    i = idx_item
                if i is not None and 0 <= int(i) < n:
                    flagged[int(i)] = True

    if hasattr(gx, "get_context"):
        # GX 1.x ephemeral API
        ctx = gx.get_context(mode="ephemeral")
        ds = ctx.data_sources.add_pandas(name=f"bs_{seed}_{int(time.time() * 1000) % 100000}")
        asset = ds.add_dataframe_asset(name="trips")
        bdef = asset.add_batch_definition_whole_dataframe("whole")
        batch = bdef.get_batch(batch_parameters={"dataframe": gx_df})
        exps = [
            gx.expectations.ExpectColumnValuesToNotBeNull(column="end_lat"),
            gx.expectations.ExpectColumnValuesToNotBeNull(column="end_lng"),
            gx.expectations.ExpectColumnValuesToBeBetween(column="start_lat", min_value=lat_min, max_value=lat_max),
            gx.expectations.ExpectColumnValuesToBeBetween(column="start_lng", min_value=lon_min, max_value=lon_max),
            gx.expectations.ExpectColumnValuesToBeBetween(column="end_lat", min_value=lat_min, max_value=lat_max),
            gx.expectations.ExpectColumnValuesToBeBetween(column="end_lng", min_value=lon_min, max_value=lon_max),
            gx.expectations.ExpectColumnValuesToBeBetween(column="duration_sec", min_value=0.0001, max_value=86400.0 * 7),
            gx.expectations.ExpectColumnValuesToBeBetween(column="start_year", min_value=2010.0),
            gx.expectations.ExpectColumnValuesToBeInSet(column="end_station_id", value_set=ref_ids),
        ]
        for exp in exps:
            res = batch.validate(exp, result_format=rf)
            mark_from_res(res)
    else:
        # Legacy GX 0.18 fallback
        validator = gx.from_pandas(gx_df)
        mark_from_res(validator.expect_column_values_to_not_be_null("end_lat", result_format=rf))
        mark_from_res(validator.expect_column_values_to_not_be_null("end_lng", result_format=rf))
        mark_from_res(validator.expect_column_values_to_be_between("end_lat", lat_min, lat_max, result_format=rf))
        mark_from_res(validator.expect_column_values_to_be_between("end_lng", lon_min, lon_max, result_format=rf))
        mark_from_res(validator.expect_column_values_to_be_between("duration_sec", 0.0001, 86400.0 * 7, result_format=rf))
        mark_from_res(validator.expect_column_values_to_be_between("start_year", 2010.0, None, result_format=rf))
        mark_from_res(validator.expect_column_values_to_be_in_set("end_station_id", ref_ids, result_format=rf))

    return flagged


def run_iforest_extended(X: np.ndarray, contamination: float, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    train_n = min(50_000, len(X))
    t_idx = rng.choice(len(X), size=train_n, replace=False) if len(X) > train_n else np.arange(len(X))
    iso = IsolationForest(n_estimators=100, contamination=contamination, random_state=seed, n_jobs=-1)
    iso.fit(X[t_idx])
    return iso.predict(X) == -1


def run_pyod_model(model_name: str, X: np.ndarray, contamination: float, seed: int = 42) -> np.ndarray:
    if model_name == "hbos":
        from pyod.models.hbos import HBOS
        clf = HBOS(contamination=contamination)
    elif model_name == "ecod":
        from pyod.models.ecod import ECOD
        clf = ECOD(contamination=contamination)
    else:
        raise ValueError(f"Unknown PyOD model: {model_name}")

    rng = np.random.default_rng(seed)
    if len(X) > 100_000:
        t_idx = rng.choice(len(X), size=100_000, replace=False)
        clf.fit(X[t_idx])
        scores = clf.decision_function(X)
        thr = float(np.quantile(scores, 1.0 - contamination))
        return scores >= thr
    clf.fit(X)
    return clf.labels_ == 1


def run_river_hst(X_df: pd.DataFrame, contamination: float, max_rows: int = 100_000, seed: int = 42) -> tuple[np.ndarray, int]:
    """True online prequential streaming evaluation: score_one BEFORE learn_one."""
    from river import anomaly, compose, preprocessing

    eval_n = len(X_df) if (max_rows <= 0 or len(X_df) <= max_rows) else max_rows
    sub = X_df.iloc[:eval_n]

    model = compose.Pipeline(
        preprocessing.MinMaxScaler(),
        anomaly.HalfSpaceTrees(n_trees=15, height=8, window_size=250, seed=seed),
    )
    scores = np.zeros(eval_n, dtype=np.float64)
    cols = list(sub.columns)
    vals = sub.to_numpy(dtype=np.float64)
    for i in range(eval_n):
        row_d = {cols[j]: float(vals[i, j]) for j in range(len(cols))}
        scores[i] = float(model.score_one(row_d))
        model.learn_one(row_d)

    # Suppress cold-start scores during first window
    if eval_n > 500:
        scores[:250] = 0.0
    thr = float(np.quantile(scores, 1.0 - contamination))
    return (scores >= thr) & (scores > 0.0), eval_n


def evaluate_outage_windows(df: pd.DataFrame, manifest_path: Path) -> dict | None:
    """Checks whether a 0-trip hourly monitor catches injected missing_tuple_window outages."""
    if not manifest_path.exists():
        return None
    with open(manifest_path, "r", encoding="utf-8") as f:
        entries = json.load(f)
    ext_meta = next((e for e in entries if e.get("variant") == "stream_extended"), None)
    if not ext_meta or not ext_meta.get("dropped_windows"):
        return None

    started = pd.to_datetime(df["started_at"], errors="coerce")
    modern = started[started.dt.year > 1971].dropna()
    hourly = modern.dt.floor("h").value_counts().sort_index()
    full_idx = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h")
    hourly = hourly.reindex(full_idx, fill_value=0)
    day_zero = set(hourly[(hourly == 0) & (hourly.index.hour >= 8) & (hourly.index.hour <= 20)].index)

    hits = 0
    total_w = 0
    for w in ext_meta["dropped_windows"]:
        total_w += 1
        w_hrs = pd.date_range(pd.Timestamp(w["start"]), pd.Timestamp(w["end"]) - pd.Timedelta(hours=1), freq="h")
        if any(h in day_zero for h in w_hrs):
            hits += 1
    return {"injected_outage_windows": total_w, "detected_outage_windows": hits, "window_recall": round(hits / total_w, 4) if total_w else np.nan}


def main():
    parser = argparse.ArgumentParser(description="Benchmark real error-detection tools on injected streams.")
    parser.add_argument("system", help="e.g. bergen, bluebikes, or indego")
    parser.add_argument("--tag", default="all")
    parser.add_argument("--variant", default="stream_extended")
    parser.add_argument("--contamination", type=float, default=0.02)
    parser.add_argument("--river-max-rows", type=int, default=100_000, help="0 = full stream (slower in pure Python).")
    parser.add_argument("--skip-gx", action="store_true")
    parser.add_argument("--skip-river", action="store_true")
    parser.add_argument("--include-internal-baselines", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    inj_path = INJECTED_DIR / args.system / f"{args.system}_{args.tag}_{args.variant}.parquet"
    if not inj_path.exists():
        raise FileNotFoundError(f"Injected file not found: {inj_path}")

    print(f"Loading {inj_path} ...")
    df = pd.read_parquet(inj_path)
    # Preserve exact arrival order for stream evaluation
    if "stream_arrival_idx" in df.columns:
        df = df.sort_values("stream_arrival_idx", kind="mergesort").reset_index(drop=True)

    gt_y = df["gt_is_error"].to_numpy(dtype=bool)
    gt_types = df["gt_error_types"].fillna("").astype(str)
    error_types = sorted({t for s in gt_types if s for t in s.split(";")})
    print(f"Rows: {len(df):,} | GT error rows: {int(gt_y.sum()):,} ({gt_y.mean()*100:.3f}%) | Types: {len(error_types)}")

    X_df = build_stream_feature_matrix(df, args.system)
    X = RobustScaler().fit_transform(X_df.to_numpy(dtype=np.float32))

    summary_rows: list[dict] = []
    recall_rows: list[dict] = []

    def record(name: str, y_pred: np.ndarray, runtime_s: float, eval_n: int | None = None):
        n_ev = len(y_pred) if eval_n is None else eval_n
        yt = gt_y[:n_ev]
        yp = y_pred[:n_ev]
        m = calc_metrics(yt, yp)
        summary_rows.append({
            "system": args.system,
            "variant": args.variant,
            "tool": name,
            "eval_rows": n_ev,
            "gt_error_rows_eval": int(yt.sum()),
            "runtime_sec": round(runtime_s, 2),
            **m,
        })
        gt_sub = gt_types.iloc[:n_ev]
        for etype in error_types:
            em = gt_sub.str.contains(etype, regex=False).to_numpy(dtype=bool)
            cnt = int(em.sum())
            if cnt > 0:
                recall_rows.append({
                    "system": args.system,
                    "variant": args.variant,
                    "tool": name,
                    "error_type": etype,
                    "gt_count": cnt,
                    "detected": int(np.sum(em & yp)),
                    "recall": round(float(np.sum(em & yp)) / cnt, 4),
                })
        print(f"  [OK] {name:26s} | P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} | time={runtime_s:.2f}s | rows={n_ev:,}")

    def try_tool(name: str, fn):
        t0 = time.perf_counter()
        try:
            res = fn()
            dt = time.perf_counter() - t0
            if isinstance(res, tuple):
                record(name, res[0], dt, eval_n=res[1])
            else:
                record(name, res, dt)
        except Exception as exc:
            print(f"  [SKIP] {name:26s} -> {type(exc).__name__}: {exc}")

    try_tool("T1a_pandera_schema", lambda: run_pandera(df, args.system, mode="schema"))
    try_tool("T1b_pandera_full", lambda: run_pandera(df, args.system, mode="full"))
    if not args.skip_gx:
        try_tool("T2_great_expectations", lambda: run_great_expectations(df, args.system, seed=args.seed))
    try_tool("T3_sklearn_iforest_ext", lambda: run_iforest_extended(X, args.contamination, seed=args.seed))
    try_tool("T4_pyod_hbos", lambda: run_pyod_model("hbos", X, args.contamination, seed=args.seed))
    try_tool("T5_pyod_ecod", lambda: run_pyod_model("ecod", X, args.contamination, seed=args.seed))
    if not args.skip_river:
        try_tool("T6_river_hst_stream", lambda: run_river_hst(X_df, args.contamination, max_rows=args.river_max_rows, seed=args.seed))

    if args.include_internal_baselines:
        t0 = time.perf_counter()
        internal_preds, _ = run_detectors(df, args.system, seed=args.seed)
        dt = time.perf_counter() - t0
        for bname, bpred in internal_preds.items():
            record(f"INT_{bname}", bpred, dt / len(internal_preds))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sum_df = pd.DataFrame(summary_rows)
    rec_df = pd.DataFrame(recall_rows)
    sum_path = RESULTS_DIR / f"tools_benchmark_{args.system}_{args.tag}_{args.variant}.csv"
    rec_path = RESULTS_DIR / f"tools_per_error_recall_{args.system}_{args.tag}_{args.variant}.csv"
    sum_df.to_csv(sum_path, index=False)
    rec_df.to_csv(rec_path, index=False)

    print("\n" + "=" * 85)
    print(f"TOOLS BENCHMARK SUMMARY ({args.system} | {args.variant})")
    print(sum_df[["tool", "eval_rows", "flag_rate_pct", "precision", "recall", "f1", "runtime_sec"]].to_string(index=False))

    if not rec_df.empty:
        print("\n" + "=" * 85)
        print(f"PER-ERROR-TYPE RECALL ({args.system} | {args.variant})")
        print(rec_df.pivot(index="tool", columns="error_type", values="recall").to_string())

    manifest_ext = RESULTS_DIR / f"injected_manifest_{args.system}_{args.tag}_extended.json"
    outage_eval = evaluate_outage_windows(df, manifest_ext)
    if outage_eval:
        print("\nOutage window detection (missing_tuple_window):", outage_eval)

    print(f"\nSaved:\n  - {sum_path}\n  - {rec_path}")


if __name__ == "__main__":
    main()