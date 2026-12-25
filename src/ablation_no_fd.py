from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from evaluate_rq3 import (
    EXTRACTED_DIR,
    INJECTED_DIR,
    RESULTS_DIR,
    VARIANTS,
    calc_metrics,
    js_divergence_base2,
    run_detectors,
)
from profile_errors import compute_hourly_probs

NON_FD_KEYS = [
    "impossible_speed_45kmh",
    "missing_coords",
    "out_of_bounds_coords",
    "neg_or_zero_duration",
    "duplicate_tuple",
    "classic_missing_station",
]


def gt_has_non_fd(gt_series: pd.Series) -> np.ndarray:
    target = set(NON_FD_KEYS)
    return np.array(
        [bool(target.intersection(s.split(";"))) if s else False for s in gt_series.fillna("").astype(str)],
        dtype=bool,
    )


def run_ablation(system: str, tag: str, months: list[str] | None = None):
    raw_files = sorted((EXTRACTED_DIR / system).glob("*.parquet"))
    if months:
        raw_files = [f for f in raw_files if any(m in f.name for m in months)]
    print(f"Loading REAL raw stream for '{system}' ({len(raw_files)} files)...")
    df_real = pd.concat([pd.read_parquet(f) for f in raw_files], ignore_index=True)
    df_real = df_real.sort_values("started_at", kind="mergesort", na_position="last").reset_index(drop=True)

    real_preds, real_flags = run_detectors(df_real, system)
    real_y = np.zeros(len(df_real), dtype=bool)
    for k in NON_FD_KEYS:
        real_y |= real_flags[k].to_numpy(dtype=bool)
    real_preds["D1_domain_rules_no_fd"] = real_y
    del real_preds["D1_domain_rules"]

    real_hourly = compute_hourly_probs(df_real["started_at"].dt.hour, pd.Series(real_y))
    det_rows = [
        {"dataset": "real_raw", "detector": name, **calc_metrics(real_y, pred)}
        for name, pred in real_preds.items()
    ]
    del df_real

    js_rows = []
    for var in VARIANTS:
        inj_path = INJECTED_DIR / system / f"{system}_{tag}_{var}.parquet"
        if not inj_path.exists():
            continue
        print(f"Evaluating (no-FD) variant: {var} ...")
        df_inj = pd.read_parquet(inj_path)
        gt_y = gt_has_non_fd(df_inj["gt_error_types"])
        inj_hourly = compute_hourly_probs(df_inj["started_at"].dt.hour, pd.Series(gt_y))
        js_rows.append({
            "variant": var,
            "error_rows_no_fd": int(gt_y.sum()),
            "js_div_no_fd": js_divergence_base2(real_hourly, inj_hourly),
        })

        preds, flags = run_detectors(df_inj, system)
        d1_no_fd = np.zeros(len(df_inj), dtype=bool)
        for k in NON_FD_KEYS:
            d1_no_fd |= flags[k].to_numpy(dtype=bool)
        preds["D1_domain_rules_no_fd"] = d1_no_fd
        del preds["D1_domain_rules"]

        for name, pred in preds.items():
            det_rows.append({"dataset": var, "detector": name, **calc_metrics(gt_y, pred)})
        del df_inj

    det_df = pd.DataFrame(det_rows)
    js_df = pd.DataFrame(js_rows)

    real_sub = det_df[det_df["dataset"] == "real_raw"].set_index("detector")
    order = list(real_sub.index)
    tau_rows = []
    for var in js_df["variant"]:
        sub = det_df[det_df["dataset"] == var].set_index("detector").reindex(order)
        tau_f1, p_f1 = kendalltau(real_sub["f1"], sub["f1"])
        tau_rows.append({
            "variant": var,
            "kendall_tau_f1_no_fd": round(float(tau_f1), 4) if np.isfinite(tau_f1) else np.nan,
            "p_value_f1_no_fd": round(float(p_f1), 4) if np.isfinite(p_f1) else np.nan,
        })
    tau_df = pd.DataFrame(tau_rows)
    summary_df = js_df.merge(tau_df, on="variant")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    det_df.to_csv(RESULTS_DIR / f"rq3_ablation_no_fd_detectors_{system}_{tag}.csv", index=False)
    summary_df.to_csv(RESULTS_DIR / f"rq3_ablation_no_fd_summary_{system}_{tag}.csv", index=False)

    print("\n" + "=" * 75)
    print(f"NO-FD ABLATION SUMMARY ({system})")
    print(summary_df.to_string(index=False))
    print("\n" + "=" * 75)
    print(f"NO-FD DETECTOR F1 PIVOT ({system})")
    print(det_df.pivot(index="detector", columns="dataset", values="f1").to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("system")
    parser.add_argument("--tag", default="all")
    parser.add_argument("--months", nargs="*")
    args = parser.parse_args()
    run_ablation(args.system, args.tag, args.months)