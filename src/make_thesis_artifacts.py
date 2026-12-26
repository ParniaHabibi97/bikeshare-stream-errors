from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")
OUT_DIR = RESULTS_DIR / "thesis_artifacts"

SYSTEMS = [
    ("bergen", "all", "Bergen (Norway)"),
    ("indego", "all", "Indego (Bcycle)"),
    ("bluebikes", "202507_202508_202509", "Bluebikes (Lyft)"),
]

TOOL_ORDER = [
    "T1a_pandera_schema",
    "T1b_pandera_full",
    "T2_great_expectations",
    "T3_sklearn_iforest_ext",
    "T4_pyod_hbos",
    "T5_pyod_ecod",
    "T6_river_hst_stream",
    "INT_D1_domain_rules",
    "INT_D2_schema_expectation",
    "INT_D3_rolling_zscore",
    "INT_D4_global_iqr",
    "INT_D5_isolation_forest",
]

TOOL_LABELS = {
    "T1a_pandera_schema": "Pandera (Schema)",
    "T1b_pandera_full": "Pandera (Full Rules)",
    "T2_great_expectations": "Great Expectations",
    "T3_sklearn_iforest_ext": "Sklearn IForest",
    "T4_pyod_hbos": "PyOD HBOS",
    "T5_pyod_ecod": "PyOD ECOD",
    "T6_river_hst_stream": "River HST (Stream)",
    "INT_D1_domain_rules": "Internal: Domain Rules",
    "INT_D2_schema_expectation": "Internal: Schema",
    "INT_D3_rolling_zscore": "Internal: Rolling Z",
    "INT_D4_global_iqr": "Internal: Global IQR",
    "INT_D5_isolation_forest": "Internal: IForest",
}

ERROR_LABELS = {
    "missing_coords": "Missing Coords",
    "classic_missing_station": "Missing Station (Classic)",
    "neg_or_zero_duration": "Neg/Zero Duration",
    "out_of_bounds_coords": "Out-of-Bounds Coords",
    "disguised_epoch_ts": "Disguised Epoch (1970)",
    "incorrect_ref_orphan_station": "Orphan Station Ref",
    "impossible_speed_45kmh": "Impossible Speed",
    "unit_mismatch_duration": "Duration Unit Mismatch",
    "duplicate_tuple": "Duplicate Tuple",
    "fd_station_name": "FD: Station Name",
    "out_of_order_arrival": "Out-of-Order Arrival",
    "stale_timestamp": "Stale Timestamp",
}


def load_all_results() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    bench_dfs, recall_dfs, meta_rows = [], [], []

    for sys_id, tag, label in SYSTEMS:
        b_path = RESULTS_DIR / f"tools_benchmark_{sys_id}_{tag}_stream_extended.csv"
        r_path = RESULTS_DIR / f"tools_per_error_recall_{sys_id}_{tag}_stream_extended.csv"
        m_path = RESULTS_DIR / f"injected_manifest_{sys_id}_{tag}_extended.json"

        b_df = pd.read_csv(b_path)
        b_df["platform_label"] = label
        bench_dfs.append(b_df)

        r_df = pd.read_csv(r_path)
        r_df["platform_label"] = label
        recall_dfs.append(r_df)

        if m_path.exists():
            with open(m_path, "r", encoding="utf-8") as f:
                entries = json.load(f)
            ext = next((e for e in entries if e.get("variant") == "stream_extended"), entries[0])
            dw = ext.get("dropped_windows", [])
            meta_rows.append({
                "System": label,
                "Rows": int(ext["rows"]),
                "GT Error Rows": int(ext["total_error_rows"]),
                "Error Rate (%)": round(float(ext["error_rate_pct"]), 3),
                "Error Types": int(r_df["error_type"].nunique()),
                "Outage Windows": len(dw),
                "Dropped Outage Rows": sum(int(w["dropped_rows"]) for w in dw),
            })

    return (
        pd.concat(bench_dfs, ignore_index=True),
        pd.concat(recall_dfs, ignore_index=True),
        pd.DataFrame(meta_rows),
    )


def save_latex_table(df: pd.DataFrame, path: Path, caption: str, label: str, float_fmt: str = "%.3f"):
    tex = df.to_latex(
        index=False,
        escape=True,
        float_format=float_fmt,
        caption=caption,
        label=label,
        position="htbp",
    )
    path.write_text(tex, encoding="utf-8")


def plot_recall_heatmap(recall_df: pd.DataFrame):
    piv = (
        recall_df.groupby(["tool", "error_type"])["recall"]
        .mean()
        .unstack("error_type")
    )
    tools = [t for t in TOOL_ORDER if t in piv.index]
    errors = [e for e in ERROR_LABELS.keys() if e in piv.columns]
    piv = piv.loc[tools, errors]

    # ذخیره CSV و LaTeX جدول میانگین Recall
    piv_out = piv.copy()
    piv_out.index = [TOOL_LABELS.get(t, t) for t in piv_out.index]
    piv_out.columns = [ERROR_LABELS.get(e, e) for e in piv_out.columns]
    piv_out.reset_index(names="Detector").to_csv(OUT_DIR / "table_per_error_recall_mean.csv", index=False)
    save_latex_table(
        piv_out.reset_index(names="Detector"),
        OUT_DIR / "table_per_error_recall_mean.tex",
        caption="Mean per-error-type Recall across Bergen, Indego, and Bluebikes (stream\\_extended).",
        label="tab:per_error_recall",
        float_fmt="%.2f",
    )

    data = piv.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    im = ax.imshow(data, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(errors)))
    ax.set_yticks(np.arange(len(tools)))
    ax.set_xticklabels([ERROR_LABELS.get(e, e) for e in errors], rotation=35, ha="right", fontsize=9.5)
    ax.set_yticklabels([TOOL_LABELS.get(t, t) for t in tools], fontsize=9.5)

    # خط جداکننده بین ۷ ابزار بیرونی و ۵ دیتکتور داخلی
    ax.axhline(6.5, color="black", linewidth=1.8, linestyle="--")

    for i in range(len(tools)):
        for j in range(len(errors)):
            val = data[i, j]
            if np.isnan(val):
                txt, color = "N/A", "gray"
            else:
                txt = f"{val:.2f}"
                color = "white" if val >= 0.55 else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8.5, fontweight="bold" if val >= 0.85 else "normal")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Mean Recall across 3 Platforms", fontsize=10)
    ax.set_title("Per-Error-Type Detection Recall: External Tools vs. Internal Baselines (stream_extended)", fontsize=12, pad=12, fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_recall_heatmap.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(OUT_DIR / "fig1_recall_heatmap.pdf")
    plt.close(fig)


def plot_f1_by_platform(bench_df: pd.DataFrame):
    ext_tools = [t for t in TOOL_ORDER if not t.startswith("INT_")]
    sub = bench_df[bench_df["tool"].isin(ext_tools)].copy()
    piv = sub.pivot(index="tool", columns="platform_label", values="f1").loc[ext_tools]

    platforms = [p[2] for p in SYSTEMS]
    x = np.arange(len(ext_tools))
    width = 0.25
    colors = ["#2b5c8f", "#d95f02", "#1b9e77"]

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    for k, (plat, col) in enumerate(zip(platforms, colors)):
        vals = piv[plat].to_numpy()
        bars = ax.bar(x + (k - 1) * width, vals, width, label=plat, color=col, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([TOOL_LABELS[t] for t in ext_tools], rotation=20, ha="right", fontsize=9.5)
    ax.set_ylabel("F1-Score", fontsize=10.5)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(frameon=True, fontsize=9.5)
    ax.set_title("Overall F1-Score of External Detection Tools Across Platforms (stream_extended)", fontsize=12, fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_f1_by_platform.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(OUT_DIR / "fig2_f1_by_platform.pdf")
    plt.close(fig)


def plot_pr_tradeoff(bench_df: pd.DataFrame):
    agg = (
        bench_df.groupby("tool")[["precision", "recall", "f1", "runtime_sec"]]
        .mean()
        .loc[[t for t in TOOL_ORDER if t in bench_df["tool"].unique()]]
    )

    # مختصات دستی لیبل‌ها برای جلوگیری کامل از هم‌پوشانی
    label_pos = {
        "T1a_pandera_schema":        (0.02, 1.07, "left"),
        "INT_D2_schema_expectation": (0.02, 0.91, "left"),
        "T2_great_expectations":     (0.46, 1.01, "left"),
        "INT_D1_domain_rules":       (0.79, 0.63, "center"),
        "T1b_pandera_full":          (1.01, 0.34, "right"),
        "T6_river_hst_stream":       (0.35, 0.39, "left"),
        "T4_pyod_hbos":              (0.35, 0.29, "left"),
        "T5_pyod_ecod":              (0.35, 0.21, "left"),
        "T3_sklearn_iforest_ext":    (0.35, 0.13, "left"),
        "INT_D5_isolation_forest":   (0.28, 0.05, "left"),
        "INT_D3_rolling_zscore":     (0.00, 0.41, "left"),
        "INT_D4_global_iqr":         (0.18, -0.02, "left"),
    }

    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    for tool, row in agg.iterrows():
        is_int = tool.startswith("INT_")
        marker = "s" if is_int else "o"
        color = "#7f7f7f" if is_int else "#1f77b4"
        size = 135 if tool == "INT_D2_schema_expectation" else (65 if tool == "T1a_pandera_schema" else 105)
        zord = 5 if tool == "T1a_pandera_schema" else (3 if is_int else 4)

        if tool == "T2_great_expectations":
            color = "#2ca02c"
        elif tool == "T1b_pandera_full":
            color = "#d62728"
        elif tool == "T6_river_hst_stream":
            color = "#ff7f0e"

        ax.scatter(
            row["recall"], row["precision"],
            s=size, marker=marker, color=color, edgecolors="black", zorder=zord,
        )

        tx, ty, ha = label_pos.get(tool, (row["recall"] + 0.02, row["precision"] + 0.02, "left"))
        ax.annotate(
            TOOL_LABELS.get(tool, tool),
            xy=(row["recall"], row["precision"]),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha,
            va="center",
            fontsize=8.5,
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.7, shrinkA=2, shrinkB=5),
            zorder=6,
        )

    ax.set_xlabel("Mean Recall (across 3 platforms)", fontsize=10.5)
    ax.set_ylabel("Mean Precision (across 3 platforms)", fontsize=10.5)
    ax.set_xlim(-0.04, 1.09)
    ax.set_ylim(-0.07, 1.14)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.set_title("Precision vs. Recall Trade-off (Circles: External Tools, Squares: Internal Baselines)", fontsize=11, fontweight="bold", pad=12)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_precision_recall_tradeoff.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(OUT_DIR / "fig3_precision_recall_tradeoff.pdf", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def build_summary_tables(bench_df: pd.DataFrame, meta_df: pd.DataFrame):
    # جدول مقایسه P / R / F1 / Runtime در هر ۳ سیستم
    rows = []
    for t in TOOL_ORDER:
        sub = bench_df[bench_df["tool"] == t]
        if sub.empty:
            continue
        row = {"Detector": TOOL_LABELS.get(t, t)}
        for sys_id, _, label in SYSTEMS:
            s_sub = sub[sub["system"] == sys_id]
            if not s_sub.empty:
                r = s_sub.iloc[0]
                short = sys_id.capitalize()
                row[f"{short} P"] = float(r["precision"])
                row[f"{short} R"] = float(r["recall"])
                row[f"{short} F1"] = float(r["f1"])
        row["Mean F1"] = float(sub["f1"].mean())
        row["Mean Time (s)"] = float(sub["runtime_sec"].mean())
        rows.append(row)

    sum_df = pd.DataFrame(rows)
    sum_df.to_csv(OUT_DIR / "table_tools_summary.csv", index=False)
    save_latex_table(
        sum_df,
        OUT_DIR / "table_tools_summary.tex",
        caption="Benchmark Precision, Recall, F1, and Mean Runtime across Bergen, Indego, and Bluebikes (stream\\_extended).",
        label="tab:tools_summary",
        float_fmt="%.3f",
    )

    if not meta_df.empty:
        meta_df.to_csv(OUT_DIR / "table_injection_summary.csv", index=False)
        save_latex_table(
            meta_df,
            OUT_DIR / "table_injection_summary.tex",
            caption="Summary of injected stream\\_extended benchmark datasets and outage windows.",
            label="tab:injection_summary",
            float_fmt="%.3f",
        )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bench_df, recall_df, meta_df = load_all_results()
    build_summary_tables(bench_df, meta_df)
    plot_recall_heatmap(recall_df)
    plot_f1_by_platform(bench_df)
    plot_pr_tradeoff(bench_df)

    print("Generated thesis artifacts in:", OUT_DIR.resolve())
    for p in sorted(OUT_DIR.iterdir()):
        print("  -", p.name)


if __name__ == "__main__":
    main()