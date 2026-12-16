import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Allow running from either EDA/ or EDA/scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CANONICAL_ATTACK_MAP,
    DATASETS,
    DEFAULT_CHUNK_SIZE,
    FIGURES_DIR,
    SOURCE_DATASETS,
    TABLES_DIR,
)

FLOW_WINDOWS = [1, 5, 10, 25, 64, 128]
TIME_WINDOWS_S = [1, 5, 15, 60, 120]
MAX_GAP_MS = 60_000  # Finding 3: break flow-count windows on >60s idle gaps
FEAT_COLS = ["in_bpp", "pkt_asym", "byte_asym", "flag_syn", "flag_rst"]


def collect_slice_with_dst(dataset_name: str, target_rows: int = 300_000) -> pd.DataFrame:
    """Collect a mixed chronological slice including IPV4_DST_ADDR (grouping only)."""
    cols = [
        "FLOW_START_MILLISECONDS",
        "IPV4_DST_ADDR",
        "Label",
        "Attack",
        "IN_BYTES",
        "OUT_BYTES",
        "IN_PKTS",
        "OUT_PKTS",
        "TCP_FLAGS",
    ]
    csv_path = DATASETS[dataset_name]["data"]
    collected = []
    total = 0

    print(f"\nCollecting chronological slice (+ dst IP for grouping): {dataset_name} ...")
    for chunk in pd.read_csv(csv_path, usecols=cols, chunksize=DEFAULT_CHUNK_SIZE, low_memory=False):
        n_att = int((chunk["Label"] == 1).sum())
        n_ben = int((chunk["Label"] == 0).sum())
        if n_att > 500 and n_ben > 500:
            take = min(100_000, len(chunk), target_rows - total)
            collected.append(chunk.iloc[:take].copy())
            total += take
        if total >= target_rows:
            break

    if total < 50_000:
        for chunk in pd.read_csv(csv_path, usecols=cols, chunksize=DEFAULT_CHUNK_SIZE, low_memory=False):
            take = min(100_000, len(chunk), target_rows - total)
            collected.append(chunk.iloc[:take].copy())
            total += take
            if total >= target_rows:
                break

    df = pd.concat(collected, ignore_index=True)
    df["Attack"] = df["Attack"].astype(str).str.strip()
    df["family"] = df["Attack"].map(CANONICAL_ATTACK_MAP)
    df["FLOW_START_MILLISECONDS"] = pd.to_numeric(df["FLOW_START_MILLISECONDS"], errors="coerce")
    df = (
        df.dropna(subset=["FLOW_START_MILLISECONDS"])
        .sort_values("FLOW_START_MILLISECONDS", kind="mergesort")
        .reset_index(drop=True)
    )
    df["IPV4_DST_ADDR"] = df["IPV4_DST_ADDR"].astype(str).str.strip()

    gap_ms = df["FLOW_START_MILLISECONDS"].diff().fillna(0)
    df["session_id"] = (gap_ms > MAX_GAP_MS).cumsum()

    in_b = pd.to_numeric(df["IN_BYTES"], errors="coerce").fillna(0.0)
    out_b = pd.to_numeric(df["OUT_BYTES"], errors="coerce").fillna(0.0)
    in_p = pd.to_numeric(df["IN_PKTS"], errors="coerce").fillna(0.0)
    out_p = pd.to_numeric(df["OUT_PKTS"], errors="coerce").fillna(0.0)
    tcp = pd.to_numeric(df["TCP_FLAGS"], errors="coerce").fillna(0).astype(np.int64)

    df["in_bpp"] = in_b / np.maximum(in_p, 1.0)
    df["pkt_asym"] = (in_p - out_p) / (in_p + out_p + 1.0)
    df["byte_asym"] = (in_b - out_b) / (in_b + out_b + 1.0)
    df["flag_syn"] = ((tcp & 2) > 0).astype(np.float64)
    df["flag_rst"] = ((tcp & 4) > 0).astype(np.float64)

    print(
        f"  Got {len(df):,} flows | unique dst IPs={df['IPV4_DST_ADDR'].nunique():,} | "
        f"sessions={df['session_id'].nunique()} | families={df['family'].value_counts().to_dict()}"
    )
    return df


def fisher_ratio(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5 or len(b) < 5:
        return np.nan
    num = (float(np.mean(a)) - float(np.mean(b))) ** 2
    den = float(np.var(a)) + float(np.var(b)) + 1e-12
    return num / den


def eval_grouping(df: pd.DataFrame, dataset_name: str, group_keys: pd.Series, mode: str, scale_type: str, scale_val: int) -> list[dict]:
    """Compute mean Fisher ratio across attack families for a given window grouping."""
    # Vectorized feature means per window
    agg = df[FEAT_COLS].groupby(group_keys, sort=False).mean()

    # Vectorized majority family per window (much faster than Python lambda)
    counts = (
        pd.DataFrame({"k": np.asarray(group_keys), "family": df["family"].to_numpy()})
        .groupby(["k", "family"], sort=False, observed=True)
        .size()
        .reset_index(name="n")
        .sort_values(["k", "n"], ascending=[True, False])
        .drop_duplicates(subset=["k"], keep="first")
        .set_index("k")["family"]
    )
    agg["family"] = counts.reindex(agg.index).to_numpy()

    ben = agg[agg["family"] == "Benign"]
    if len(ben) < 5:
        return []

    rows = []
    for fam in sorted(agg["family"].unique()):
        if fam == "Benign":
            continue
        att = agg[agg["family"] == fam]
        if len(att) < 5:
            continue
        scores = [fisher_ratio(att[c].to_numpy(), ben[c].to_numpy()) for c in FEAT_COLS]
        rows.append(
            {
                "dataset": dataset_name,
                "mode": mode,
                "scale_type": scale_type,
                "scale_val": scale_val,
                "family": fam,
                "n_benign_win": int(len(ben)),
                "n_attack_win": int(len(att)),
                "mean_fisher": round(float(np.nanmean(scores)), 4),
            }
        )
    return rows


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("GLOBAL vs DESTINATION-GROUPED MULTI-SCALE TEST (W & Δt)")
    print(f"Flow windows W={FLOW_WINDOWS} | Time windows Δt={TIME_WINDOWS_S}s")
    print("=" * 80)

    all_rows = []
    for name in SOURCE_DATASETS:
        df = collect_slice_with_dst(name, target_rows=300_000)

        # Precompute group IDs
        dst_sess = df["IPV4_DST_ADDR"].astype(str) + "_" + df["session_id"].astype(str)
        sess_str = df["session_id"].astype(str)

        # 1. Flow-count windows W (global vs dst-grouped)
        for W in FLOW_WINDOWS:
            # Global (session-broken)
            g_win = sess_str + "_" + (df.groupby("session_id").cumcount() // W).astype(str)
            all_rows.extend(eval_grouping(df, name, g_win, "global", "W_flows", W))

            # Destination-grouped (dst + session-broken)
            d_win = dst_sess + "_" + (df.groupby(dst_sess).cumcount() // W).astype(str)
            all_rows.extend(eval_grouping(df, name, d_win, "dst_grouped", "W_flows", W))

        # 2. Time-based windows Δt (global vs dst-grouped)
        t_ms = df["FLOW_START_MILLISECONDS"].to_numpy(dtype=np.int64)
        for dt_s in TIME_WINDOWS_S:
            bucket = (t_ms // (dt_s * 1000)).astype(str)
            all_rows.extend(eval_grouping(df, name, bucket, "global", "dt_sec", dt_s))
            all_rows.extend(eval_grouping(df, name, df["IPV4_DST_ADDR"] + "_" + bucket, "dst_grouped", "dt_sec", dt_s))

    df_res = pd.DataFrame(all_rows)
    out_csv = TABLES_DIR / "dst_grouped_multiscale_fisher.csv"
    df_res.to_csv(out_csv, index=False)

    print("\n" + "=" * 80)
    print("RESULTS TABLE")
    print(df_res.to_string(index=False))

    # Plot 1: Flow-count windows W (Global dashed vs Dst-Grouped solid)
    fig, axes = plt.subplots(1, len(SOURCE_DATASETS), figsize=(18, 5))
    sub_w = df_res[df_res["scale_type"] == "W_flows"]
    for ax, name in zip(axes, SOURCE_DATASETS):
        ds = sub_w[sub_w["dataset"] == name]
        for (fam, mode), grp in ds.groupby(["family", "mode"]):
            g = grp.sort_values("scale_val")
            ls = "-" if mode == "dst_grouped" else "--"
            marker = "o" if mode == "dst_grouped" else "x"
            ax.plot(g["scale_val"], g["mean_fisher"], linestyle=ls, marker=marker, label=f"{fam} ({mode})")
        ax.set_xscale("log")
        ax.set_xticks(FLOW_WINDOWS)
        ax.set_xticklabels([str(w) for w in FLOW_WINDOWS])
        ax.set_xlabel("Flow Window W (log scale)")
        ax.set_ylabel("Mean Fisher Ratio")
        ax.set_title(name)
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.3)
    plt.suptitle("Flow Windows W: Destination-Grouped (solid) vs Global (dashed)", fontsize=12)
    plt.tight_layout()
    p_w = FIGURES_DIR / "dst_grouped_vs_global_W.png"
    plt.savefig(p_w, dpi=150)
    plt.close(fig)

    # Plot 2: Time-based windows Δt (Global dashed vs Dst-Grouped solid)
    fig, axes = plt.subplots(1, len(SOURCE_DATASETS), figsize=(18, 5))
    sub_t = df_res[df_res["scale_type"] == "dt_sec"]
    for ax, name in zip(axes, SOURCE_DATASETS):
        ds = sub_t[sub_t["dataset"] == name]
        for (fam, mode), grp in ds.groupby(["family", "mode"]):
            g = grp.sort_values("scale_val")
            ls = "-" if mode == "dst_grouped" else "--"
            marker = "o" if mode == "dst_grouped" else "x"
            ax.plot(g["scale_val"], g["mean_fisher"], linestyle=ls, marker=marker, label=f"{fam} ({mode})")
        ax.set_xscale("log")
        ax.set_xticks(TIME_WINDOWS_S)
        ax.set_xticklabels([f"{t}s" for t in TIME_WINDOWS_S])
        ax.set_xlabel("Time Window Δt (log scale)")
        ax.set_ylabel("Mean Fisher Ratio")
        ax.set_title(name)
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.3)
    plt.suptitle("Time Windows Δt: Destination-Grouped (solid) vs Global (dashed)", fontsize=12)
    plt.tight_layout()
    p_t = FIGURES_DIR / "dst_grouped_time_windows_dt.png"
    plt.savefig(p_t, dpi=150)
    plt.close(fig)

    print(f"\nSaved: {out_csv}")
    print(f"Saved: {p_w}")
    print(f"Saved: {p_t}")


if __name__ == "__main__":
    main()
