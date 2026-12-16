import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Allow running from either EDA/ or EDA/scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ALL_NUMERIC_COLS,
    CANONICAL_ATTACK_MAP,
    DATASETS,
    DEFAULT_CHUNK_SIZE,
    FIGURES_DIR,
    SOURCE_DATASETS,
    TABLES_DIR,
)
from src.data_loader import clean_numeric_series, sample_dataset_by_family

WINDOW_SIZES = [1, 5, 10, 25, 50, 100]
MAX_GAP_MS = 60_000  # Finding 3: break flow-count windows across >60s idle gaps

RAW_COMPARISONS = [
    "IN_BYTES",
    "OUT_BYTES",
    "IN_PKTS",
    "OUT_PKTS",
    "TCP_FLAGS",
    "SRC_TO_DST_IAT_STDDEV",
    "DST_TO_SRC_IAT_STDDEV",
    "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_PKTS",
]


def ks_and_wasserstein_1d(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Exact two-sample KS statistic and 1-Wasserstein distance in pure NumPy."""
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan
    a_sorted = np.sort(a)
    b_sorted = np.sort(b)
    all_vals = np.concatenate([a_sorted, b_sorted])
    all_vals.sort(kind="mergesort")
    cdf_a = np.searchsorted(a_sorted, all_vals, side="right") / len(a_sorted)
    cdf_b = np.searchsorted(b_sorted, all_vals, side="right") / len(b_sorted)
    diffs = np.abs(cdf_a - cdf_b)
    deltas = np.diff(all_vals)
    w1 = float(np.sum(diffs[:-1] * deltas)) if len(deltas) > 0 else 0.0
    return float(np.max(diffs)), w1


def pooled_standardize(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standardize two arrays using pooled stats after p0.5–p99.5 clipping."""
    pooled = np.concatenate([a, b])
    lo, hi = np.percentile(pooled, [0.5, 99.5])
    if hi > lo:
        pooled_c = np.clip(pooled, lo, hi)
        a_c = np.clip(a, lo, hi)
        b_c = np.clip(b, lo, hi)
    else:
        pooled_c, a_c, b_c = pooled, a, b
    std = float(np.std(pooled_c))
    if std < 1e-12:
        return np.zeros_like(a_c), np.zeros_like(b_c)
    mean = float(np.mean(pooled_c))
    return (a_c - mean) / std, (b_c - mean) / std


def add_derived_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Construct scale-invariant ratios and decoded binary TCP flags."""
    out = pd.DataFrame(index=df.index)
    in_b = pd.to_numeric(df["IN_BYTES"], errors="coerce").fillna(0.0)
    out_b = pd.to_numeric(df["OUT_BYTES"], errors="coerce").fillna(0.0)
    in_p = pd.to_numeric(df["IN_PKTS"], errors="coerce").fillna(0.0)
    out_p = pd.to_numeric(df["OUT_PKTS"], errors="coerce").fillna(0.0)
    ret_in = pd.to_numeric(df["RETRANSMITTED_IN_PKTS"], errors="coerce").fillna(0.0)
    ret_out = pd.to_numeric(df["RETRANSMITTED_OUT_PKTS"], errors="coerce").fillna(0.0)
    s_iat_avg = pd.to_numeric(df["SRC_TO_DST_IAT_AVG"], errors="coerce").fillna(0.0)
    s_iat_std = pd.to_numeric(df["SRC_TO_DST_IAT_STDDEV"], errors="coerce").fillna(0.0)
    d_iat_avg = pd.to_numeric(df["DST_TO_SRC_IAT_AVG"], errors="coerce").fillna(0.0)
    d_iat_std = pd.to_numeric(df["DST_TO_SRC_IAT_STDDEV"], errors="coerce").fillna(0.0)
    longest = pd.to_numeric(df["LONGEST_FLOW_PKT"], errors="coerce").fillna(0.0)
    shortest = pd.to_numeric(df["SHORTEST_FLOW_PKT"], errors="coerce").fillna(0.0)
    tcp_flags = pd.to_numeric(df["TCP_FLAGS"], errors="coerce").fillna(0).astype(np.int64)

    out["in_bytes_per_pkt"] = in_b / np.maximum(in_p, 1.0)
    out["out_bytes_per_pkt"] = out_b / np.maximum(out_p, 1.0)
    out["byte_asymmetry"] = (in_b - out_b) / (in_b + out_b + 1.0)
    out["pkt_asymmetry"] = (in_p - out_p) / (in_p + out_p + 1.0)
    out["retrans_in_ratio"] = ret_in / np.maximum(in_p, 1.0)
    out["retrans_out_ratio"] = ret_out / np.maximum(out_p, 1.0)
    out["src_iat_cv"] = s_iat_std / (s_iat_avg + 1e-6)
    out["dst_iat_cv"] = d_iat_std / (d_iat_avg + 1e-6)
    out["pkt_len_ratio"] = longest / np.maximum(shortest, 1.0)

    # Decoded standard TCP flag bits (FIN=1, SYN=2, RST=4, PSH=8, ACK=16)
    out["flag_fin"] = ((tcp_flags & 1) > 0).astype(np.float64)
    out["flag_syn"] = ((tcp_flags & 2) > 0).astype(np.float64)
    out["flag_rst"] = ((tcp_flags & 4) > 0).astype(np.float64)
    out["flag_psh"] = ((tcp_flags & 8) > 0).astype(np.float64)
    out["flag_ack"] = ((tcp_flags & 16) > 0).astype(np.float64)

    derived_cols = list(out.columns)
    return out, derived_cols


def run_part_a_derived_audit() -> None:
    print("=" * 80)
    print("PART A: DERIVED SCALE-INVARIANT RATIOS & DECODED TCP FLAGS SHIFT AUDIT")
    print(f"Datasets: {SOURCE_DATASETS}")
    print("=" * 80)

    frames = [
        sample_dataset_by_family(name, max_per_family=20_000, per_chunk_cap=2_000)
        for name in SOURCE_DATASETS
    ]
    df = pd.concat(frames, ignore_index=True)
    df_derived, derived_cols = add_derived_features(df)
    df_all = pd.concat([df[["dataset", "family"] + RAW_COMPARISONS], df_derived], axis=1)

    eval_cols = RAW_COMPARISONS + derived_cols
    shared_families = ["Benign", "DoS/DDoS", "Scanning/Recon", "Backdoor/Bot"]

    rows = []
    for col in eval_cols:
        kind = "RAW" if col in RAW_COMPARISONS else "DERIVED"
        row = {"feature": col, "type": kind}
        for fam in shared_families:
            present = [
                n for n in SOURCE_DATASETS
                if len(df_all[(df_all["dataset"] == n) & (df_all["family"] == fam)]) >= 200
            ]
            w1s = []
            kss = []
            for ds_a, ds_b in combinations(present, 2):
                va, _ = clean_numeric_series(df_all[(df_all["dataset"] == ds_a) & (df_all["family"] == fam)][col])
                vb, _ = clean_numeric_series(df_all[(df_all["dataset"] == ds_b) & (df_all["family"] == fam)][col])
                if len(va) < 200 or len(vb) < 200:
                    continue
                sa, sb = pooled_standardize(va, vb)
                ks, w1 = ks_and_wasserstein_1d(sa, sb)
                kss.append(ks)
                w1s.append(w1)
            key = fam.lower().replace("/", "_")
            row[f"{key}_w1"] = round(float(np.mean(w1s)), 4) if w1s else np.nan
            row[f"{key}_ks"] = round(float(np.mean(kss)), 4) if kss else np.nan
        rows.append(row)

    df_res = pd.DataFrame(rows).sort_values("benign_w1", ascending=True)
    out_csv = TABLES_DIR / "derived_ratios_shift.csv"
    df_res.to_csv(out_csv, index=False)

    print("\nCOMPARISON (sorted by Benign 1-Wasserstein, lower = more domain-stable):")
    show_cols = ["feature", "type", "benign_w1", "benign_ks", "dos_ddos_w1", "scanning_recon_w1"]
    print(df_res[show_cols].to_string(index=False))
    print(f"\nSaved: {out_csv}")

    # Plot Benign W1 comparison (RAW vs DERIVED)
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ["#d95f02" if t == "RAW" else "#1b9e77" for t in df_res["type"]]
    ax.barh(df_res["feature"], df_res["benign_w1"], color=colors)
    ax.set_xlabel("Mean Benign 1-Wasserstein Distance (lower = more stable)")
    ax.set_title("Cross-Dataset Benign Shift: Raw Features (orange) vs Derived Ratios & Flags (green)")
    ax.invert_yaxis()
    plt.tight_layout()
    fig_path = FIGURES_DIR / "derived_ratios_vs_raw_w1.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {fig_path}")


def collect_chronological_slice(dataset_name: str, target_rows: int = 300_000) -> pd.DataFrame:
    """
    Collect up to `target_rows` from chunks that contain attack activity (so Fisher
    ratios have both Benign and attack flows), sorted strictly by FLOW_START_MILLISECONDS.
    """
    cols = [
        "FLOW_START_MILLISECONDS",
        "FLOW_END_MILLISECONDS",
        "Label",
        "Attack",
        "IN_BYTES",
        "OUT_BYTES",
        "IN_PKTS",
        "OUT_PKTS",
        "FLOW_DURATION_MILLISECONDS",
        "TCP_FLAGS",
    ]
    csv_path = DATASETS[dataset_name]["data"]
    collected = []
    total = 0

    print(f"Collecting chronological slice for {dataset_name} ...")
    for chunk in pd.read_csv(csv_path, usecols=cols, chunksize=DEFAULT_CHUNK_SIZE, low_memory=False):
        n_att = int((chunk["Label"] == 1).sum())
        n_ben = int((chunk["Label"] == 0).sum())
        # Prefer mixed chunks containing both benign & attack flows
        if n_att > 500 and n_ben > 500:
            take = min(100_000, len(chunk), target_rows - total)
            sub = chunk.iloc[:take].copy()
            collected.append(sub)
            total += len(sub)
        if total >= target_rows:
            break

    # Fallback if a dataset has almost no mixed chunks (e.g., ultra-imbalanced BoT-IoT)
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
    df = df.dropna(subset=["FLOW_START_MILLISECONDS"]).sort_values("FLOW_START_MILLISECONDS").reset_index(drop=True)

    # Mark session boundaries where idle gap > 60s (Finding 3)
    gap_ms = df["FLOW_START_MILLISECONDS"].diff().fillna(0)
    df["session_id"] = (gap_ms > MAX_GAP_MS).cumsum()

    # Basic flow-level scale-invariant signals for window aggregation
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
        f"  Got {len(df):,} sorted flows | sessions (gap>60s)={df['session_id'].nunique()} | "
        f"families={df['family'].value_counts().to_dict()}"
    )
    return df


def fisher_ratio(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5 or len(b) < 5:
        return np.nan
    num = (float(np.mean(a)) - float(np.mean(b))) ** 2
    den = float(np.var(a)) + float(np.var(b)) + 1e-12
    return num / den


def run_part_b_multiscale() -> None:
    print("\n" + "=" * 80)
    print("PART B: GAP-AWARE MULTI-SCALE TEMPORAL SEPARABILITY (FISHER RATIO)")
    print(f"Window sizes W={WINDOW_SIZES} | Session break on gap > {MAX_GAP_MS // 1000}s")
    print("=" * 80)

    feat_cols = ["in_bpp", "pkt_asym", "byte_asym", "flag_syn", "flag_rst"]
    rows = []

    fig, axes = plt.subplots(1, len(SOURCE_DATASETS), figsize=(18, 5), sharey=False)

    for ax, name in zip(axes, SOURCE_DATASETS):
        df = collect_chronological_slice(name, target_rows=300_000)
        ds_rows = []

        for W in WINDOW_SIZES:
            # Build gap-aware fixed-size flow windows (never bridge across session breaks)
            win_idx = df.groupby("session_id").cumcount() // W
            grouped = df.groupby([df["session_id"], win_idx], sort=False)

            agg = grouped[feat_cols].mean()
            # Majority family label per window
            maj_fam = grouped["family"].agg(lambda s: s.value_counts().index[0])
            agg["family"] = maj_fam

            ben = agg[agg["family"] == "Benign"]
            if len(ben) < 5:
                continue

            for fam in sorted(agg["family"].unique()):
                if fam == "Benign":
                    continue
                att = agg[agg["family"] == fam]
                if len(att) < 5:
                    continue
                f_scores = [fisher_ratio(att[c].to_numpy(), ben[c].to_numpy()) for c in feat_cols]
                mean_f = float(np.nanmean(f_scores))
                row = {
                    "dataset": name,
                    "family": fam,
                    "window_W": W,
                    "n_benign_win": len(ben),
                    "n_attack_win": len(att),
                    "mean_fisher": round(mean_f, 4),
                }
                rows.append(row)
                ds_rows.append(row)

        df_ds = pd.DataFrame(ds_rows)
        if not df_ds.empty:
            for fam, grp in df_ds.groupby("family"):
                grp_s = grp.sort_values("window_W")
                ax.plot(grp_s["window_W"], grp_s["mean_fisher"], marker="o", label=fam)
        ax.set_xscale("log")
        ax.set_xticks(WINDOW_SIZES)
        ax.set_xticklabels([str(w) for w in WINDOW_SIZES])
        ax.set_xlabel("Flow Window Size W (log scale)")
        ax.set_ylabel("Mean Fisher Discriminant Ratio")
        ax.set_title(name)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    df_out = pd.DataFrame(rows)
    out_csv = TABLES_DIR / "multiscale_fisher.csv"
    df_out.to_csv(out_csv, index=False)

    plt.suptitle("Gap-Aware Multi-Scale Separability (break on idle gap > 60s)", fontsize=12)
    plt.tight_layout()
    fig_path = FIGURES_DIR / "multiscale_fisher_vs_W.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)

    print("\n" + df_out.to_string(index=False))
    print(f"\nSaved: {out_csv}")
    print(f"Saved: {fig_path}")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    run_part_a_derived_audit()
    run_part_b_multiscale()


if __name__ == "__main__":
    main()
