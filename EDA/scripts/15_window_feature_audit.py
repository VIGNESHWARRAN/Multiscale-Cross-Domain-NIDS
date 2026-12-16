import sys
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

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

MAX_GAP_MS = 60_000
DROP_FOR_VETTED = {
    "L4_SRC_PORT", "L4_DST_PORT", "MIN_TTL", "MAX_TTL", "L7_PROTO",
    "ICMP_TYPE", "ICMP_IPV4_TYPE", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT",
    "PROTOCOL", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS", "DNS_QUERY_ID",
}


def load_mixed_slice(name: str, target_rows: int = 200_000) -> pd.DataFrame:
    cols = list(dict.fromkeys(
        ["FLOW_START_MILLISECONDS", "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_DST_PORT", "Label", "Attack"]
        + ALL_NUMERIC_COLS
    ))
    csv_path = DATASETS[name]["data"]
    parts = []
    total = 0
    print(f"\nLoading mixed chronological slice: {name} ...")
    for chunk in pd.read_csv(csv_path, usecols=cols, chunksize=DEFAULT_CHUNK_SIZE, low_memory=False):
        n_att = int((chunk["Label"] == 1).sum())
        n_ben = int((chunk["Label"] == 0).sum())
        if n_att > 500 and n_ben > 500:
            take = min(100_000, len(chunk), target_rows - total)
            parts.append(chunk.iloc[:take].copy())
            total += take
        if total >= target_rows:
            break
    if total < 50_000:
        for chunk in pd.read_csv(csv_path, usecols=cols, chunksize=DEFAULT_CHUNK_SIZE, low_memory=False):
            take = min(100_000, len(chunk), target_rows - total)
            parts.append(chunk.iloc[:take].copy())
            total += take
            if total >= target_rows:
                break
    df = pd.concat(parts, ignore_index=True)
    df["t_ms"] = pd.to_numeric(df["FLOW_START_MILLISECONDS"], errors="coerce")
    df = df.dropna(subset=["t_ms"]).sort_values("t_ms", kind="mergesort").reset_index(drop=True)
    df["Attack"] = df["Attack"].astype(str).str.strip()
    df["family"] = df["Attack"].map(CANONICAL_ATTACK_MAP)
    df["sess_id"] = (df["t_ms"].diff().fillna(0) > MAX_GAP_MS).cumsum()
    print(f"  Loaded {len(df):,} rows | Label=1: {int((df['Label']==1).sum()):,} | families={df['family'].value_counts().to_dict()}")
    return df


def compute_window_features(df: pd.DataFrame, dt_s: int, mode: str) -> pd.DataFrame:
    """Compute causal-approximation bucketed window summary stats (broken on >60s gap)."""
    t_int = df["t_ms"].to_numpy(dtype=np.int64)
    bucket = (t_int // (dt_s * 1000)).astype(str)
    sess = df["sess_id"].astype(str)
    if mode == "dst":
        key = df["IPV4_DST_ADDR"].astype(str) + "_" + sess + "_" + bucket
    else:
        key = sess + "_" + bucket

    tmp = pd.DataFrame({
        "key": key,
        "t_ms": df["t_ms"].to_numpy(dtype=np.float64),
        "dst_port": df["L4_DST_PORT"].to_numpy(),
        "peer_ip": df["IPV4_SRC_ADDR"].astype(str).to_numpy(),
        "in_b": pd.to_numeric(df["IN_BYTES"], errors="coerce").fillna(0.0).to_numpy(),
        "iat_std": pd.to_numeric(df["SRC_TO_DST_IAT_STDDEV"], errors="coerce").fillna(0.0).to_numpy(),
        "syn": ((pd.to_numeric(df["TCP_FLAGS"], errors="coerce").fillna(0).astype(np.int64) & 2) > 0).astype(np.float64),
        "ack": ((pd.to_numeric(df["TCP_FLAGS"], errors="coerce").fillna(0).astype(np.int64) & 16) > 0).astype(np.float64),
    })
    tmp["dt_prev"] = tmp.groupby("key", sort=False)["t_ms"].diff().fillna(0.0).clip(lower=0.0)
    g = tmp.groupby("key", sort=False)

    fc = g["t_ms"].transform("count").to_numpy(dtype=np.float64)
    u_ports = g["dst_port"].transform("nunique").to_numpy(dtype=np.float64)
    u_peers = g["peer_ip"].transform("nunique").to_numpy(dtype=np.float64)

    prefix = f"{mode}_{dt_s}s_"
    out = pd.DataFrame({
        f"{prefix}log_flow_count": np.log1p(fc),
        f"{prefix}flows_per_sec": fc / float(dt_s),
        f"{prefix}dt_mean": g["dt_prev"].transform("mean").to_numpy(),
        f"{prefix}dt_std": g["dt_prev"].transform("std").fillna(0.0).to_numpy(),
        f"{prefix}unique_dst_port_ratio": u_ports / np.maximum(fc, 1.0),
        f"{prefix}unique_peer_ip_ratio": u_peers / np.maximum(fc, 1.0),
        f"{prefix}syn_flag_ratio": g["syn"].transform("mean").to_numpy(),
        f"{prefix}ack_flag_ratio": g["ack"].transform("mean").to_numpy(),
        f"{prefix}in_bytes_std": np.log1p(g["in_b"].transform("std").fillna(0.0).to_numpy()),
        f"{prefix}iat_stddev_mean": np.log1p(g["iat_std"].transform("mean").fillna(0.0).to_numpy()),
    }, index=df.index)
    out[f"{prefix}dt_cv"] = out[f"{prefix}dt_std"] / (out[f"{prefix}dt_mean"] + 1.0)
    return out


def wasserstein_1d(a: np.ndarray, b: np.ndarray) -> float:
    pooled = np.concatenate([a, b])
    lo, hi = np.percentile(pooled, [0.5, 99.5])
    if hi > lo:
        pooled = np.clip(pooled, lo, hi)
        a, b = np.clip(a, lo, hi), np.clip(b, lo, hi)
    std = float(np.std(pooled))
    if std < 1e-12:
        return 0.0
    mean = float(np.mean(pooled))
    a_s, b_s = np.sort((a - mean) / std), np.sort((b - mean) / std)
    all_v = np.sort(np.concatenate([a_s, b_s]))
    ca = np.searchsorted(a_s, all_v, side="right") / len(a_s)
    cb = np.searchsorted(b_s, all_v, side="right") / len(b_s)
    return float(np.sum(np.abs(ca - cb)[:-1] * np.diff(all_v)))


def build_base_vetted(df: pd.DataFrame) -> pd.DataFrame:
    base_cols = [c for c in ALL_NUMERIC_COLS if c not in DROP_FOR_VETTED]
    X = df[base_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()
    proto = pd.to_numeric(df["PROTOCOL"], errors="coerce").fillna(-1).astype(np.int64)
    tcp = pd.to_numeric(df["TCP_FLAGS"], errors="coerce").fillna(0).astype(np.int64)
    X["is_tcp"] = (proto == 6).astype(np.float64)
    X["is_udp"] = (proto == 17).astype(np.float64)
    X["flag_syn"] = ((tcp & 2) > 0).astype(np.float64)
    X["flag_ack"] = ((tcp & 16) > 0).astype(np.float64)
    return X


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CHECK #9: CANDIDATE WINDOW-LEVEL SUMMARY FEATURES AUDIT")
    print("=" * 80)

    win_frames = {}
    pr_rows = []
    for name in SOURCE_DATASETS:
        df = load_mixed_slice(name, target_rows=200_000)
        X_w1 = build_base_vetted(df)
        w_dst5 = compute_window_features(df, 5, "dst")
        w_dst60 = compute_window_features(df, 60, "dst")
        w_glob5 = compute_window_features(df, 5, "glob")
        w_glob60 = compute_window_features(df, 60, "glob")
        w_all = pd.concat([w_dst5, w_dst60, w_glob5, w_glob60], axis=1)
        win_frames[name] = (df[["Label", "family"]].reset_index(drop=True), w_all.reset_index(drop=True))

        # Quick within-dataset PR-AUC check: W=1 vs W=1+dst5 vs W=1+dual_view
        y = df["Label"].to_numpy()
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        for cfg_name, X_mat in [
            ("W1_only", X_w1),
            ("W1_plus_dst5s", pd.concat([X_w1, w_dst5], axis=1)),
            ("W1_plus_dual_5s_60s", pd.concat([X_w1, w_all], axis=1)),
        ]:
            X_np = X_mat.to_numpy(dtype=np.float64)
            scores = []
            for tr, va in skf.split(X_np, y):
                clf = lgb.LGBMClassifier(n_estimators=80, learning_rate=0.08, random_state=42, n_jobs=-1, verbose=-1)
                clf.fit(X_np[tr], y[tr])
                prob = clf.predict_proba(X_np[va])[:, 1]
                scores.append(average_precision_score(y[va], prob))
            pr_rows.append({"dataset": name, "feature_set": cfg_name, "pr_auc": round(float(np.mean(scores)), 5)})

    # Cross-dataset Benign 1-Wasserstein stability for candidate window features
    win_cols = list(next(iter(win_frames.values()))[1].columns)
    w1_rows = []
    for col in win_cols:
        vals_by_ds = {}
        for name in SOURCE_DATASETS:
            lbl_df, w_df = win_frames[name]
            ben = w_df.loc[lbl_df["Label"] == 0, col].to_numpy()
            if len(ben) > 5_000:
                ben = np.random.RandomState(42).choice(ben, size=5_000, replace=False)
            vals_by_ds[name] = ben
        w1s = [wasserstein_1d(vals_by_ds[a], vals_by_ds[b]) for a, b in combinations(SOURCE_DATASETS, 2) if len(vals_by_ds[a]) >= 200 and len(vals_by_ds[b]) >= 200]
        w1_rows.append({"window_feature": col, "mean_benign_w1": round(float(np.mean(w1s)), 4) if w1s else np.nan})

    df_w1 = pd.DataFrame(w1_rows).sort_values("mean_benign_w1", ascending=True)
    df_pr = pd.DataFrame(pr_rows)

    p_w1 = TABLES_DIR / "window_features_w1_shift.csv"
    p_pr = TABLES_DIR / "window_features_prauc.csv"
    df_w1.to_csv(p_w1, index=False)
    df_pr.to_csv(p_pr, index=False)

    print("\n" + "=" * 80)
    print("MOST STABLE CANDIDATE WINDOW FEATURES (lowest Benign W1)")
    print(df_w1.head(15).to_string(index=False))

    print("\n" + "=" * 80)
    print("MOST SHIFTED CANDIDATE WINDOW FEATURES (highest Benign W1)")
    print(df_w1.tail(10).to_string(index=False))

    print("\n" + "=" * 80)
    print("PR-AUC CHECK: W=1 vs W=1+dst5s vs W=1+DUAL VIEW")
    print(df_pr.to_string(index=False))

    # Plot top 15 most stable vs top 10 shifted
    fig, ax = plt.subplots(figsize=(10, 9))
    colors = ["#1b9e77" if v < 0.5 else "#d95f02" for v in df_w1["mean_benign_w1"]]
    ax.barh(df_w1["window_feature"], df_w1["mean_benign_w1"], color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Cross-Dataset Benign 1-Wasserstein (lower = more stable)")
    ax.set_title("Check #9: Candidate Window Summary Features Stability")
    plt.tight_layout()
    fig_path = FIGURES_DIR / "window_features_stability.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)

    print(f"\nSaved: {p_w1}")
    print(f"Saved: {p_pr}")
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
