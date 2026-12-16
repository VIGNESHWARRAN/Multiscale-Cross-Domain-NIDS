import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

# Allow running from either EDA/ or EDA/scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ALL_NUMERIC_COLS, DATASETS, DEFAULT_CHUNK_SIZE, SOURCE_DATASETS, TABLES_DIR
from src.data_loader import sample_dataset_by_family

DROP_FOR_VETTED = {
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "MIN_TTL",
    "MAX_TTL",
    "L7_PROTO",
    "ICMP_TYPE",
    "ICMP_IPV4_TYPE",
    "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT",
    "PROTOCOL",
    "TCP_FLAGS",
    "CLIENT_TCP_FLAGS",
    "SERVER_TCP_FLAGS",
    "DNS_QUERY_ID",
}


def vetted_matrix(df: pd.DataFrame) -> pd.DataFrame:
    base_cols = [c for c in ALL_NUMERIC_COLS if c not in DROP_FOR_VETTED]
    X = df[base_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()
    proto = pd.to_numeric(df["PROTOCOL"], errors="coerce").fillna(-1).astype(np.int64)
    tcp = pd.to_numeric(df["TCP_FLAGS"], errors="coerce").fillna(0).astype(np.int64)
    X["is_tcp"] = (proto == 6).astype(np.float64)
    X["is_udp"] = (proto == 17).astype(np.float64)
    X["flag_syn"] = ((tcp & 2) > 0).astype(np.float64)
    X["flag_ack"] = ((tcp & 16) > 0).astype(np.float64)
    X["flag_fin"] = ((tcp & 1) > 0).astype(np.float64)
    X["flag_rst"] = ((tcp & 4) > 0).astype(np.float64)
    X["flag_psh"] = ((tcp & 8) > 0).astype(np.float64)
    return X


def test_ftp_vs_slowhttp() -> dict:
    """
    Prove that FTP-BruteForce vs SlowHTTPTest (identical 100B, 2pkt, 1ms at W=1)
    become separable once causal dst_grouped & global window stats are attached.
    """
    csv_path = DATASETS["NF-CICIDS2018-v3"]["data"]
    cols = [
        "FLOW_START_MILLISECONDS",
        "IPV4_DST_ADDR",
        "L4_DST_PORT",
        "Attack",
        "IN_BYTES",
        "OUT_BYTES",
        "IN_PKTS",
        "OUT_PKTS",
        "FLOW_DURATION_MILLISECONDS",
        "TCP_FLAGS",
    ]
    print("\nTesting FTP-BruteForce vs DoS_attacks-SlowHTTPTest separability (W=1 vs window stats) ...")
    frames = []
    found_ftp = 0
    found_slow = 0
    for chunk in pd.read_csv(csv_path, usecols=cols, chunksize=DEFAULT_CHUNK_SIZE, low_memory=False):
        att = chunk["Attack"].astype(str).str.strip()
        f = int((att == "FTP-BruteForce").sum())
        s = int((att == "DoS_attacks-SlowHTTPTest").sum())
        if (f > 500 and found_ftp < 15_000) or (s > 500 and found_slow < 15_000):
            sub = chunk[att.isin(["FTP-BruteForce", "DoS_attacks-SlowHTTPTest"])].copy()
            sub["Attack"] = att[att.isin(["FTP-BruteForce", "DoS_attacks-SlowHTTPTest"])]
            if f > 500 and found_ftp < 15_000:
                take_f = sub[sub["Attack"] == "FTP-BruteForce"].iloc[: min(15_000 - found_ftp, f)]
                frames.append(take_f)
                found_ftp += len(take_f)
            if s > 500 and found_slow < 15_000:
                take_s = sub[sub["Attack"] == "DoS_attacks-SlowHTTPTest"].iloc[: min(15_000 - found_slow, s)]
                frames.append(take_s)
                found_slow += len(take_s)
        if found_ftp >= 15_000 and found_slow >= 15_000:
            break

    df = pd.concat(frames, ignore_index=True)
    df["t_ms"] = pd.to_numeric(df["FLOW_START_MILLISECONDS"], errors="coerce")
    df = df.dropna(subset=["t_ms"]).sort_values("t_ms").reset_index(drop=True)
    y = (df["Attack"] == "DoS_attacks-SlowHTTPTest").astype(int).to_numpy()

    # Single-flow features (without port/IP)
    X_w1 = df[["IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS", "FLOW_DURATION_MILLISECONDS", "TCP_FLAGS"]].fillna(0.0).to_numpy(dtype=np.float64)

    # 5-second window summary features (dst_grouped, strictly without raw port/IP)
    df["win_5s"] = df["IPV4_DST_ADDR"].astype(str) + "_" + (df["t_ms"].to_numpy(dtype=np.int64) // 5000).astype(str)
    g = df.groupby("win_5s", sort=False)
    df["win_flow_count"] = g["t_ms"].transform("count")
    df["win_dt_std"] = g["t_ms"].transform("std").fillna(0.0)
    df["win_unique_dst_ports"] = g["L4_DST_PORT"].transform("nunique")
    df["win_unique_port_ratio"] = df["win_unique_dst_ports"] / np.maximum(df["win_flow_count"], 1.0)
    df["win_syn_ratio"] = g["TCP_FLAGS"].transform(lambda s: ((pd.to_numeric(s, errors="coerce").fillna(0).astype(int) & 2) > 0).mean())

    X_win = df[["win_flow_count", "win_dt_std", "win_unique_port_ratio", "win_syn_ratio"]].to_numpy(dtype=np.float64)

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    acc_w1, acc_win = [], []
    for tr, va in skf.split(X_w1, y):
        c1 = lgb.LGBMClassifier(n_estimators=50, random_state=42, verbose=-1)
        c1.fit(X_w1[tr], y[tr])
        acc_w1.append(accuracy_score(y[va], c1.predict(X_w1[va])))

        c2 = lgb.LGBMClassifier(n_estimators=50, random_state=42, verbose=-1)
        c2.fit(X_win[tr], y[tr])
        acc_win.append(accuracy_score(y[va], c2.predict(X_win[va])))

    res = {
        "n_ftp": int((y == 0).sum()),
        "n_slowhttp": int((y == 1).sum()),
        "w1_single_flow_acc": round(float(np.mean(acc_w1)), 4),
        "win_5s_dst_grouped_acc": round(float(np.mean(acc_win)), 4),
        "ftp_mean_win_flow_count": round(float(df.loc[y == 0, "win_flow_count"].mean()), 1),
        "slowhttp_mean_win_flow_count": round(float(df.loc[y == 1, "win_flow_count"].mean()), 1),
        "ftp_mean_win_dt_std_ms": round(float(df.loc[y == 0, "win_dt_std"].mean()), 1),
        "slowhttp_mean_win_dt_std_ms": round(float(df.loc[y == 1, "win_dt_std"].mean()), 1),
    }
    print(f"  FTP-BruteForce vs SlowHTTPTest: W=1 Acc={res['w1_single_flow_acc']:.4f} -> 5s Window Acc={res['win_5s_dst_grouped_acc']:.4f}")
    print(f"  Mean 5s flow_count: FTP={res['ftp_mean_win_flow_count']} vs SlowHTTP={res['slowhttp_mean_win_flow_count']}")
    print(f"  Mean 5s dt_std (ms): FTP={res['ftp_mean_win_dt_std_ms']} vs SlowHTTP={res['slowhttp_mean_win_dt_std_ms']}")
    return res


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print("CHECK #8: EXACT-DUPLICATE & SYNTHETIC BURST AUDIT (VETTED FEATURES)")
    print("=" * 80)

    dup_rows = []
    for name in SOURCE_DATASETS:
        df = sample_dataset_by_family(name, max_per_family=20_000, per_chunk_cap=2_000)
        X = vetted_matrix(df)
        is_dup = X.duplicated(keep="first").to_numpy()

        for att, grp_idx in df.groupby("Attack").groups.items():
            idx = np.array(list(grp_idx))
            tot = len(idx)
            n_dup = int(is_dup[idx].sum())
            dup_rows.append(
                {
                    "dataset": name,
                    "Attack": str(att),
                    "sampled_rows": tot,
                    "exact_duplicates": n_dup,
                    "unique_rows": tot - n_dup,
                    "duplicate_pct": round(100.0 * n_dup / max(tot, 1), 2),
                }
            )

    df_dup = pd.DataFrame(dup_rows).sort_values(["dataset", "duplicate_pct"], ascending=[True, False])
    p_dup = TABLES_DIR / "duplicate_burst_audit.csv"
    df_dup.to_csv(p_dup, index=False)

    print("\nEXACT DUPLICATE RATES PER ATTACK (across vetted features):")
    print(df_dup.to_string(index=False))

    sep_res = test_ftp_vs_slowhttp()
    p_sep = TABLES_DIR / "ftp_vs_slowhttp_window_proof.csv"
    pd.DataFrame([sep_res]).to_csv(p_sep, index=False)

    print(f"\nSaved: {p_dup}")
    print(f"Saved: {p_sep}")


if __name__ == "__main__":
    main()
