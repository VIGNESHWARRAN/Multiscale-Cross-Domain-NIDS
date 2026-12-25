import argparse
import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, precision_recall_curve

try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    HAS_POLARS = False

PHASE2_DIR = Path(__file__).resolve().parents[1]
if str(PHASE2_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR.parent))

from phase2.build_causal_features import assign_source_split, read_and_sort_dataset
from phase2.config import (
    ALL_MODEL_COLS,
    BLIND_TARGET_DATASET,
    BOT_IOT_TRAIN_CAP_PER_ATTACK,
    CANONICAL_ATTACK_MAP,
    DATASETS,
    MAX_TRAIN_DUP_REPEATS,
    OUTPUT_DIR,
    PARQUET_DIR,
    RESULTS_DIR,
    SINGLE_FLOW_COLS,
    SOURCE_DATASETS,
    Z1_HOLDOUT,
    Z2_HOLDOUT_FAMILY,
    Z3_HOLDOUT_DATASET,
)
from phase2.data_utils import compute_nids_metrics, recall_at_fpr
from phase2.mlflow_utils import init_mlflow, log_artifact_if_exists, log_dict_metrics

# All 49 raw numeric NetFlow v3 columns (excluding IPs, raw timestamps, Label, Attack)
RAW_49_COLS = [
    "L4_SRC_PORT", "L4_DST_PORT", "L7_PROTO", "MIN_TTL", "MAX_TTL", "DNS_QUERY_ID",
    "PROTOCOL", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
    "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT", "ICMP_TYPE", "ICMP_IPV4_TYPE",
    "DNS_QUERY_TYPE", "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE",
    "IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS",
    "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT",
    "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES",
    "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
    "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS",
    "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
    "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES", "NUM_PKTS_512_TO_1024_BYTES", "NUM_PKTS_1024_TO_1514_BYTES",
    "SRC_TO_DST_IAT_MIN", "SRC_TO_DST_IAT_MAX", "SRC_TO_DST_IAT_AVG", "SRC_TO_DST_IAT_STDDEV",
    "DST_TO_SRC_IAT_MIN", "DST_TO_SRC_IAT_MAX", "DST_TO_SRC_IAT_AVG", "DST_TO_SRC_IAT_STDDEV",
]


def load_or_build_raw49_splits(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load or build raw 49-feature Train/Val Parquets using identical split & purge rules."""
    tr_path = PARQUET_DIR / "raw49_train.parquet"
    va_path = PARQUET_DIR / "raw49_val.parquet"
    if tr_path.exists() and va_path.exists():
        return pd.read_parquet(tr_path), pd.read_parquet(va_path)

    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    read_cols = ["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "Label", "Attack"] + RAW_49_COLS
    tr_parts, va_parts = [], []

    for ds_name in SOURCE_DATASETS:
        print(f"[F1 Raw49] Reading & splitting {ds_name} ...")
        if HAS_POLARS:
            df = pl.scan_csv(str(DATASETS[ds_name])).select(read_cols).collect().to_pandas()
        else:
            chunks = []
            for ch in pd.read_csv(DATASETS[ds_name], usecols=read_cols, chunksize=500_000, low_memory=False):
                for c in RAW_49_COLS:
                    ch[c] = pd.to_numeric(ch[c], errors="coerce").astype(np.float32)
                chunks.append(ch)
            df = pd.concat(chunks, ignore_index=True)
            del chunks

        df["Attack"] = df["Attack"].astype(str).str.strip()
        df["family"] = df["Attack"].map(CANONICAL_ATTACK_MAP).fillna("Dataset-Specific/Other")
        df["Label"] = pd.to_numeric(df["Label"], errors="coerce").fillna(0).astype(np.int8)
        df["FLOW_START_MILLISECONDS"] = pd.to_numeric(df["FLOW_START_MILLISECONDS"], errors="coerce")
        df["FLOW_END_MILLISECONDS"] = pd.to_numeric(df["FLOW_END_MILLISECONDS"], errors="coerce")
        df = df.dropna(subset=["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"])
        df = df.sort_values(["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"], kind="mergesort").reset_index(drop=True)

        t_s = df["FLOW_START_MILLISECONDS"].to_numpy(dtype=np.int64)
        t_e = df["FLOW_END_MILLISECONDS"].to_numpy(dtype=np.int64)
        gap = t_s[1:] - t_e[:-1]
        df["session_id"] = np.concatenate(([False], gap > 60_000)).cumsum().astype(np.int32)
        df["dataset"] = ds_name
        for c in RAW_49_COLS:
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float32)
            df[c] = np.where(np.isfinite(v), v, 0.0)

        split_arr = assign_source_split(df, ds_name)
        df.drop(columns=["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"], inplace=True)
        gc.collect()

        df_tr = df.loc[split_arr == "TRAIN"].reset_index(drop=True)
        df_va = df.loc[split_arr == "VAL"].reset_index(drop=True)
        del df, split_arr
        gc.collect()

        if ds_name == "NF-BoT-IoT-v3":
            keep = [df_tr[df_tr["Label"] == 0]]
            for _, g in df_tr[df_tr["Label"] == 1].groupby("Attack", sort=False):
                if len(g) > BOT_IOT_TRAIN_CAP_PER_ATTACK:
                    g = g.sample(n=BOT_IOT_TRAIN_CAP_PER_ATTACK, random_state=seed)
                keep.append(g)
            df_tr = pd.concat(keep, ignore_index=True)

        dup_rank = df_tr.groupby(["dataset", "Attack", "session_id"] + RAW_49_COLS, sort=False).cumcount()
        df_tr = df_tr[dup_rank < MAX_TRAIN_DUP_REPEATS].reset_index(drop=True)
        tr_parts.append(df_tr)
        va_parts.append(df_va)

    df_train = pd.concat(tr_parts, ignore_index=True)
    df_val = pd.concat(va_parts, ignore_index=True)

    z1_keys = {f"{d}::{a}" for d, a in Z1_HOLDOUT}
    for split_df, is_tr in [(df_train, True), (df_val, False)]:
        ds_atk = split_df["dataset"].astype(str) + "::" + split_df["Attack"].astype(str)
        is_z1 = ds_atk.isin(z1_keys)
        split_df["z1_mask"] = (~is_z1) if is_tr else is_z1
        is_z2 = split_df["family"] == Z2_HOLDOUT_FAMILY
        split_df["z2_mask"] = (~is_z2) if is_tr else (is_z2 & (split_df["dataset"] == "NF-UNSW-NB15-v3"))
        is_z3 = split_df["dataset"] == Z3_HOLDOUT_DATASET
        split_df["z3_mask"] = (~is_z3) if is_tr else is_z3

    keep_cols = ["dataset", "Label", "Attack", "family", "z1_mask", "z2_mask", "z3_mask"] + RAW_49_COLS
    df_train[keep_cols].to_parquet(tr_path, index=False)
    df_val[keep_cols].to_parquet(va_path, index=False)
    return df_train[keep_cols], df_val[keep_cols]


def fit_eval_lgbm_ablation(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    use_unbalance: bool,
    use_smote: bool,
    seed: int,
    smote_cap: int = 200_000,
) -> tuple[dict, np.ndarray, lgb.LGBMClassifier]:
    val_len_before = len(y_va)
    if use_smote:
        # Subsample Train safely before SMOTE so Colab RAM stays bounded; NEVER touch Val
        idx0 = np.flatnonzero(y_tr == 0)
        idx1 = np.flatnonzero(y_tr == 1)
        rng = np.random.default_rng(seed)
        if len(idx0) > smote_cap:
            idx0 = rng.choice(idx0, size=smote_cap, replace=False)
        if len(idx1) > smote_cap:
            idx1 = rng.choice(idx1, size=smote_cap, replace=False)
        keep = np.concatenate([idx0, idx1])
        x_tr_fit, y_tr_fit = SMOTE(random_state=seed).fit_resample(x_tr[keep], y_tr[keep])
    else:
        x_tr_fit, y_tr_fit = x_tr, y_tr

    assert len(y_va) == val_len_before, "Validation set must never be resampled!"

    clf = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=63,
        subsample_for_bin=100_000,
        is_unbalance=use_unbalance,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(x_tr_fit, y_tr_fit)

    t0 = time.perf_counter()
    scores = clf.predict_proba(x_va)[:, 1]
    latency_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(x_va), 1)
    assert not np.isnan(scores).any(), "NaN detected in LightGBM scores"

    _, thr = recall_at_fpr(y_va, scores, 0.010)
    metrics = compute_nids_metrics(y_va, scores, threshold=thr)
    metrics["latency_ms_per_flow"] = round(latency_ms, 6)
    return metrics, scores, clf


def run_all_ablations(seed: int = 42, eval_blind: bool = False) -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pr_dir = OUTPUT_DIR / "pr_curves"
    pr_dir.mkdir(parents=True, exist_ok=True)

    df_tr_49, df_va_49 = load_or_build_raw49_splits(seed=seed)

    blind_49 = None
    if eval_blind:
        df_b49 = pd.read_csv(
            DATASETS[BLIND_TARGET_DATASET],
            usecols=["Label"] + RAW_49_COLS,
            low_memory=False,
        )
        df_b49["Label"] = pd.to_numeric(df_b49["Label"], errors="coerce").fillna(0).astype(np.int8)
        for c in RAW_49_COLS:
            v = pd.to_numeric(df_b49[c], errors="coerce").to_numpy(dtype=np.float32)
            df_b49[c] = np.where(np.isfinite(v), v, 0.0)
        blind_49 = df_b49

    def _run_spec(name, fset, imb, d_tr, d_va, d_bl, cols, unbal, smote):
        print(f"\nRunning {name} ({len(cols)} cols) ...")
        m_val, _, clf_full = fit_eval_lgbm_ablation(
            d_tr[cols].to_numpy(dtype=np.float32),
            d_tr["Label"].to_numpy(dtype=np.int32),
            d_va[cols].to_numpy(dtype=np.float32),
            d_va["Label"].to_numpy(dtype=np.int32),
            unbal,
            smote,
            seed,
        )

        tr_z1 = d_tr[d_tr["z1_mask"]]
        va_z1 = d_va[d_va["z1_mask"] | (d_va["Label"] == 0)]
        m_z1, _, _ = fit_eval_lgbm_ablation(
            tr_z1[cols].to_numpy(dtype=np.float32), tr_z1["Label"].to_numpy(dtype=np.int32),
            va_z1[cols].to_numpy(dtype=np.float32), va_z1["Label"].to_numpy(dtype=np.int32),
            unbal, smote, seed,
        )

        tr_z2 = d_tr[d_tr["z2_mask"]]
        va_z2 = d_va[d_va["z2_mask"] | ((d_va["dataset"] == "NF-UNSW-NB15-v3") & (d_va["Label"] == 0))]
        m_z2, _, _ = fit_eval_lgbm_ablation(
            tr_z2[cols].to_numpy(dtype=np.float32), tr_z2["Label"].to_numpy(dtype=np.int32),
            va_z2[cols].to_numpy(dtype=np.float32), va_z2["Label"].to_numpy(dtype=np.int32),
            unbal, smote, seed,
        )

        tr_z3 = d_tr[d_tr["z3_mask"]]
        va_z3 = d_va[d_va["z3_mask"]]
        m_z3, s_z3, _ = fit_eval_lgbm_ablation(
            tr_z3[cols].to_numpy(dtype=np.float32), tr_z3["Label"].to_numpy(dtype=np.int32),
            va_z3[cols].to_numpy(dtype=np.float32), va_z3["Label"].to_numpy(dtype=np.int32),
            unbal, smote, seed,
        )
        np.savez(pr_dir / f"{name}_Z3_pr.npz", y_true=va_z3["Label"].to_numpy(), y_score=s_z3)

        bl_pr, bl_r1 = None, None
        if d_bl is not None:
            y_bl = d_bl["Label"].to_numpy(dtype=np.int32)
            s_bl = clf_full.predict_proba(d_bl[cols].to_numpy(dtype=np.float32))[:, 1]
            _, thr_bl = recall_at_fpr(y_bl, s_bl, 0.010)
            m_bl = compute_nids_metrics(y_bl, s_bl, threshold=thr_bl)
            bl_pr, bl_r1 = m_bl["pr_auc"], m_bl["recall_fpr_1.0pct"]
            np.savez(pr_dir / f"{name}_Blind_pr.npz", y_true=y_bl, y_score=s_bl)

        return {
            "model": name,
            "feature_set": fset,
            "imbalance_method": imb,
            "params": int(clf_full.n_estimators_),
            "latency_ms_per_flow": m_val["latency_ms_per_flow"],
            "val_pr_auc": m_val["pr_auc"],
            "val_recall_at_1pct_fpr": m_val["recall_fpr_1.0pct"],
            "z1_recall_at_1pct_fpr": m_z1["recall_fpr_1.0pct"],
            "z2_recall_at_1pct_fpr": m_z2["recall_fpr_1.0pct"],
            "z3_unsw_pr_auc": m_z3["pr_auc"],
            "z3_unsw_recall_at_1pct_fpr": m_z3["recall_fpr_1.0pct"],
            "blind_toniot_pr_auc": bl_pr,
            "blind_toniot_recall_at_1pct_fpr": bl_r1,
        }

    rows = [_run_spec("F1_LGBM_Raw49", "raw_49", "none", df_tr_49, df_va_49, blind_49, RAW_49_COLS, False, False)]
    del df_tr_49, df_va_49, blind_49
    gc.collect()

    # Load vetted 42-col Parquets ONLY after Raw49 is freed from RAM
    keep_42_cols = ["dataset", "Label", "Attack", "family", "z1_mask", "z2_mask", "z3_mask"] + ALL_MODEL_COLS
    df_tr_42 = pd.read_parquet(PARQUET_DIR / "train.parquet", columns=keep_42_cols)
    df_va_42 = pd.read_parquet(PARQUET_DIR / "val.parquet", columns=keep_42_cols)

    blind_42 = None
    if eval_blind:
        from phase2.build_causal_features import apply_log1p, compute_causal_features_and_neighbors
        from phase2.config import ARTIFACTS_DIR, SCALED_CLIP
        import joblib

        scaler = joblib.load(ARTIFACTS_DIR / "pooled_robust_scaler.joblib")
        df_b = read_and_sort_dataset(DATASETS[BLIND_TARGET_DATASET])
        df_b, _, _ = compute_causal_features_and_neighbors(df_b)
        df_b_log = apply_log1p(df_b, inplace=True)
        df_b_log[ALL_MODEL_COLS] = np.clip(
            scaler.transform(df_b_log[ALL_MODEL_COLS].to_numpy(dtype=np.float32)),
            SCALED_CLIP[0],
            SCALED_CLIP[1],
        ).astype(np.float32)
        blind_42 = df_b_log

    for name, fset, imb, cols, unbal, smote in [
        ("F2_LGBM_W1_SMOTE", "vetted_32", "smote_train_only", SINGLE_FLOW_COLS, False, True),
        ("F3_LGBM_W1_ClassWt", "vetted_32", "is_unbalance", SINGLE_FLOW_COLS, True, False),
        ("F4_LGBM_Causal42_ClassWt", "causal_42", "is_unbalance", ALL_MODEL_COLS, True, False),
    ]:
        rows.append(_run_spec(name, fset, imb, df_tr_42, df_va_42, blind_42, cols, unbal, smote))

    df_out = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / f"block_a_feature_smote_seed{seed}.csv"
    df_out.to_csv(out_csv, index=False)

    init_mlflow()
    for row in rows:
        with mlflow.start_run(run_name=f"{row['model']}_seed{seed}"):
            mlflow.set_tag("stage", "block_a_ablation")
            mlflow.log_params({"model": row["model"], "feature_set": row["feature_set"], "imbalance_method": row["imbalance_method"], "seed": seed})
            log_dict_metrics(row)
            log_artifact_if_exists(out_csv, "results")

    print("\nBlock A Summary:\n", df_out.to_string(index=False))
    return df_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Block A: Feature & SMOTE Ablations (F1–F4).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_blind", action="store_true")
    args = parser.parse_args()
    run_all_ablations(seed=args.seed, eval_blind=args.eval_blind)


if __name__ == "__main__":
    main()
