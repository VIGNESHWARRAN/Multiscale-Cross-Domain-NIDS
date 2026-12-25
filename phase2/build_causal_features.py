import argparse
import gc
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

PHASE2_DIR = Path(__file__).resolve().parent
if str(PHASE2_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR.parent))

from phase2.config import (
    ALL_MODEL_COLS,
    ARTIFACTS_DIR,
    BOT_IOT_TRAIN_CAP_PER_ATTACK,
    CANONICAL_ATTACK_MAP,
    CAUSAL_CONTEXT_COLS,
    CONTINUOUS_FLOW_COLS,
    DATASETS,
    FAMILY_TO_ID,
    K_NEIGHBORS,
    LOG1P_COLS,
    MAX_NEIGHBOR_AGE_MS,
    MAX_TRAIN_DUP_REPEATS,
    PARQUET_DIR,
    PURGE_MS,
    RAW_READ_COLS,
    SCALED_CLIP,
    SESSION_GAP_MS,
    SINGLE_FLOW_COLS,
    SOURCE_DATASETS,
    WIN_5S_MS,
    WIN_60S_MS,
    Z1_HOLDOUT,
    Z2_HOLDOUT_FAMILY,
    Z3_HOLDOUT_DATASET,
)
from phase2.mlflow_utils import init_mlflow, log_artifact_if_exists

try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    HAS_POLARS = False


def read_and_sort_dataset(csv_path: Path) -> pd.DataFrame:
    """Read raw NetFlow v3 CSV and sort strictly by (FLOW_START_MILLISECONDS, FLOW_END_MILLISECONDS)."""
    if HAS_POLARS:
        lf = pl.scan_csv(str(csv_path)).select(RAW_READ_COLS)
        df_pl = lf.collect()
        df = df_pl.to_pandas()
    else:
        df = pd.read_csv(csv_path, usecols=RAW_READ_COLS, low_memory=False)

    df["Attack"] = df["Attack"].astype(str).str.strip()
    df["family"] = df["Attack"].map(CANONICAL_ATTACK_MAP).fillna("Dataset-Specific/Other")
    df["family_id"] = df["family"].map(FAMILY_TO_ID).astype(np.int32)
    df["Label"] = pd.to_numeric(df["Label"], errors="coerce").fillna(0).astype(np.int8)

    df["FLOW_START_MILLISECONDS"] = pd.to_numeric(df["FLOW_START_MILLISECONDS"], errors="coerce")
    df["FLOW_END_MILLISECONDS"] = pd.to_numeric(df["FLOW_END_MILLISECONDS"], errors="coerce")
    df = df.dropna(subset=["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"])

    df["FLOW_START_MILLISECONDS"] = df["FLOW_START_MILLISECONDS"].astype(np.int64)
    df["FLOW_END_MILLISECONDS"] = df["FLOW_END_MILLISECONDS"].astype(np.int64)
    df["IPV4_DST_ADDR"] = df["IPV4_DST_ADDR"].astype(str).str.strip()
    df["L4_DST_PORT"] = pd.to_numeric(df["L4_DST_PORT"], errors="coerce").fillna(0).astype(np.int32)

    # Explicit chronological sort (mergesort preserves deterministic tie-breaking)
    df = df.sort_values(
        ["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"],
        kind="mergesort",
    ).reset_index(drop=True)

    # Engineer 4 decoded binary flags/protocol
    proto = pd.to_numeric(df["PROTOCOL"], errors="coerce").fillna(-1).astype(np.int32)
    flags = pd.to_numeric(df["TCP_FLAGS"], errors="coerce").fillna(0).astype(np.int32)
    df["is_tcp"] = (proto == 6).astype(np.float32)
    df["is_udp"] = (proto == 17).astype(np.float32)
    df["flag_syn"] = ((flags & 2) > 0).astype(np.float32)
    df["flag_ack"] = ((flags & 16) > 0).astype(np.float32)

    for col in CONTINUOUS_FLOW_COLS:
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float32)
        vals = np.where(np.isfinite(vals), vals, 0.0)
        df[col] = vals

    # Assign session_id incrementing whenever FLOW_START[i] - FLOW_END[i-1] > 60_000 ms
    t_start = df["FLOW_START_MILLISECONDS"].to_numpy()
    t_end = df["FLOW_END_MILLISECONDS"].to_numpy()
    if len(df) > 1:
        gap = t_start[1:] - t_end[:-1]
        is_new_sess = np.concatenate(([False], gap > SESSION_GAP_MS))
        df["session_id"] = np.cumsum(is_new_sess).astype(np.int32)
    else:
        df["session_id"] = np.zeros(len(df), dtype=np.int32)

    return df


def compute_causal_features_and_neighbors(
    df: pd.DataFrame,
    k_neighbors: int = K_NEIGHBORS,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Compute strictly causal dst_grouped rolling features over [t - 5s, t] and [t - 60s, t]
    within each (session_id, IPV4_DST_ADDR) group, plus K=16 causal neighbor indices & log dt.
    """
    n = len(df)
    ctx_arr = np.zeros((n, len(CAUSAL_CONTEXT_COLS)), dtype=np.float32)
    nb_idx = np.full((n, k_neighbors), -1, dtype=np.int32)
    nb_log_dt = np.zeros((n, k_neighbors), dtype=np.float32)

    t_start = df["FLOW_START_MILLISECONDS"].to_numpy()
    ports = df["L4_DST_PORT"].to_numpy()
    syn_arr = df["flag_syn"].to_numpy()
    ack_arr = df["flag_ack"].to_numpy()
    iat_std_arr = df["SRC_TO_DST_IAT_STDDEV"].to_numpy()

    # Group indices by (session_id, IPV4_DST_ADDR) while preserving sorted row order
    sess_codes = df["session_id"].to_numpy()
    dst_codes, _ = pd.factorize(df["IPV4_DST_ADDR"], sort=False)
    group_key = sess_codes.astype(np.int64) * (int(dst_codes.max()) + 1 if n > 0 else 1) + dst_codes.astype(np.int64)

    order = np.argsort(group_key, kind="mergesort")
    sorted_keys = group_key[order]
    splits = np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [n]))

    for g_s, g_e in zip(starts, ends):
        grp_indices = order[g_s:g_e]
        m = len(grp_indices)
        l5 = 0
        l60 = 0

        sum_syn_5 = 0.0
        sum_iat_5 = 0.0
        sum_dt_5 = 0.0
        sum_dt2_5 = 0.0
        ports_5: dict[int, int] = defaultdict(int)

        sum_syn_60 = 0.0
        sum_ack_60 = 0.0
        sum_dt_60 = 0.0
        sum_dt2_60 = 0.0
        ports_60: dict[int, int] = defaultdict(int)

        for pos in range(m):
            cur_idx = int(grp_indices[pos])
            t_cur = int(t_start[cur_idx])

            # Add current row into causal 5s and 60s accumulators
            p_cur = int(ports[cur_idx])
            s_cur = float(syn_arr[cur_idx])
            a_cur = float(ack_arr[cur_idx])
            iat_cur = float(iat_std_arr[cur_idx])

            sum_syn_5 += s_cur
            sum_iat_5 += iat_cur
            ports_5[p_cur] += 1

            sum_syn_60 += s_cur
            sum_ack_60 += a_cur
            ports_60[p_cur] += 1

            if pos > l5:
                dt_in_5 = float(t_cur - int(t_start[int(grp_indices[pos - 1])]))
                sum_dt_5 += dt_in_5
                sum_dt2_5 += dt_in_5 * dt_in_5
            if pos > l60:
                dt_in_60 = float(t_cur - int(t_start[int(grp_indices[pos - 1])]))
                sum_dt_60 += dt_in_60
                sum_dt2_60 += dt_in_60 * dt_in_60

            # Evict flows older than 5s
            while l5 < pos and (t_cur - int(t_start[int(grp_indices[l5])])) > WIN_5S_MS:
                old_idx = int(grp_indices[l5])
                next_idx = int(grp_indices[l5 + 1])
                dt_out_5 = float(int(t_start[next_idx]) - int(t_start[old_idx]))
                sum_dt_5 -= dt_out_5
                sum_dt2_5 -= dt_out_5 * dt_out_5
                old_p = int(ports[old_idx])
                sum_syn_5 -= float(syn_arr[old_idx])
                sum_iat_5 -= float(iat_std_arr[old_idx])
                ports_5[old_p] -= 1
                if ports_5[old_p] <= 0:
                    del ports_5[old_p]
                l5 += 1

            # Evict flows older than 60s
            while l60 < pos and (t_cur - int(t_start[int(grp_indices[l60])])) > WIN_60S_MS:
                old_idx = int(grp_indices[l60])
                next_idx = int(grp_indices[l60 + 1])
                dt_out_60 = float(int(t_start[next_idx]) - int(t_start[old_idx]))
                sum_dt_60 -= dt_out_60
                sum_dt2_60 -= dt_out_60 * dt_out_60
                old_p = int(ports[old_idx])
                sum_syn_60 -= float(syn_arr[old_idx])
                sum_ack_60 -= float(ack_arr[old_idx])
                ports_60[old_p] -= 1
                if ports_60[old_p] <= 0:
                    del ports_60[old_p]
                l60 += 1

            cnt_5 = pos - l5 + 1
            cnt_60 = pos - l60 + 1

            # O(1) inter-flow dt CV over 5s and 60s causal windows
            if cnt_5 >= 3:
                n_d5 = cnt_5 - 1
                mean_d5 = sum_dt_5 / n_d5
                if mean_d5 > 0.0:
                    var_d5 = max(0.0, (sum_dt2_5 / n_d5) - (mean_d5 * mean_d5))
                    dt_cv_5 = math.sqrt(var_d5) / (mean_d5 + 1e-6)
                else:
                    dt_cv_5 = 0.0
            else:
                dt_cv_5 = 0.0

            if cnt_60 >= 3:
                n_d60 = cnt_60 - 1
                mean_d60 = sum_dt_60 / n_d60
                if mean_d60 > 0.0:
                    var_d60 = max(0.0, (sum_dt2_60 / n_d60) - (mean_d60 * mean_d60))
                    dt_cv_60 = math.sqrt(var_d60) / (mean_d60 + 1e-6)
                else:
                    dt_cv_60 = 0.0
            else:
                dt_cv_60 = 0.0

            ctx_arr[cur_idx, 0] = sum_iat_5 / cnt_5
            ctx_arr[cur_idx, 1] = len(ports_5) / cnt_5
            ctx_arr[cur_idx, 2] = dt_cv_5
            ctx_arr[cur_idx, 3] = math.log1p(cnt_5)
            ctx_arr[cur_idx, 4] = sum_syn_5 / cnt_5
            ctx_arr[cur_idx, 5] = dt_cv_60
            ctx_arr[cur_idx, 6] = len(ports_60) / cnt_60
            ctx_arr[cur_idx, 7] = math.log1p(cnt_60)
            ctx_arr[cur_idx, 8] = sum_syn_60 / cnt_60
            ctx_arr[cur_idx, 9] = sum_ack_60 / cnt_60

            # Up to K=16 most recent causally active prior flows in [l60, pos)
            nb_start = l60 if (pos - l60) <= k_neighbors else (pos - k_neighbors)
            n_nb = pos - nb_start
            for k_i in range(n_nb):
                nb_g_idx = int(grp_indices[nb_start + k_i])
                nb_idx[cur_idx, k_i] = nb_g_idx
                dt_v = t_cur - int(t_start[nb_g_idx])
                nb_log_dt[cur_idx, k_i] = math.log1p(dt_v if dt_v > 0 else 0)

    for j, col in enumerate(CAUSAL_CONTEXT_COLS):
        df[col] = ctx_arr[:, j]

    return df, nb_idx, nb_log_dt


def assign_source_split(df: pd.DataFrame, dataset_name: str) -> np.ndarray:
    """
    Assign TRAIN / VAL / PURGE split per dataset hygiene rules:
      - NF-CICIDS2018-v3: per-class chronological 70/30 blocked split + 120s purge buffer
      - NF-UNSW-NB15-v3: global chronological 70/30 split + 120s purge buffer
      - NF-BoT-IoT-v3: session-block 70/30 split + 120s purge buffer
    """
    n = len(df)
    ts = df["FLOW_START_MILLISECONDS"].to_numpy()
    split = np.full(n, "TRAIN", dtype=object)

    if dataset_name == "NF-UNSW-NB15-v3":
        cut_t = ts[int(0.70 * n)]
        split[(ts >= cut_t - PURGE_MS // 2) & (ts <= cut_t + PURGE_MS // 2)] = "PURGE"
        split[ts > cut_t + PURGE_MS // 2] = "VAL"
        return split

    if dataset_name == "NF-CICIDS2018-v3":
        for _, grp in df.groupby("Attack", sort=False):
            idx = grp.index.to_numpy()
            t_cls = ts[idx]
            span = int(t_cls[-1] - t_cls[0])
            cut_pos = int(0.70 * len(idx))
            cut_t = t_cls[cut_pos]
            if span >= 600_000:
                p_mask = (t_cls >= cut_t - PURGE_MS // 2) & (t_cls <= cut_t + PURGE_MS // 2)
                v_mask = t_cls > cut_t + PURGE_MS // 2
                split[idx[p_mask]] = "PURGE"
                split[idx[v_mask]] = "VAL"
            else:
                split[idx[cut_pos:]] = "VAL"
        return split

    if dataset_name == "NF-BoT-IoT-v3":
        # Split each substantial session (>= 600s) 70/30 with 120s purge; short sessions 70/30 globally
        sess_ids = df["session_id"].to_numpy()
        for sid in np.unique(sess_ids):
            idx = np.flatnonzero(sess_ids == sid)
            t_s = ts[idx]
            dur = int(t_s[-1] - t_s[0])
            if dur >= 600_000:
                cut_t = t_s[0] + int(0.70 * dur)
                split[idx[(t_s >= cut_t - PURGE_MS // 2) & (t_s <= cut_t + PURGE_MS // 2)]] = "PURGE"
                split[idx[t_s > cut_t + PURGE_MS // 2]] = "VAL"
            else:
                cut_pos = int(0.70 * len(idx))
                split[idx[cut_pos:]] = "VAL"
        return split

    raise ValueError(f"Unknown source dataset: {dataset_name}")


def apply_log1p(df: pd.DataFrame, inplace: bool = False) -> pd.DataFrame:
    out = df if inplace else df.copy()
    for col in LOG1P_COLS:
        vals = out[col].to_numpy(dtype=np.float32)
        out[col] = np.log1p(np.maximum(vals, 0.0))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build causal features & splits for AMCL-SetProto.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_frames = []
    val_frames = []
    flow_banks = []
    ref_offset = 0
    nb_cols = [f"nb_idx_{k}" for k in range(K_NEIGHBORS)]
    dt_cols = [f"nb_dt_{k}" for k in range(K_NEIGHBORS)]
    keep_base = ["dataset", "dataset_id", "Label", "Attack", "family", "family_id", "session_id"] + ALL_MODEL_COLS

    for ds_id, ds_name in enumerate(SOURCE_DATASETS):
        tmp_tr = PARQUET_DIR / f"_cache_{ds_name}_tr.parquet"
        tmp_va = PARQUET_DIR / f"_cache_{ds_name}_va.parquet"
        tmp_bk = PARQUET_DIR / f"_cache_{ds_name}_bank.npy"

        if tmp_tr.exists() and tmp_va.exists() and tmp_bk.exists():
            print(f"\n[build_causal_features] Loading cached {ds_name} ...")
            df_tr = pd.read_parquet(tmp_tr)
            df_va = pd.read_parquet(tmp_va)
            bank_ds = np.load(tmp_bk, mmap_mode="r")
            flow_banks.append(tmp_bk)
            ref_offset += len(bank_ds)
            del bank_ds
            train_frames.append(df_tr)
            val_frames.append(df_va)
            continue

        print(f"\n[build_causal_features] Processing {ds_name} ...")
        df = read_and_sort_dataset(DATASETS[ds_name])
        df["dataset"] = ds_name
        df["dataset_id"] = np.int8(ds_id)

        df, nb_idx, nb_log_dt = compute_causal_features_and_neighbors(df, k_neighbors=K_NEIGHBORS)
        split_arr = assign_source_split(df, ds_name)

        # In-place log1p and immediately drop unused raw columns to save RAM
        apply_log1p(df, inplace=True)
        df = df[keep_base].copy()
        gc.collect()

        # Save raw log1p-transformed 32 single-flow features to disk so RAM stays low
        np.save(tmp_bk, df[SINGLE_FLOW_COLS].to_numpy(dtype=np.float32))
        flow_banks.append(tmp_bk)

        for k in range(K_NEIGHBORS):
            raw_nb = nb_idx[:, k]
            df[f"nb_idx_{k}"] = np.where(raw_nb >= 0, raw_nb + ref_offset, -1).astype(np.int32)
            df[f"nb_dt_{k}"] = nb_log_dt[:, k].astype(np.float32)

        ref_offset += len(df)
        del nb_idx, nb_log_dt

        # Extract TRAIN and VAL without holding full copy
        tr_mask = split_arr == "TRAIN"
        va_mask = split_arr == "VAL"
        df_tr = df.loc[tr_mask].reset_index(drop=True)
        df_va = df.loc[va_mask].reset_index(drop=True)
        del df, split_arr
        gc.collect()

        # Aggressively cap NF-BoT-IoT-v3 attacks in Train (only 0.31% Benign)
        if ds_name == "NF-BoT-IoT-v3":
            keep_parts = [df_tr[df_tr["Label"] == 0]]
            for _, grp in df_tr[df_tr["Label"] == 1].groupby("Attack", sort=False):
                if len(grp) > BOT_IOT_TRAIN_CAP_PER_ATTACK:
                    grp = grp.sample(n=BOT_IOT_TRAIN_CAP_PER_ATTACK, random_state=args.seed)
                keep_parts.append(grp)
            df_tr = pd.concat(keep_parts, ignore_index=True)

        # Train-only deduplication: max 5,000 repeats of exact 42-feature vectors per (dataset, Attack, session_id)
        dup_keys = ["dataset", "Attack", "session_id"] + ALL_MODEL_COLS
        dup_rank = df_tr.groupby(dup_keys, sort=False).cumcount()
        before_dedup = len(df_tr)
        df_tr = df_tr[dup_rank < MAX_TRAIN_DUP_REPEATS].reset_index(drop=True)
        print(f"  {ds_name}: Train={len(df_tr):,} (dedup from {before_dedup:,}) | Val={len(df_va):,}")

        df_tr.to_parquet(tmp_tr, index=False)
        df_va.to_parquet(tmp_va, index=False)
        train_frames.append(df_tr)
        val_frames.append(df_va)
        gc.collect()

    df_train = pd.concat(train_frames, ignore_index=True)
    df_val = pd.concat(val_frames, ignore_index=True)
    del train_frames, val_frames
    gc.collect()

    # Fit ONE pooled RobustScaler strictly on X_train
    print("\nFitting ONE pooled RobustScaler on X_train ...")
    scaler = RobustScaler()
    x_tr_scaled = scaler.fit_transform(df_train[ALL_MODEL_COLS].to_numpy(dtype=np.float32))
    x_tr_scaled = np.clip(x_tr_scaled, SCALED_CLIP[0], SCALED_CLIP[1]).astype(np.float32)
    df_train[ALL_MODEL_COLS] = x_tr_scaled
    del x_tr_scaled
    gc.collect()

    x_va_scaled = scaler.transform(df_val[ALL_MODEL_COLS].to_numpy(dtype=np.float32))
    x_va_scaled = np.clip(x_va_scaled, SCALED_CLIP[0], SCALED_CLIP[1]).astype(np.float32)
    df_val[ALL_MODEL_COLS] = x_va_scaled
    del x_va_scaled
    gc.collect()

    # Compact neighbor indices using a 39MB boolean mask
    total_ref_rows = ref_offset
    used_mask = np.zeros(total_ref_rows, dtype=bool)
    for col in nb_cols:
        arr_tr = df_train[col].to_numpy()
        used_mask[arr_tr[arr_tr >= 0]] = True
        arr_va = df_val[col].to_numpy()
        used_mask[arr_va[arr_va >= 0]] = True
    used_ids = np.flatnonzero(used_mask)
    del used_mask

    remap = np.full(total_ref_rows, -1, dtype=np.int32)
    remap[used_ids] = np.arange(len(used_ids), dtype=np.int32)

    for col in nb_cols:
        arr_tr = df_train[col].to_numpy()
        df_train[col] = np.where(arr_tr >= 0, remap[np.maximum(arr_tr, 0)], -1).astype(np.int32)
        arr_va = df_val[col].to_numpy()
        df_val[col] = np.where(arr_va >= 0, remap[np.maximum(arr_va, 0)], -1).astype(np.int32)
    del remap
    gc.collect()

    # Add zero-day protocol mask columns (Z1, Z2, Z3) vectorized
    z1_keys = {f"{d}::{a}" for d, a in Z1_HOLDOUT}
    for split_df, is_tr in [(df_train, True), (df_val, False)]:
        ds_atk = split_df["dataset"].astype(str) + "::" + split_df["Attack"].astype(str)
        is_z1_hold = ds_atk.isin(z1_keys)
        split_df["z1_mask"] = (~is_z1_hold) if is_tr else is_z1_hold

        is_z2_hold = split_df["family"] == Z2_HOLDOUT_FAMILY
        if is_tr:
            split_df["z2_mask"] = ~is_z2_hold
        else:
            split_df["z2_mask"] = is_z2_hold & (split_df["dataset"] == "NF-UNSW-NB15-v3")

        is_z3_hold = split_df["dataset"] == Z3_HOLDOUT_DATASET
        split_df["z3_mask"] = (~is_z3_hold) if is_tr else is_z3_hold

    keep_meta = [
        "dataset", "dataset_id", "Label", "Attack", "family", "family_id",
        "session_id", "z1_mask", "z2_mask", "z3_mask",
    ]
    out_cols = keep_meta + ALL_MODEL_COLS + nb_cols + dt_cols

    n_train_rows = len(df_train)
    n_val_rows = len(df_val)
    df_train[out_cols].to_parquet(PARQUET_DIR / "train.parquet", index=False)
    del df_train
    gc.collect()
    df_val[out_cols].to_parquet(PARQUET_DIR / "val.parquet", index=False)
    del df_val
    gc.collect()

    # Build compact flow_bank.npy directly via memmap (near-zero RAM)
    n_bank = len(used_ids)
    center_32 = scaler.center_[: len(SINGLE_FLOW_COLS)].astype(np.float32)
    scale_32 = scaler.scale_[: len(SINGLE_FLOW_COLS)].astype(np.float32)
    scale_32 = np.where(scale_32 == 0.0, 1.0, scale_32)

    bank_mm = np.lib.format.open_memmap(
        PARQUET_DIR / "flow_bank.npy",
        mode="w+",
        dtype=np.float32,
        shape=(n_bank, len(SINGLE_FLOW_COLS)),
    )
    offset = 0
    write_pos = 0
    for bk_path in flow_banks:
        b = np.load(bk_path, mmap_mode="r")
        b_len = len(b)
        mask_ids = used_ids[(used_ids >= offset) & (used_ids < offset + b_len)] - offset
        if len(mask_ids) > 0:
            chunk_b = np.array(b[mask_ids], dtype=np.float32)
            chunk_b -= center_32
            chunk_b /= scale_32
            np.clip(chunk_b, SCALED_CLIP[0], SCALED_CLIP[1], out=chunk_b)
            bank_mm[write_pos : write_pos + len(chunk_b)] = chunk_b
            write_pos += len(chunk_b)
            del chunk_b
        offset += b_len
        del b
    bank_mm.flush()
    del bank_mm
    print(f"Saved compact flow_bank.npy: ({n_bank}, {len(SINGLE_FLOW_COLS)})")
    joblib.dump(scaler, ARTIFACTS_DIR / "pooled_robust_scaler.joblib")

    with open(ARTIFACTS_DIR / "feature_schema.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "single_flow_cols": SINGLE_FLOW_COLS,
                "causal_context_cols": CAUSAL_CONTEXT_COLS,
                "all_model_cols": ALL_MODEL_COLS,
                "log1p_cols": LOG1P_COLS,
                "scaled_clip": list(SCALED_CLIP),
            },
            f,
            indent=2,
        )

    print(f"\nSaved train.parquet ({n_train_rows:,} rows) and val.parquet ({n_val_rows:,} rows).")

    uri = init_mlflow()
    with mlflow.start_run(run_name=f"preprocess_causal42_seed{args.seed}"):
        mlflow.set_tag("stage", "preprocessing")
        mlflow.log_params(
            {
                "seed": args.seed,
                "session_gap_ms": SESSION_GAP_MS,
                "purge_ms": PURGE_MS,
                "k_neighbors": K_NEIGHBORS,
                "bot_iot_train_cap": BOT_IOT_TRAIN_CAP_PER_ATTACK,
                "max_dup_repeats": MAX_TRAIN_DUP_REPEATS,
                "n_features": len(ALL_MODEL_COLS),
                "scaled_clip": str(SCALED_CLIP),
            }
        )
        mlflow.log_metrics(
            {
                "train_rows": n_train_rows,
                "val_rows": n_val_rows,
                "flow_bank_rows": n_bank,
            }
        )
        log_artifact_if_exists(ARTIFACTS_DIR / "pooled_robust_scaler.joblib", "preprocessing")
        log_artifact_if_exists(ARTIFACTS_DIR / "feature_schema.json", "preprocessing")
    print(f"Logged preprocessing run to MLflow ({uri}).")


if __name__ == "__main__":
    main()
