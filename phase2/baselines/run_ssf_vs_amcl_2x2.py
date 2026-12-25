import argparse
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

PHASE2_DIR = Path(__file__).resolve().parents[1]
EXTERNAL_DIR = Path(__file__).resolve().parent / "external"
if str(PHASE2_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR.parent))

from phase2.baselines.run_feature_smote_ablations import RAW_49_COLS, load_or_build_raw49_splits
from phase2.baselines.run_helios_vs_amcl_our_preproc import run_amcl_our_preproc, sample_2_8_df
from phase2.baselines.run_helios_vs_amcl_same_preproc import build_helios_pool, run_amcl_same_preproc
from phase2.config import (
    ALL_MODEL_COLS,
    FAMILY_TO_ID,
    K_NEIGHBORS,
    PARQUET_DIR,
    RESULTS_DIR,
)
from phase2.data_utils import compute_nids_metrics, recall_at_fpr, set_seed
from phase2.mlflow_utils import init_mlflow, log_artifact_if_exists, log_dict_metrics


def ssf_preprocess(x_tr: np.ndarray, x_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SSF utils.py preprocessing: sklearn MinMaxScaler fit on Train."""
    scaler = MinMaxScaler()
    x_tr_s = scaler.fit_transform(x_tr).astype(np.float32)
    x_ev_s = np.clip(scaler.transform(x_ev), 0.0, 1.0).astype(np.float32)
    return x_tr_s, x_ev_s


def run_ssf_model(
    x_tr: np.ndarray,
    y_bin_tr: np.ndarray,
    x_ev: np.ndarray,
    y_bin_ev: np.ndarray,
    unseen_mask: np.ndarray,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> dict:
    """
    Run INFOCOM 2025 SSF (AE_classifier + InfoNCELoss + MSE + BCELoss)
    directly from phase2/baselines/external/ssf/utils.py.
    """
    ssf_dir = EXTERNAL_DIR / "ssf"
    if not ssf_dir.exists():
        raise FileNotFoundError(f"SSF repo not found at {ssf_dir}")

    sys.path.insert(0, str(ssf_dir))
    try:
        from utils import AE_classifier, InfoNCELoss  # type: ignore

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = AE_classifier(input_dim=x_tr.shape[1]).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        infonce_fn = InfoNCELoss(device, temperature=0.02)
        bce_fn = nn.BCELoss()
        opt = torch.optim.Adam(model.parameters(), lr=lr)

        dl = DataLoader(
            TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_bin_tr.astype(np.float32))),
            batch_size=batch_size,
            shuffle=True,
        )
        for _ in range(epochs):
            model.train()
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                enc, dec, cls_prob = model(xb)
                loss_bce = bce_fn(cls_prob.squeeze(-1), yb).mean()
                loss_mse = F.mse_loss(dec, xb)
                loss_nce = infonce_fn(enc, yb).mean()
                loss = loss_bce + 0.5 * loss_mse + 0.1 * loss_nce
                loss.backward()
                opt.step()

        model.eval()
        scores_l = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for (xb,) in DataLoader(TensorDataset(torch.from_numpy(x_ev)), batch_size=2048, shuffle=False):
                _, _, cls_prob = model(xb.to(device))
                scores_l.append(cls_prob.squeeze(-1).cpu().numpy())
        lat_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(x_ev), 1)
        scores = np.concatenate(scores_l)

        _, thr = recall_at_fpr(y_bin_ev, scores, 0.010)
        met = compute_nids_metrics(y_bin_ev, scores, threshold=thr, unseen_mask=unseen_mask)
        known_mask = ~unseen_mask
        met.update(
            {
                "known_acc": round(float(((scores[known_mask] >= thr).astype(int) == y_bin_ev[known_mask]).mean()) if known_mask.any() else 0.0, 5),
                "unseen_tpr": round(float((scores[unseen_mask] >= thr).mean()) if unseen_mask.any() else 0.0, 5),
                "latency_ms_per_flow": round(lat_ms, 6),
                "params": n_params,
            }
        )
        return met
    finally:
        if str(ssf_dir) in sys.path:
            sys.path.remove(str(ssf_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled 2x2: SSF (INFOCOM 2025) vs AMCL-SetProto.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--max_per_class", type=int, default=2_500)
    args = parser.parse_args()

    set_seed(args.seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    init_mlflow()
    rows = []

    # Part A: SSF Preprocessing (Raw 49 + MinMaxScaler)
    df_tr_49, df_va_49 = load_or_build_raw49_splits(seed=args.seed)
    ds_map = {"NF-CICIDS2018-v3": 0, "NF-UNSW-NB15-v3": 1, "NF-BoT-IoT-v3": 2}
    for d in (df_tr_49, df_va_49):
        d["dataset_id"] = d["dataset"].map(ds_map).astype(np.int64)
        d["family_id"] = d["family"].map(FAMILY_TO_ID).astype(np.int64)

    cic_tr = df_tr_49[(df_tr_49["dataset"] == "NF-CICIDS2018-v3") & (df_tr_49["z1_mask"])]
    cic_ev = df_va_49[df_va_49["dataset"] == "NF-CICIDS2018-v3"]
    x_tr_a, yf_tr_a, yb_tr_a, dm_tr_a, x_te_id, yf_te_id, yb_te_id, _ = build_helios_pool(cic_tr, args.max_per_class, seed=2024)
    x_ev_a = np.vstack([x_te_id, cic_ev[cic_ev["z1_mask"]][RAW_49_COLS].to_numpy(dtype=np.float32)])
    yf_ev_a = np.concatenate([yf_te_id, cic_ev[cic_ev["z1_mask"]]["family_id"].to_numpy(dtype=np.int64)])
    yb_ev_a = np.concatenate([yb_te_id, cic_ev[cic_ev["z1_mask"]]["Label"].to_numpy(dtype=np.int32)])
    unseen_a = np.concatenate([np.zeros(len(x_te_id), dtype=bool), np.ones(len(x_ev_a) - len(x_te_id), dtype=bool)])

    z3_tr = df_tr_49[df_tr_49["z3_mask"]]
    z3_ev = df_va_49[df_va_49["z3_mask"]]
    x_tr_b, yf_tr_b, yb_tr_b, dm_tr_b, _, _, _, _ = build_helios_pool(z3_tr, args.max_per_class, seed=2024)
    x_ev_b = z3_ev[RAW_49_COLS].to_numpy(dtype=np.float32)
    yf_ev_b = z3_ev["family_id"].to_numpy(dtype=np.int64)
    yb_ev_b = z3_ev["Label"].to_numpy(dtype=np.int32)
    unseen_b = yb_ev_b == 1

    for regime, xtr, yftr, ybtr, dmtr, xev, yfev, ybev, unsm in [
        ("Within_CICIDS", x_tr_a, yf_tr_a, yb_tr_a, dm_tr_a, x_ev_a, yf_ev_a, yb_ev_a, unseen_a),
        ("CrossDataset_Z3_UNSW", x_tr_b, yf_tr_b, yb_tr_b, dm_tr_b, x_ev_b, yf_ev_b, yb_ev_b, unseen_b),
    ]:
        xtr_s, xev_s = ssf_preprocess(xtr, xev)
        print(f"\n[SSF Preproc | {regime}] Raw 49 MinMax | Train={len(xtr_s):,}, Eval={len(xev_s):,}")
        ms = run_ssf_model(xtr_s, ybtr, xev_s, ybev, unsm, epochs=args.epochs, batch_size=256, lr=1e-3)
        ms.update({"preproc": "SSF_MinMax49", "regime": regime, "model": "SSF_INFOCOM25"})
        ma = run_amcl_same_preproc(xtr_s, yftr, ybtr, dmtr, xev_s, yfev, ybev, unsm, epochs=args.epochs, batch_size=256, lr=1e-3, seed=args.seed)
        ma.update({"preproc": "SSF_MinMax49", "regime": regime, "model": "AMCL_SetProto"})
        rows.extend([ms, ma])

    import gc
    del df_tr_49, df_va_49
    gc.collect()

    # Part B: Our Preprocessing (Causal 42 + log1p + Pooled RobustScaler + K=16 Set)
    nb_cols = [f"nb_idx_{k}" for k in range(K_NEIGHBORS)]
    dt_cols = [f"nb_dt_{k}" for k in range(K_NEIGHBORS)]
    keep_cols = ["dataset", "dataset_id", "Label", "family", "family_id", "z1_mask", "z3_mask"] + ALL_MODEL_COLS + nb_cols + dt_cols
    df_tr = pd.read_parquet(PARQUET_DIR / "train.parquet", columns=keep_cols)
    df_va = pd.read_parquet(PARQUET_DIR / "val.parquet", columns=keep_cols)
    flow_bank = np.load(PARQUET_DIR / "flow_bank.npy", mmap_mode="r")

    cic_tr_o = df_tr[(df_tr["dataset"] == "NF-CICIDS2018-v3") & (df_tr["z1_mask"])]
    cic_ev_o = df_va[df_va["dataset"] == "NF-CICIDS2018-v3"]
    d_tr_a, d_te_id = sample_2_8_df(cic_tr_o, args.max_per_class, seed=2024)
    d_un_a = cic_ev_o[cic_ev_o["z1_mask"]].reset_index(drop=True)
    d_ev_a = pd.concat([d_te_id, d_un_a], ignore_index=True)
    un_o_a = np.concatenate([np.zeros(len(d_te_id), dtype=bool), np.ones(len(d_un_a), dtype=bool)])

    z3_tr_o = df_tr[df_tr["z3_mask"]]
    d_tr_b, _ = sample_2_8_df(z3_tr_o, args.max_per_class, seed=2024)
    d_ev_b = df_va[df_va["z3_mask"]].reset_index(drop=True)
    un_o_b = d_ev_b["Label"].to_numpy(dtype=np.int32) == 1
    del df_tr, df_va, cic_tr_o, cic_ev_o, z3_tr_o
    gc.collect()

    for regime, dtr, dev, unsm in [
        ("Within_CICIDS", d_tr_a, d_ev_a, un_o_a),
        ("CrossDataset_Z3_UNSW", d_tr_b, d_ev_b, un_o_b),
    ]:
        print(f"\n[Our Preproc | {regime}] Causal 42 cols | Train={len(dtr):,}, Eval={len(dev):,}")
        ms = run_ssf_model(
            dtr[ALL_MODEL_COLS].to_numpy(dtype=np.float32),
            dtr["Label"].to_numpy(dtype=np.int32),
            dev[ALL_MODEL_COLS].to_numpy(dtype=np.float32),
            dev["Label"].to_numpy(dtype=np.int32),
            unsm,
            epochs=args.epochs,
            batch_size=256,
            lr=1e-3,
        )
        ms.update({"preproc": "Our_Causal42_RobustScaler", "regime": regime, "model": "SSF_INFOCOM25"})
        ma = run_amcl_our_preproc(dtr, dev, flow_bank, unsm, epochs=args.epochs, batch_size=256, lr=1e-3, seed=args.seed)
        ma.update({"preproc": "Our_Causal42_RobustScaler", "regime": regime, "model": "AMCL_SetProto"})
        rows.extend([ms, ma])

    for r in rows:
        with mlflow.start_run(run_name=f"{r['model']}_{r['preproc']}_{r['regime']}_seed{args.seed}"):
            mlflow.set_tag("stage", "ssf_2x2_comparison")
            mlflow.log_params({"model": r["model"], "preproc": r["preproc"], "regime": r["regime"], "epochs": args.epochs})
            log_dict_metrics(r)

    df_out = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / f"ssf_vs_amcl_2x2_seed{args.seed}.csv"
    df_out.to_csv(out_csv, index=False)
    cols_show = ["preproc", "regime", "model", "params", "pr_auc", "recall_fpr_1.0pct", "binary_f1", "known_acc", "unseen_tpr"]
    print("\nSSF (INFOCOM 2025) vs AMCL-SetProto 2x2 Comparison:\n", df_out[cols_show].to_string(index=False))
    log_artifact_if_exists(out_csv, "results")


if __name__ == "__main__":
    main()
