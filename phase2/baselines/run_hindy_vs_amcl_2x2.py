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
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

PHASE2_DIR = Path(__file__).resolve().parents[1]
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


def hindy_preprocess(
    x_tr: np.ndarray,
    y_bin_tr: np.ndarray,
    x_eval: np.ndarray,
    corr_thresh: float = 0.9,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """
    Exact preprocessing from hindy_2020/main.py:
      1. Compute correlation matrix on Benign Train rows; drop columns with |corr| > 0.9
      2. Fit StandardScaler strictly on Benign Train rows
      3. Transform Train and Eval
    """
    x_ben = x_tr[y_bin_tr == 0]
    assert (y_bin_tr[y_bin_tr == 0] == 0).all()

    df_ben = pd.DataFrame(x_ben)
    corr = df_ben.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > corr_thresh)]
    keep_idx = [i for i in range(x_tr.shape[1]) if i not in set(to_drop)]

    scaler = StandardScaler()
    scaler.fit(x_ben[:, keep_idx])
    x_tr_s = np.clip(scaler.transform(x_tr[:, keep_idx]), -20.0, 20.0).astype(np.float32)
    x_ev_s = np.clip(scaler.transform(x_eval[:, keep_idx]), -20.0, 20.0).astype(np.float32)
    return x_tr_s, x_ev_s, keep_idx


class HindyRepoAE(nn.Module):
    """Exact default architecture from hindy_2020/main.py + autoencoder.py: U15,U9,U15 + linear out."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 15),
            nn.Linear(15, 9),
            nn.Linear(9, 15),
            nn.Linear(15, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_hindy_model(
    x_tr: np.ndarray,
    y_bin_tr: np.ndarray,
    x_eval: np.ndarray,
    y_bin_eval: np.ndarray,
    unseen_mask: np.ndarray,
    epochs: int = 50,
    batch_size: int = 1024,
) -> dict:
    """Train Hindy AE strictly on Benign Train (Adadelta, MSE, L2=1e-4) and evaluate."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_ben = x_tr[y_bin_tr == 0]
    assert (y_bin_tr[y_bin_tr == 0] == 0).all()

    model = HindyRepoAE(in_dim=x_tr.shape[1]).to(device)
    opt = torch.optim.Adadelta(model.parameters(), lr=1.0, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_ben)), batch_size=batch_size, shuffle=True)

    for _ in range(epochs):
        model.train()
        for (xb,) in loader:
            xb = xb.to(device)
            opt.zero_grad()
            loss = F.mse_loss(model(xb), xb)
            loss.backward()
            opt.step()

    model.eval()
    dl_ev = DataLoader(TensorDataset(torch.from_numpy(x_eval)), batch_size=2048, shuffle=False)
    scores_l = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for (xb,) in dl_ev:
            xb = xb.to(device)
            mse = ((xb - model(xb)) ** 2).mean(dim=1)
            scores_l.append(mse.cpu().numpy())
    lat_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(x_eval), 1)
    scores = np.concatenate(scores_l)

    _, thr = recall_at_fpr(y_bin_eval, scores, 0.010)
    met = compute_nids_metrics(y_bin_eval, scores, threshold=thr, unseen_mask=unseen_mask)
    known_mask = ~unseen_mask
    known_acc = float(((scores[known_mask] >= thr).astype(int) == y_bin_eval[known_mask]).mean()) if known_mask.any() else 0.0
    unseen_tpr = float((scores[unseen_mask] >= thr).mean()) if unseen_mask.any() else 0.0
    met.update(
        {
            "known_acc": round(known_acc, 5),
            "unseen_tpr": round(unseen_tpr, 5),
            "latency_ms_per_flow": round(lat_ms, 6),
            "params": sum(p.numel() for p in model.parameters()),
        }
    )
    return met


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled 2x2: Hindy (2020) vs AMCL-SetProto.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--max_per_class", type=int, default=2_500)
    args = parser.parse_args()

    set_seed(args.seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    init_mlflow()

    rows = []

    # -----------------------------------------------------------------------
    # Part A: Hindy's Own Preprocessing (Raw 49 -> drop corr>0.9 -> Benign StandardScaler)
    # -----------------------------------------------------------------------
    df_tr_49, df_va_49 = load_or_build_raw49_splits(seed=args.seed)
    ds_map = {"NF-CICIDS2018-v3": 0, "NF-UNSW-NB15-v3": 1, "NF-BoT-IoT-v3": 2}
    for d in (df_tr_49, df_va_49):
        d["dataset_id"] = d["dataset"].map(ds_map).astype(np.int64)
        d["family_id"] = d["family"].map(FAMILY_TO_ID).astype(np.int64)

    cic_tr = df_tr_49[(df_tr_49["dataset"] == "NF-CICIDS2018-v3") & (df_tr_49["z1_mask"])]
    cic_ev = df_va_49[df_va_49["dataset"] == "NF-CICIDS2018-v3"]
    x_tr_a, yf_tr_a, yb_tr_a, dm_tr_a, x_te_id, yf_te_id, yb_te_id, _ = build_helios_pool(cic_tr, args.max_per_class, seed=2024)
    x_un_a = cic_ev[cic_ev["z1_mask"]][RAW_49_COLS].to_numpy(dtype=np.float32)
    yf_un_a = cic_ev[cic_ev["z1_mask"]]["family_id"].to_numpy(dtype=np.int64)
    yb_un_a = cic_ev[cic_ev["z1_mask"]]["Label"].to_numpy(dtype=np.int32)
    x_ev_a = np.vstack([x_te_id, x_un_a])
    yf_ev_a = np.concatenate([yf_te_id, yf_un_a])
    yb_ev_a = np.concatenate([yb_te_id, yb_un_a])
    unseen_a = np.concatenate([np.zeros(len(x_te_id), dtype=bool), np.ones(len(x_un_a), dtype=bool)])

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
        xtr_h, xev_h, kept = hindy_preprocess(xtr, ybtr, xev, corr_thresh=0.9)
        print(f"\n[Hindy Preproc | {regime}] Kept {len(kept)}/49 uncorrelated cols | Train={len(xtr_h):,}, Eval={len(xev_h):,}")
        mh = run_hindy_model(xtr_h, ybtr, xev_h, ybev, unsm, epochs=args.epochs, batch_size=1024)
        mh.update({"preproc": "Hindy_Corr0.9_StdScaler", "regime": regime, "model": "Hindy2020_AE"})
        ma = run_amcl_same_preproc(xtr_h, yftr, ybtr, dmtr, xev_h, yfev, ybev, unsm, epochs=args.epochs, batch_size=256, lr=0.001, seed=args.seed)
        ma.update({"preproc": "Hindy_Corr0.9_StdScaler", "regime": regime, "model": "AMCL_SetProto"})
        rows.extend([mh, ma])

    del df_tr_49, df_va_49

    # -----------------------------------------------------------------------
    # Part B: Our Preprocessing (Causal 42 + log1p + Pooled RobustScaler + K=16 Set)
    # -----------------------------------------------------------------------
    nb_cols = [f"nb_idx_{k}" for k in range(K_NEIGHBORS)]
    dt_cols = [f"nb_dt_{k}" for k in range(K_NEIGHBORS)]
    keep_cols = ["dataset", "dataset_id", "Label", "family", "family_id", "z1_mask", "z3_mask"] + ALL_MODEL_COLS + nb_cols + dt_cols

    df_tr = pd.read_parquet(PARQUET_DIR / "train.parquet", columns=keep_cols)
    df_va = pd.read_parquet(PARQUET_DIR / "val.parquet", columns=keep_cols)
    flow_bank = np.load(PARQUET_DIR / "flow_bank.npy")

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

    for regime, dtr, dev, unsm in [
        ("Within_CICIDS", d_tr_a, d_ev_a, un_o_a),
        ("CrossDataset_Z3_UNSW", d_tr_b, d_ev_b, un_o_b),
    ]:
        print(f"\n[Our Preproc | {regime}] Causal 42 cols | Train={len(dtr):,}, Eval={len(dev):,}")
        mh = run_hindy_model(
            dtr[ALL_MODEL_COLS].to_numpy(dtype=np.float32),
            dtr["Label"].to_numpy(dtype=np.int32),
            dev[ALL_MODEL_COLS].to_numpy(dtype=np.float32),
            dev["Label"].to_numpy(dtype=np.int32),
            unsm,
            epochs=args.epochs,
            batch_size=1024,
        )
        mh.update({"preproc": "Our_Causal42_RobustScaler", "regime": regime, "model": "Hindy2020_AE"})
        ma = run_amcl_our_preproc(dtr, dev, flow_bank, unsm, epochs=args.epochs, batch_size=256, lr=0.001, seed=args.seed)
        ma.update({"preproc": "Our_Causal42_RobustScaler", "regime": regime, "model": "AMCL_SetProto"})
        rows.extend([mh, ma])

    for r in rows:
        with mlflow.start_run(run_name=f"{r['model']}_{r['preproc']}_{r['regime']}_seed{args.seed}"):
            mlflow.set_tag("stage", "hindy_2x2_comparison")
            mlflow.log_params({"model": r["model"], "preproc": r["preproc"], "regime": r["regime"], "epochs": args.epochs})
            log_dict_metrics(r)

    df_out = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / f"hindy_vs_amcl_2x2_seed{args.seed}.csv"
    df_out.to_csv(out_csv, index=False)
    cols_show = ["preproc", "regime", "model", "params", "pr_auc", "recall_fpr_1.0pct", "binary_f1", "known_acc", "unseen_tpr"]
    print("\nHindy (2020) vs AMCL-SetProto 2x2 Comparison:\n", df_out[cols_show].to_string(index=False))
    log_artifact_if_exists(out_csv, "results")


if __name__ == "__main__":
    main()
