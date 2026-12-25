import argparse
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

PHASE2_DIR = Path(__file__).resolve().parents[1]
if str(PHASE2_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR.parent))

from phase2.baselines.run_helios_vs_amcl_same_preproc import (
    helios_minmax_fit_transform,
    run_helios_same_preproc,
)
from phase2.config import (
    ALL_MODEL_COLS,
    K_NEIGHBORS,
    LOSS_CFG,
    MEMORY_CFG,
    MODEL_CFG,
    PARQUET_DIR,
    RESULTS_DIR,
)
from phase2.data_utils import SetProtoDataset, compute_nids_metrics, recall_at_fpr, set_seed
from phase2.losses import CORALLoss, FocalLoss, SupConLoss, gate_diversity_loss
from phase2.memory.dual_bank import DualBankMemory
from phase2.mlflow_utils import init_mlflow, log_artifact_if_exists, log_dict_metrics
from phase2.models.amcl_setproto import AMCLSetProto


def sample_2_8_df(df: pd.DataFrame, max_per_class: int = 2_500, seed: int = 2024) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2:8 few-shot split preserving DataFrame columns (causal context + neighbor indices)."""
    parts = []
    for _, grp in df.groupby("family_id", sort=False):
        if len(grp) > max_per_class:
            grp = grp.sample(n=max_per_class, random_state=seed)
        parts.append(grp)
    pool = pd.concat(parts, ignore_index=True)
    idx = np.arange(len(pool))
    tr_idx, te_idx = train_test_split(idx, test_size=0.80, stratify=pool["family_id"].to_numpy(), random_state=seed)
    return pool.iloc[tr_idx].reset_index(drop=True), pool.iloc[te_idx].reset_index(drop=True)


def run_amcl_our_preproc(
    df_tr: pd.DataFrame,
    df_eval: pd.DataFrame,
    flow_bank: np.ndarray,
    unseen_mask: np.ndarray,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 0.001,
    seed: int = 42,
) -> dict:
    """Run full AMCL-SetProto (32 flow + 10 causal ctx + K=16 neighbor set) with same Helios training config."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AMCLSetProto(**MODEL_CFG).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    focal_fn = FocalLoss(gamma=LOSS_CFG["focal_gamma"], alpha=LOSS_CFG["focal_alpha"])
    supcon_fn = SupConLoss(temperature=LOSS_CFG["supcon_temp"])
    coral_fn = CORALLoss()

    tr_ds = SetProtoDataset(df_tr, flow_bank)
    ev_ds = SetProtoDataset(df_eval, flow_bank)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    tr_eval_loader = DataLoader(tr_ds, batch_size=2048, shuffle=False)
    ev_loader = DataLoader(ev_ds, batch_size=2048, shuffle=False)

    for _ in range(epochs):
        model.train()
        for x_flow, x_ctx, s_t, pad_mask, y_bin, y_fam, dom_id in tr_loader:
            x_flow, x_ctx, s_t, pad_mask = x_flow.to(device), x_ctx.to(device), s_t.to(device), pad_mask.to(device)
            y_bin, y_fam, dom_id = y_bin.to(device), y_fam.to(device), dom_id.to(device)

            opt.zero_grad()
            out = model(x_flow, x_ctx, s_t, pad_mask)
            loss = (
                focal_fn(out["logits"], y_bin)
                + LOSS_CFG["w_supcon"] * supcon_fn(out["z"], y_fam)
                + LOSS_CFG["w_gate_reg"] * gate_diversity_loss(out["alpha"])
            )
            ben_m = y_bin == 0
            if ben_m.sum() >= 8:
                loss = loss + LOSS_CFG["w_coral"] * coral_fn(out["z"][ben_m], dom_id[ben_m])
            loss.backward()
            opt.step()

    model.eval()
    z_tr_l = []
    with torch.no_grad():
        for x_flow, x_ctx, s_t, pad_mask, _, _, _ in tr_eval_loader:
            out = model(x_flow.to(device), x_ctx.to(device), s_t.to(device), pad_mask.to(device))
            z_tr_l.append(out["z"].cpu().numpy())
    z_tr = np.vstack(z_tr_l)
    y_bin_tr = df_tr["Label"].to_numpy(dtype=np.int32)
    y_fam_tr = df_tr["family"].to_numpy()

    bank = DualBankMemory(**MEMORY_CFG, random_state=seed)
    bank.fit_benign(z_tr[y_bin_tr == 0])
    if (y_bin_tr == 1).any():
        bank.fit_attack(z_tr[y_bin_tr == 1], y_fam_tr[y_bin_tr == 1])

    z_ev_l, p_ev_l, a_ev_l = [], [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for x_flow, x_ctx, s_t, pad_mask, _, _, _ in ev_loader:
            out = model(x_flow.to(device), x_ctx.to(device), s_t.to(device), pad_mask.to(device))
            z_ev_l.append(out["z"].cpu().numpy())
            p_ev_l.append(out["p_sup"].cpu().numpy())
            a_ev_l.append(out["alpha"].cpu().numpy())
    lat_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(df_eval), 1)

    z_ev = np.vstack(z_ev_l)
    p_ev = np.concatenate(p_ev_l)
    mean_alpha = np.vstack(a_ev_l).mean(axis=0)
    scores = bank.score(z_ev, p_ev, benign_only=False)
    y_bin_ev = df_eval["Label"].to_numpy(dtype=np.int32)

    _, thr = recall_at_fpr(y_bin_ev, scores, 0.010)
    met = compute_nids_metrics(y_bin_ev, scores, threshold=thr)

    s_b = (z_ev @ bank.m_benign.T).max(axis=1)
    unseen_tpr = float((s_b[unseen_mask] < bank.tau_b).mean()) if unseen_mask.any() else 0.0
    known_mask = ~unseen_mask
    known_acc = float(((scores[known_mask] >= thr).astype(int) == y_bin_ev[known_mask]).mean()) if known_mask.any() else 0.0

    met.update(
        {
            "known_acc": round(known_acc, 5),
            "known_macro_f1": met["macro_f1"],
            "unseen_tpr": round(unseen_tpr, 5),
            "latency_ms_per_flow": round(lat_ms, 6),
            "params": n_params,
            "alpha_flow": round(float(mean_alpha[0]), 4),
            "alpha_set": round(float(mean_alpha[1]), 4),
            "alpha_ctx": round(float(mean_alpha[2]), 4),
        }
    )
    return met


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Helios vs AMCL-SetProto on our causal preprocessing.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--max_per_class", type=int, default=2_500)
    args = parser.parse_args()

    set_seed(args.seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    nb_cols = [f"nb_idx_{k}" for k in range(K_NEIGHBORS)]
    dt_cols = [f"nb_dt_{k}" for k in range(K_NEIGHBORS)]
    keep_cols = ["dataset", "dataset_id", "Label", "family", "family_id", "z1_mask", "z3_mask"] + ALL_MODEL_COLS + nb_cols + dt_cols

    df_tr = pd.read_parquet(PARQUET_DIR / "train.parquet", columns=keep_cols)
    df_va = pd.read_parquet(PARQUET_DIR / "val.parquet", columns=keep_cols)
    flow_bank = np.load(PARQUET_DIR / "flow_bank.npy")

    rows = []
    init_mlflow()

    # Regime A: Within_CICIDS_2_8 (our causal 42 features + K=16 set)
    cic_tr = df_tr[(df_tr["dataset"] == "NF-CICIDS2018-v3") & (df_tr["z1_mask"])]
    cic_ev = df_va[df_va["dataset"] == "NF-CICIDS2018-v3"]
    df_tr_a, df_te_id = sample_2_8_df(cic_tr, args.max_per_class, seed=2024)
    df_unseen_a = cic_ev[cic_ev["z1_mask"]].reset_index(drop=True)
    df_ev_a = pd.concat([df_te_id, df_unseen_a], ignore_index=True)
    unseen_a = np.concatenate([np.zeros(len(df_te_id), dtype=bool), np.ones(len(df_unseen_a), dtype=bool)])

    # Regime B: CrossDataset_Z3_UNSW (our causal 42 features + K=16 set)
    z3_tr = df_tr[df_tr["z3_mask"]]
    df_tr_b, _ = sample_2_8_df(z3_tr, args.max_per_class, seed=2024)
    df_ev_b = df_va[df_va["z3_mask"]].reset_index(drop=True)
    unseen_b = df_ev_b["Label"].to_numpy(dtype=np.int32) == 1

    for regime, d_tr, d_ev, unsm in [
        ("Within_CICIDS_2_8", df_tr_a, df_ev_a, unseen_a),
        ("CrossDataset_Z3_UNSW", df_tr_b, df_ev_b, unseen_b),
    ]:
        print(f"\n=== Our Preprocessing | Regime: {regime} (Train={len(d_tr):,}, Eval={len(d_ev):,}) ===")
        # Helios on our 42 causal features (Min-Max mapped to [0,1] for Helios Prototype compatibility)
        xtr_h, [xev_h], _, _ = helios_minmax_fit_transform(
            d_tr[ALL_MODEL_COLS].to_numpy(dtype=np.float32),
            [d_ev[ALL_MODEL_COLS].to_numpy(dtype=np.float32)],
        )
        mh = run_helios_same_preproc(
            xtr_h,
            d_tr["family_id"].to_numpy(dtype=np.int64),
            xev_h,
            d_ev["family_id"].to_numpy(dtype=np.int64),
            d_ev["Label"].to_numpy(dtype=np.int32),
            unsm,
            args.epochs,
            args.batch_size,
            args.lr,
        )
        mh.update({"model": "Helios_OurPreproc42", "regime": regime})
        rows.append(mh)

        # Full AMCL-SetProto on our 42 causal features + K=16 neighbor set
        ma = run_amcl_our_preproc(d_tr, d_ev, flow_bank, unsm, args.epochs, args.batch_size, args.lr, args.seed)
        ma.update({"model": "AMCL_SetProto_OurPreproc42", "regime": regime})
        rows.append(ma)

        for r in (mh, ma):
            with mlflow.start_run(run_name=f"{r['model']}_{regime}_seed{args.seed}"):
                mlflow.set_tag("stage", "our_preproc_controlled_comparison")
                mlflow.log_params({"model": r["model"], "regime": regime, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr})
                log_dict_metrics(r)

    df_out = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / f"helios_vs_amcl_our_preproc_seed{args.seed}.csv"
    df_out.to_csv(out_csv, index=False)
    cols_show = ["regime", "model", "params", "pr_auc", "recall_fpr_1.0pct", "binary_f1", "known_acc", "unseen_tpr", "latency_ms_per_flow"]
    print("\nControlled Comparison (Our Causal 42-Feature Preprocessing):\n", df_out[cols_show].to_string(index=False))
    log_artifact_if_exists(out_csv, "results")


if __name__ == "__main__":
    main()
