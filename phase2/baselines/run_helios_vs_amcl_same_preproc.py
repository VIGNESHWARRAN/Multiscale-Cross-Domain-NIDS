import argparse
import sys
import time
import types
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

PHASE2_DIR = Path(__file__).resolve().parents[1]
EXTERNAL_DIR = Path(__file__).resolve().parent / "external"
if str(PHASE2_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR.parent))

from phase2.baselines.run_feature_smote_ablations import RAW_49_COLS, load_or_build_raw49_splits
from phase2.config import RESULTS_DIR
from phase2.data_utils import compute_nids_metrics, recall_at_fpr, set_seed
from phase2.losses import CORALLoss, FocalLoss, SupConLoss, gate_diversity_loss
from phase2.memory.dual_bank import DualBankMemory
from phase2.mlflow_utils import init_mlflow, log_artifact_if_exists, log_dict_metrics
from phase2.models.amcl_setproto import AMCLSetProto


def helios_minmax_fit_transform(x_tr: np.ndarray, x_tests: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    """Exact Min-Max scaling from sznnzs/Helios/utils/get_dataset.py."""
    f_max = np.max(x_tr, axis=0)
    f_min = np.min(x_tr, axis=0)
    const_idx = (f_max - f_min) == 0
    f_min[const_idx] = 0.0
    f_max[const_idx] = 1.0
    denom = f_max - f_min
    x_tr_s = ((x_tr - f_min) / denom).astype(np.float32)
    x_tests_s = [((xt - f_min) / denom).astype(np.float32) for xt in x_tests]
    return x_tr_s, x_tests_s, f_min, f_max


def build_helios_pool(
    df_raw: pd.DataFrame,
    max_per_class: int = 2_500,
    seed: int = 2024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Replicate Helios get_dataset.py:
      - Sample up to `max_per_class` per canonical family
      - 2:8 train/test split (test_size=0.80, random_state=2024)
    """
    parts = []
    for _, grp in df_raw.groupby("family_id", sort=False):
        if len(grp) > max_per_class:
            grp = grp.sample(n=max_per_class, random_state=seed)
        parts.append(grp)
    pool = pd.concat(parts, ignore_index=True)

    x_all = pool[RAW_49_COLS].to_numpy(dtype=np.float32)
    y_fam = pool["family_id"].to_numpy(dtype=np.int64)
    y_bin = pool["Label"].to_numpy(dtype=np.int32)
    dom_id = pool["dataset_id"].to_numpy(dtype=np.int64)

    idx = np.arange(len(pool))
    tr_idx, te_idx = train_test_split(idx, test_size=0.80, stratify=y_fam, random_state=seed)
    return (
        x_all[tr_idx], y_fam[tr_idx], y_bin[tr_idx], dom_id[tr_idx],
        x_all[te_idx], y_fam[te_idx], y_bin[te_idx], dom_id[te_idx],
    )


def helios_boundary_calibration_eval(
    model,
    x_tr_norm: np.ndarray,
    y_tr_c: np.ndarray,
    x_eval_norm: np.ndarray,
    y_eval_c: np.ndarray,
    unseen_mask: np.ndarray,
) -> dict:
    """
    Exact Boundary Calibration from Helios Section 4.2 (Eq. 3 & 4):
      Threshold(P_ij) = mean distance of training samples accepted by P_ij.
      At test time, if min distance to all prototypes > Threshold(best_P) -> Unknown.
    """
    def _proto_min_dists(x_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Returns (min_dist_overall, best_class, best_proto_idx)
        n = len(x_in)
        best_dist = np.full(n, np.inf, dtype=np.float32)
        best_cls = np.zeros(n, dtype=np.int64)
        best_pid = np.zeros(n, dtype=np.int64)

        with torch.no_grad():
            for i in range(0, n, 1024):
                xb = torch.from_numpy(x_in[i : i + 1024])
                if torch.cuda.is_available():
                    xb = xb.cuda()
                xb_v = xb.view(xb.shape[0], 1, model.feature_num)
                for c_idx in range(model.num_classes):
                    if model.class_prototype[c_idx].shape[1] == 0:
                        continue
                    d_mat = torch.abs(xb_v - model.class_prototype[c_idx]) * torch.abs(model.class_transform[c_idx])
                    d_inf = d_mat.max(dim=2)[0]  # [b, n_proto]
                    c_min_d, c_min_p = d_inf.min(dim=1)
                    c_min_d_np = c_min_d.cpu().numpy()
                    c_min_p_np = c_min_p.cpu().numpy()
                    upd = c_min_d_np < best_dist[i : i + 1024]
                    best_dist[i : i + 1024][upd] = c_min_d_np[upd]
                    best_cls[i : i + 1024][upd] = c_idx
                    best_pid[i : i + 1024][upd] = c_min_p_np[upd]
        return best_dist, best_cls, best_pid

    tr_d, tr_c, tr_p = _proto_min_dists(x_tr_norm)
    thresh_map: dict[tuple[int, int], float] = {}
    for c_idx in range(model.num_classes):
        n_p = model.class_prototype[c_idx].shape[1]
        for p_idx in range(n_p):
            m = (tr_c == c_idx) & (tr_p == p_idx) & (y_tr_c == c_idx)
            thresh_map[(c_idx, p_idx)] = float(tr_d[m].mean()) if m.any() else float(tr_d[tr_c == c_idx].mean() if (tr_c == c_idx).any() else 1.0)

    ev_d, ev_c, ev_p = _proto_min_dists(x_eval_norm)
    ev_thr = np.array([thresh_map.get((int(c), int(p)), 1.0) for c, p in zip(ev_c, ev_p)], dtype=np.float32)
    is_unk = ev_d > ev_thr

    known_mask = (~unseen_mask) & (y_eval_c >= 0)
    known_acc = float((~is_unk[known_mask] & (ev_c[known_mask] == y_eval_c[known_mask])).mean()) if known_mask.any() else 0.0
    known_f1 = float(f1_score(y_eval_c[known_mask], np.where(is_unk[known_mask], -1, ev_c[known_mask]), average="macro", zero_division=0)) if known_mask.any() else 0.0
    unseen_tpr = float(is_unk[unseen_mask].mean()) if unseen_mask.any() else 0.0
    return {"known_acc": round(known_acc, 5), "known_macro_f1": round(known_f1, 5), "unseen_tpr": round(unseen_tpr, 5)}


def run_helios_same_preproc(
    x_tr: np.ndarray,
    y_fam_tr: np.ndarray,
    x_eval: np.ndarray,
    y_fam_eval: np.ndarray,
    y_bin_eval: np.ndarray,
    unseen_mask: np.ndarray,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 0.001,
) -> dict:
    seen_fams = sorted(np.unique(y_fam_tr).tolist())
    fam_remap = {f: idx for idx, f in enumerate(seen_fams)}
    y_tr_c = np.array([fam_remap[int(f)] for f in y_fam_tr], dtype=np.int64)
    y_ev_c = np.array([fam_remap.get(int(f), -1) for f in y_fam_eval], dtype=np.int64)
    num_classes = len(seen_fams)

    orig_cuda = torch.Tensor.cuda
    if not torch.cuda.is_available():
        torch.Tensor.cuda = lambda self, *a, **kw: self  # type: ignore[method-assign]

    helios_dir = EXTERNAL_DIR / "helios"
    sys.path.insert(0, str(helios_dir))
    try:
        from utils.proto import Prototype, init_model  # type: ignore

        f_min = np.zeros(x_tr.shape[1], dtype=np.float32)
        f_max = np.ones(x_tr.shape[1], dtype=np.float32)
        args = types.SimpleNamespace(init_type="DBSCAN", dbscan_eps=0.1, min_samples=2, max_proto_num=2000)
        model = Prototype(num_classes, x_tr.shape[1], [2000] * num_classes, 0.1, "l_n", "abs_trans")
        if torch.cuda.is_available():
            model = model.cuda()
        model = init_model(model, args, "DBSCAN", 0.1, 2, x_tr, y_tr_c, f_min, f_max)

        params = [p for p in (list(model.class_prototype) + list(model.class_transform)) if p.numel() > 0]
        opt = torch.optim.Adam(params, lr=lr)
        loss_fn = nn.CrossEntropyLoss()

        for _ in range(epochs):
            perm = np.random.permutation(len(x_tr))
            for i in range(0, len(x_tr), batch_size):
                idx = perm[i : i + batch_size]
                xb = torch.from_numpy(x_tr[idx])
                yb = torch.from_numpy(y_tr_c[idx]).long()
                if torch.cuda.is_available():
                    xb, yb = xb.cuda(), yb.cuda()
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()

        t0 = time.perf_counter()
        probs_l = []
        with torch.no_grad():
            for i in range(0, len(x_eval), 2048):
                xb = torch.from_numpy(x_eval[i : i + 2048])
                if torch.cuda.is_available():
                    xb = xb.cuda()
                probs_l.append(torch.softmax(model(xb), dim=1).cpu().numpy())
        lat_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(x_eval), 1)
        probs = np.vstack(probs_l)

        ben_idx = fam_remap.get(0, 0)
        bin_scores = 1.0 - probs[:, ben_idx]
        _, thr = recall_at_fpr(y_bin_eval, bin_scores, 0.010)
        met = compute_nids_metrics(y_bin_eval, bin_scores, threshold=thr)

        bc = helios_boundary_calibration_eval(model, x_tr, y_tr_c, x_eval, y_ev_c, unseen_mask)
        met.update(bc)
        met["latency_ms_per_flow"] = round(lat_ms, 6)
        met["params"] = sum(p.numel() for p in params)
        return met
    finally:
        if not torch.cuda.is_available():
            torch.Tensor.cuda = orig_cuda  # type: ignore[method-assign]
        if str(helios_dir) in sys.path:
            sys.path.remove(str(helios_dir))


def run_amcl_same_preproc(
    x_tr: np.ndarray,
    y_fam_tr: np.ndarray,
    y_bin_tr: np.ndarray,
    dom_tr: np.ndarray,
    x_eval: np.ndarray,
    y_fam_eval: np.ndarray,
    y_bin_eval: np.ndarray,
    unseen_mask: np.ndarray,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 0.001,
    seed: int = 42,
) -> dict:
    """
    Run AMCL-SetProto on the EXACT SAME Helios Min-Max 49-feature tensors
    and exact same (epochs=50, lr=0.001, batch_size=256) config to isolate architectural gain.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AMCLSetProto(flow_in_dim=x_tr.shape[1], set_in_dim=x_tr.shape[1] + 1, ctx_in_dim=1).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    focal_fn = FocalLoss(gamma=2.0, alpha=0.25)
    supcon_fn = SupConLoss(temperature=0.10)
    coral_fn = CORALLoss()

    ds_tr = TensorDataset(
        torch.from_numpy(x_tr),
        torch.from_numpy(y_bin_tr.astype(np.float32)),
        torch.from_numpy(y_fam_tr.astype(np.int64)),
        torch.from_numpy(dom_tr.astype(np.int64)),
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)

    # Empty set/context placeholders since Helios preprocessing provides single-flow 49-dim vectors
    for _ in range(epochs):
        model.train()
        for xb, yb, yf, yd in dl_tr:
            xb, yb, yf, yd = xb.to(device), yb.to(device), yf.to(device), yd.to(device)
            b = xb.shape[0]
            c_zero = torch.zeros(b, 1, device=device)
            s_zero = torch.zeros(b, 1, x_tr.shape[1] + 1, device=device)
            mask_true = torch.ones(b, 1, dtype=torch.bool, device=device)

            opt.zero_grad()
            out = model(xb, c_zero, s_zero, mask_true)
            loss = focal_fn(out["logits"], yb) + 0.30 * supcon_fn(out["z"], yf) + 0.01 * gate_diversity_loss(out["alpha"])
            ben_m = yb == 0
            if ben_m.sum() >= 8:
                loss = loss + 0.10 * coral_fn(out["z"][ben_m], yd[ben_m])
            loss.backward()
            opt.step()

    # Fit DualBankMemory on Train embeddings
    model.eval()
    with torch.no_grad():
        tr_dl_eval = DataLoader(TensorDataset(torch.from_numpy(x_tr)), batch_size=2048, shuffle=False)
        z_tr_l = []
        for (xb,) in tr_dl_eval:
            xb = xb.to(device)
            b = xb.shape[0]
            out = model(xb, torch.zeros(b, 1, device=device), torch.zeros(b, 1, x_tr.shape[1] + 1, device=device), torch.ones(b, 1, dtype=torch.bool, device=device))
            z_tr_l.append(out["z"].cpu().numpy())
        z_tr = np.vstack(z_tr_l)

    bank = DualBankMemory(k_benign=20, k_attack=16, random_state=seed)
    bank.fit_benign(z_tr[y_bin_tr == 0])
    if (y_bin_tr == 1).any():
        bank.fit_attack(z_tr[y_bin_tr == 1], y_fam_tr[y_bin_tr == 1].astype(str))

    # Score Eval
    t0 = time.perf_counter()
    z_ev_l, p_ev_l = [], []
    ev_dl = DataLoader(TensorDataset(torch.from_numpy(x_eval)), batch_size=2048, shuffle=False)
    with torch.no_grad():
        for (xb,) in ev_dl:
            xb = xb.to(device)
            b = xb.shape[0]
            out = model(xb, torch.zeros(b, 1, device=device), torch.zeros(b, 1, x_tr.shape[1] + 1, device=device), torch.ones(b, 1, dtype=torch.bool, device=device))
            z_ev_l.append(out["z"].cpu().numpy())
            p_ev_l.append(out["p_sup"].cpu().numpy())
    lat_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(x_eval), 1)

    z_ev = np.vstack(z_ev_l)
    p_ev = np.concatenate(p_ev_l)
    scores = bank.score(z_ev, p_ev, benign_only=False)

    _, thr = recall_at_fpr(y_bin_eval, scores, 0.010)
    met = compute_nids_metrics(y_bin_eval, scores, threshold=thr)

    # Prototype-based unseen TPR using Benign similarity threshold tau_B
    s_b = (z_ev @ bank.m_benign.T).max(axis=1)
    unseen_tpr = float((s_b[unseen_mask] < bank.tau_b).mean()) if unseen_mask.any() else 0.0
    known_mask = ~unseen_mask
    known_acc = float(((scores[known_mask] >= thr).astype(int) == y_bin_eval[known_mask]).mean()) if known_mask.any() else 0.0

    met.update(
        {
            "known_acc": round(known_acc, 5),
            "known_macro_f1": met["macro_f1"],
            "unseen_tpr": round(unseen_tpr, 5),
            "latency_ms_per_flow": round(lat_ms, 6),
            "params": n_params,
        }
    )
    return met


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled Helios vs AMCL-SetProto comparison under identical Helios preprocessing.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--max_per_class", type=int, default=2_500)
    args = parser.parse_args()

    set_seed(args.seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df_tr_49, df_va_49 = load_or_build_raw49_splits(seed=args.seed)

    # Add integer dataset_id and family_id
    ds_map = {"NF-CICIDS2018-v3": 0, "NF-UNSW-NB15-v3": 1, "NF-BoT-IoT-v3": 2}
    from phase2.config import FAMILY_TO_ID
    for d in (df_tr_49, df_va_49):
        d["dataset_id"] = d["dataset"].map(ds_map).astype(np.int64)
        d["family_id"] = d["family"].map(FAMILY_TO_ID).astype(np.int64)

    rows = []
    init_mlflow()

    # Regime A: Within-Domain CICIDS2018 (Helios paper style, Z1 classes held out as unseen)
    cic_tr = df_tr_49[(df_tr_49["dataset"] == "NF-CICIDS2018-v3") & (df_tr_49["z1_mask"])]
    cic_ev = df_va_49[df_va_49["dataset"] == "NF-CICIDS2018-v3"]
    x_tr, yf_tr, yb_tr, dm_tr, x_te_id, yf_te_id, yb_te_id, _ = build_helios_pool(cic_tr, args.max_per_class, seed=2024)
    x_unseen = cic_ev[cic_ev["z1_mask"]][RAW_49_COLS].to_numpy(dtype=np.float32)
    yf_unseen = cic_ev[cic_ev["z1_mask"]]["family_id"].to_numpy(dtype=np.int64)
    yb_unseen = cic_ev[cic_ev["z1_mask"]]["Label"].to_numpy(dtype=np.int32)

    x_ev_a = np.vstack([x_te_id, x_unseen])
    yf_ev_a = np.concatenate([yf_te_id, yf_unseen])
    yb_ev_a = np.concatenate([yb_te_id, yb_unseen])
    unseen_a = np.concatenate([np.zeros(len(x_te_id), dtype=bool), np.ones(len(x_unseen), dtype=bool)])
    x_tr_s, [x_ev_a_s], _, _ = helios_minmax_fit_transform(x_tr, [x_ev_a])

    # Regime B: Cross-Dataset Z3 (Train on CICIDS+BoT-IoT, Blind Test on UNSW-NB15)
    z3_tr = df_tr_49[df_tr_49["z3_mask"]]
    z3_ev = df_va_49[df_va_49["z3_mask"]]
    x_tr_z3, yf_tr_z3, yb_tr_z3, dm_tr_z3, _, _, _, _ = build_helios_pool(z3_tr, args.max_per_class, seed=2024)
    x_ev_b = z3_ev[RAW_49_COLS].to_numpy(dtype=np.float32)
    yf_ev_b = z3_ev["family_id"].to_numpy(dtype=np.int64)
    yb_ev_b = z3_ev["Label"].to_numpy(dtype=np.int32)
    unseen_b = yb_ev_b == 1  # All UNSW attacks treated as unseen cross-domain targets
    x_tr_z3_s, [x_ev_b_s], _, _ = helios_minmax_fit_transform(x_tr_z3, [x_ev_b])

    for regime, xtr_s, yftr, ybtr, dmtr, xev_s, yfev, ybev, unsm in [
        ("Within_CICIDS_2_8", x_tr_s, yf_tr, yb_tr, dm_tr, x_ev_a_s, yf_ev_a, yb_ev_a, unseen_a),
        ("CrossDataset_Z3_UNSW", x_tr_z3_s, yf_tr_z3, yb_tr_z3, dm_tr_z3, x_ev_b_s, yf_ev_b, yb_ev_b, unseen_b),
    ]:
        print(f"\n=== Regime: {regime} (Train={len(xtr_s):,}, Eval={len(xev_s):,}) ===")
        mh = run_helios_same_preproc(xtr_s, yftr, xev_s, yfev, ybev, unsm, args.epochs, args.batch_size, args.lr)
        mh.update({"model": "Helios_Original", "regime": regime})
        rows.append(mh)

        ma = run_amcl_same_preproc(xtr_s, yftr, ybtr, dmtr, xev_s, yfev, ybev, unsm, args.epochs, args.batch_size, args.lr, args.seed)
        ma.update({"model": "AMCL_SetProto_SamePreproc", "regime": regime})
        rows.append(ma)

        for r in (mh, ma):
            with mlflow.start_run(run_name=f"{r['model']}_{regime}_seed{args.seed}"):
                mlflow.set_tag("stage", "helios_controlled_comparison")
                mlflow.log_params({"model": r["model"], "regime": regime, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr})
                log_dict_metrics(r)

    df_out = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / f"helios_vs_amcl_same_preproc_seed{args.seed}.csv"
    df_out.to_csv(out_csv, index=False)
    cols_show = ["regime", "model", "params", "pr_auc", "recall_fpr_1.0pct", "binary_f1", "known_acc", "unseen_tpr", "latency_ms_per_flow"]
    print("\nControlled Comparison (Identical Helios Preprocessing & Config):\n", df_out[cols_show].to_string(index=False))
    log_artifact_if_exists(out_csv, "results")


if __name__ == "__main__":
    main()
