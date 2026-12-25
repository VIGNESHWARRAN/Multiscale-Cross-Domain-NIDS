import argparse
import gc
import sys
import time
import types
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PHASE2_DIR = Path(__file__).resolve().parents[1]
EXTERNAL_DIR = Path(__file__).resolve().parent / "external"
if str(PHASE2_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR.parent))

from phase2.baselines.run_closr_vs_amcl_2x2 import CLOSR_RAW_COLS, closr_preprocess
from phase2.baselines.run_feature_smote_ablations import RAW_49_COLS, load_or_build_raw49_splits
from phase2.baselines.run_helios_vs_amcl_same_preproc import (
    helios_boundary_calibration_eval,
    helios_minmax_fit_transform,
)
from phase2.baselines.run_ssf_vs_amcl_2x2 import run_ssf_model, ssf_preprocess
from phase2.config import (
    ALL_MODEL_COLS,
    FAMILY_TO_ID,
    LOSS_CFG,
    MEMORY_CFG,
    PARQUET_DIR,
    RESULTS_DIR,
)
from phase2.data_utils import compute_nids_metrics, recall_at_fpr, set_seed
from phase2.losses import CORALLoss, FocalLoss, SupConLoss, gate_diversity_loss
from phase2.memory.dual_bank import DualBankMemory
from phase2.mlflow_utils import init_mlflow, log_artifact_if_exists, log_dict_metrics
from phase2.models.amcl_setproto import AMCLSetProto


def run_helios_fullscale(
    x_tr: np.ndarray,
    y_fam_tr: np.ndarray,
    x_ev: np.ndarray,
    y_fam_ev: np.ndarray,
    y_bin_ev: np.ndarray,
    unseen_mask: np.ndarray,
    epochs: int = 10,
    batch_size: int = 2048,
    lr: float = 0.001,
    dbscan_cap_per_class: int = 5_000,
    seed: int = 42,
) -> dict:
    """Full-scale GPU-ready Helios runner (subsamples only for O(N^2) DBSCAN init, trains on 100% rows)."""
    seen_fams = sorted(np.unique(y_fam_tr).tolist())
    fam_remap = {f: idx for idx, f in enumerate(seen_fams)}
    y_tr_c = np.array([fam_remap[int(f)] for f in y_fam_tr], dtype=np.int64)
    y_ev_c = np.array([fam_remap.get(int(f), -1) for f in y_fam_ev], dtype=np.int64)
    num_classes = len(seen_fams)

    rng = np.random.default_rng(seed)
    init_idx = []
    for c in range(num_classes):
        c_idx = np.flatnonzero(y_tr_c == c)
        if len(c_idx) > dbscan_cap_per_class:
            c_idx = rng.choice(c_idx, size=dbscan_cap_per_class, replace=False)
        init_idx.append(c_idx)
    init_idx_all = np.concatenate(init_idx)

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
        model = init_model(model, args, "DBSCAN", 0.1, 2, x_tr[init_idx_all], y_tr_c[init_idx_all], f_min, f_max)

        params = [p for p in (list(model.class_prototype) + list(model.class_transform)) if p.numel() > 0]
        opt = torch.optim.Adam(params, lr=lr)
        loss_fn = nn.CrossEntropyLoss()

        dl = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr_c)), batch_size=batch_size, shuffle=True)
        for ep in range(1, epochs + 1):
            tot, steps = 0.0, 0
            for xb, yb in dl:
                if torch.cuda.is_available():
                    xb, yb = xb.cuda(non_blocking=True), yb.cuda(non_blocking=True)
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
                tot += float(loss.item())
                steps += 1
            print(f"  [Helios FullScale] Epoch {ep:02d}/{epochs} | loss={tot / max(steps, 1):.4f}")

        t0 = time.perf_counter()
        probs_l = []
        ev_dl = DataLoader(TensorDataset(torch.from_numpy(x_ev)), batch_size=4096, shuffle=False)
        with torch.no_grad():
            for (xb,) in ev_dl:
                if torch.cuda.is_available():
                    xb = xb.cuda(non_blocking=True)
                probs_l.append(torch.softmax(model(xb), dim=1).cpu().numpy())
        lat_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(x_ev), 1)
        probs = np.vstack(probs_l)

        ben_idx = fam_remap.get(0, 0)
        bin_scores = 1.0 - probs[:, ben_idx]
        _, thr = recall_at_fpr(y_bin_ev, bin_scores, 0.010)
        met = compute_nids_metrics(y_bin_ev, bin_scores, threshold=thr)
        bc = helios_boundary_calibration_eval(model, x_tr[init_idx_all], y_tr_c[init_idx_all], x_ev, y_ev_c, unseen_mask)
        met.update(bc)
        met["latency_ms_per_flow"] = round(lat_ms, 6)
        met["params"] = sum(p.numel() for p in params)
        return met
    finally:
        if not torch.cuda.is_available():
            torch.Tensor.cuda = orig_cuda  # type: ignore[method-assign]
        if str(helios_dir) in sys.path:
            sys.path.remove(str(helios_dir))


def run_closr_fullscale(
    x_tr: np.ndarray,
    y_fam_tr: np.ndarray,
    x_ev: np.ndarray,
    y_bin_ev: np.ndarray,
    unseen_mask: np.ndarray,
    epochs: int = 10,
    batch_size: int = 2048,
    lr: float = 1e-3,
    use_amp: bool = True,
) -> dict:
    """Full-scale GPU-ready CLOSR runner (external/closr CLOSRMLP + CLOSRLoss)."""
    closr_dir = EXTERNAL_DIR / "closr"
    seen_fams = sorted(np.unique(y_fam_tr).tolist())
    fam_remap = {f: idx for idx, f in enumerate(seen_fams)}
    y_tr_c = np.array([fam_remap[int(f)] for f in y_fam_tr], dtype=np.int64)
    num_classes = len(seen_fams)

    sys.path.insert(0, str(closr_dir))
    try:
        from losses.closr_loss import CLOSRLoss  # type: ignore
        from model.model import CLOSRMLP  # type: ignore

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = CLOSRMLP(
            n_classes=num_classes,
            neurons=[256, 256, 256],
            d_out=64,
            d_in=x_tr.shape[1],
            dropout=0.1,
            residual=[],
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        loss_fn = CLOSRLoss(n_classes=num_classes, margin=1.0, squared=True).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

        dl = DataLoader(
            TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr_c)),
            batch_size=batch_size,
            shuffle=True,
        )
        for ep in range(1, epochs + 1):
            model.train()
            tot, steps = 0.0, 0
            for xb, yb in dl:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                    emb = model(xb)
                    loss = loss_fn(emb, yb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tot += float(loss.item())
                steps += 1
            print(f"  [CLOSR FullScale] Epoch {ep:02d}/{epochs} | loss={tot / max(steps, 1):.4f}")

        model.eval()
        # Running sum for class centroids (memory-safe on 15M rows)
        ben_cls_idx = fam_remap.get(0, 0)
        c_sum = torch.zeros(num_classes, 64)
        c_cnt = torch.zeros(num_classes)
        with torch.no_grad():
            for xb, yb in DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr_c)), batch_size=4096, shuffle=False):
                emb = model(xb.to(device, non_blocking=True)).cpu()
                for c in range(num_classes):
                    m = yb == c
                    if m.any():
                        c_sum[c] += emb[m, c, :].sum(dim=0)
                        c_cnt[c] += float(m.sum().item())
        centroids_t = torch.nn.functional.normalize(c_sum / c_cnt.clamp(min=1.0).unsqueeze(-1), p=2, dim=-1)
        ben_centroid = centroids_t[ben_cls_idx].to(device)

        scores_l = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for (xb,) in DataLoader(TensorDataset(torch.from_numpy(x_ev)), batch_size=4096, shuffle=False):
                emb = model(xb.to(device, non_blocking=True))
                sim_ben = (emb[:, ben_cls_idx, :] * ben_centroid.unsqueeze(0)).sum(dim=-1)
                scores_l.append((1.0 - sim_ben).cpu().numpy())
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
        if str(closr_dir) in sys.path:
            sys.path.remove(str(closr_dir))


def run_amcl_tensor_fullscale(
    x_tr: np.ndarray,
    y_fam_tr: np.ndarray,
    y_bin_tr: np.ndarray,
    dom_tr: np.ndarray,
    x_ev: np.ndarray,
    y_bin_ev: np.ndarray,
    unseen_mask: np.ndarray,
    epochs: int = 10,
    batch_size: int = 2048,
    lr: float = 1e-3,
    use_amp: bool = True,
    seed: int = 42,
) -> dict:
    """Full-scale GPU AMCL-SetProto on external-preprocessed single-flow tensors."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AMCLSetProto(flow_in_dim=x_tr.shape[1], set_in_dim=x_tr.shape[1] + 1, ctx_in_dim=1).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    focal_fn = FocalLoss(gamma=2.0, alpha=0.25)
    supcon_fn = SupConLoss(temperature=0.10)
    coral_fn = CORALLoss()

    dl = DataLoader(
        TensorDataset(
            torch.from_numpy(x_tr),
            torch.from_numpy(y_bin_tr.astype(np.float32)),
            torch.from_numpy(y_fam_tr.astype(np.int64)),
            torch.from_numpy(dom_tr.astype(np.int64)),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    for ep in range(1, epochs + 1):
        model.train()
        tot, steps = 0.0, 0
        for xb, yb, yf, yd in dl:
            xb, yb, yf, yd = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True), yf.to(device, non_blocking=True), yd.to(device, non_blocking=True)
            b = xb.shape[0]
            c_z = torch.zeros(b, 1, device=device)
            s_z = torch.zeros(b, 1, x_tr.shape[1] + 1, device=device)
            m_t = torch.ones(b, 1, dtype=torch.bool, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                out = model(xb, c_z, s_z, m_t)
                loss = focal_fn(out["logits"], yb) + LOSS_CFG["w_supcon"] * supcon_fn(out["z"], yf) + LOSS_CFG["w_gate_reg"] * gate_diversity_loss(out["alpha"])
                ben_m = yb == 0
                if ben_m.sum() >= 8:
                    loss = loss + LOSS_CFG["w_coral"] * coral_fn(out["z"][ben_m], yd[ben_m])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.item())
            steps += 1
        print(f"  [AMCL FullScale] Epoch {ep:02d}/{epochs} | loss={tot / max(steps, 1):.4f}")

    model.eval()
    z_tr_l = []
    for (xb,) in DataLoader(TensorDataset(torch.from_numpy(x_tr)), batch_size=4096, shuffle=False):
        xb = xb.to(device, non_blocking=True)
        b = xb.shape[0]
        with torch.no_grad():
            out = model(xb, torch.zeros(b, 1, device=device), torch.zeros(b, 1, x_tr.shape[1] + 1, device=device), torch.ones(b, 1, dtype=torch.bool, device=device))
        z_tr_l.append(out["z"].cpu().numpy())
    z_tr = np.vstack(z_tr_l)

    bank = DualBankMemory(**MEMORY_CFG, random_state=seed)
    bank.fit_benign(z_tr[y_bin_tr == 0])
    if (y_bin_tr == 1).any():
        bank.fit_attack(z_tr[y_bin_tr == 1], y_fam_tr[y_bin_tr == 1].astype(str))

    z_ev_l, p_ev_l = [], []
    t0 = time.perf_counter()
    for (xb,) in DataLoader(TensorDataset(torch.from_numpy(x_ev)), batch_size=4096, shuffle=False):
        xb = xb.to(device, non_blocking=True)
        b = xb.shape[0]
        with torch.no_grad():
            out = model(xb, torch.zeros(b, 1, device=device), torch.zeros(b, 1, x_tr.shape[1] + 1, device=device), torch.ones(b, 1, dtype=torch.bool, device=device))
        z_ev_l.append(out["z"].cpu().numpy())
        p_ev_l.append(out["p_sup"].cpu().numpy())
    lat_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(x_ev), 1)

    z_ev = np.vstack(z_ev_l)
    scores = bank.score(z_ev, np.concatenate(p_ev_l), benign_only=False)
    _, thr = recall_at_fpr(y_bin_ev, scores, 0.010)
    met = compute_nids_metrics(y_bin_ev, scores, threshold=thr, unseen_mask=unseen_mask)
    s_b = (z_ev @ bank.m_benign.T).max(axis=1)
    known_mask = ~unseen_mask
    met.update(
        {
            "known_acc": round(float(((scores[known_mask] >= thr).astype(int) == y_bin_ev[known_mask]).mean()) if known_mask.any() else 0.0, 5),
            "unseen_tpr": round(float((s_b[unseen_mask] < bank.tau_b).mean()) if unseen_mask.any() else 0.0, 5),
            "latency_ms_per_flow": round(lat_ms, 6),
            "params": n_params,
        }
    )
    return met


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-scale GPU external 2x2 comparison (Helios & CLOSR vs AMCL-SetProto).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--max_train_rows", type=int, default=0, help="0 = 100% full-scale train rows")
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    init_mlflow()
    rows = []

    # 1. External Preprocs (Helios MinMax49 & CLOSR ZNorm46) on full & Z3_UNSW
    df_tr_49, df_va_49 = load_or_build_raw49_splits(seed=args.seed)
    ds_map = {"NF-CICIDS2018-v3": 0, "NF-UNSW-NB15-v3": 1, "NF-BoT-IoT-v3": 2}
    for d in (df_tr_49, df_va_49):
        d["dataset_id"] = d["dataset"].map(ds_map).astype(np.int64)
        d["family_id"] = d["family"].map(FAMILY_TO_ID).astype(np.int64)

    closr_idx = [RAW_49_COLS.index(c) for c in CLOSR_RAW_COLS]

    for regime, tr_sub, va_sub, unsm in [
        ("full", df_tr_49, df_va_49, np.zeros(len(df_va_49), dtype=bool)),
        ("Z3_UNSW", df_tr_49[df_tr_49["z3_mask"]], df_va_49[df_va_49["z3_mask"]], df_va_49.loc[df_va_49["z3_mask"], "Label"].to_numpy() == 1),
    ]:
        if args.max_train_rows > 0 and len(tr_sub) > args.max_train_rows:
            tr_sub = tr_sub.sample(n=args.max_train_rows, random_state=args.seed)

        xtr_raw = tr_sub[RAW_49_COLS].to_numpy(dtype=np.float32)
        yf_tr = tr_sub["family_id"].to_numpy(dtype=np.int64)
        yb_tr = tr_sub["Label"].to_numpy(dtype=np.int32)
        dm_tr = tr_sub["dataset_id"].to_numpy(dtype=np.int64)

        xev_raw = va_sub[RAW_49_COLS].to_numpy(dtype=np.float32)
        yf_ev = va_sub["family_id"].to_numpy(dtype=np.int64)
        yb_ev = va_sub["Label"].to_numpy(dtype=np.int32)

        # Helios Preproc
        xtr_h, [xev_h], _, _ = helios_minmax_fit_transform(xtr_raw, [xev_raw])
        mh = run_helios_fullscale(xtr_h, yf_tr, xev_h, yf_ev, yb_ev, unsm, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
        mh.update({"preproc": "Helios_MinMax49", "regime": regime, "model": "Helios_External"})
        ma_h = run_amcl_tensor_fullscale(xtr_h, yf_tr, yb_tr, dm_tr, xev_h, yb_ev, unsm, epochs=args.epochs, batch_size=args.batch_size, use_amp=args.amp, seed=args.seed)
        ma_h.update({"preproc": "Helios_MinMax49", "regime": regime, "model": "AMCL_SetProto_Raw49"})
        rows.extend([mh, ma_h])
        del xtr_h, xev_h

        # CLOSR Preproc
        xtr_c, xev_c = closr_preprocess(xtr_raw[:, closr_idx], xev_raw[:, closr_idx])
        mc = run_closr_fullscale(xtr_c, yf_tr, xev_c, yb_ev, unsm, epochs=args.epochs, batch_size=args.batch_size, use_amp=args.amp)
        mc.update({"preproc": "CLOSR_ZNorm46", "regime": regime, "model": "CLOSR_External"})
        ma_c = run_amcl_tensor_fullscale(xtr_c, yf_tr, yb_tr, dm_tr, xev_c, yb_ev, unsm, epochs=args.epochs, batch_size=args.batch_size, use_amp=args.amp, seed=args.seed)
        ma_c.update({"preproc": "CLOSR_ZNorm46", "regime": regime, "model": "AMCL_SetProto_CLOSRPre"})
        rows.extend([mc, ma_c])
        del xtr_c, xev_c

        # SSF (INFOCOM 2025) Preproc
        xtr_s, xev_s = ssf_preprocess(xtr_raw, xev_raw)
        ms = run_ssf_model(xtr_s, yb_tr, xev_s, yb_ev, unsm, epochs=args.epochs, batch_size=args.batch_size, lr=1e-3)
        ms.update({"preproc": "SSF_MinMax49", "regime": regime, "model": "SSF_INFOCOM25"})
        ma_s = run_amcl_tensor_fullscale(xtr_s, yf_tr, yb_tr, dm_tr, xev_s, yb_ev, unsm, epochs=args.epochs, batch_size=args.batch_size, use_amp=args.amp, seed=args.seed)
        ma_s.update({"preproc": "SSF_MinMax49", "regime": regime, "model": "AMCL_SetProto_SSFPre"})
        rows.extend([ms, ma_s])
        del xtr_s, xev_s, xtr_raw, xev_raw
        gc.collect()

    del df_tr_49, df_va_49
    gc.collect()

    # 2. Our Causal 42 Preprocessing (Helios & CLOSR on our 42 features; AMCL-SetProto runs via train_setproto.py)
    keep_42 = ["dataset", "Label", "family_id", "z3_mask"] + ALL_MODEL_COLS
    df_tr_42 = pd.read_parquet(PARQUET_DIR / "train.parquet", columns=keep_42)
    df_va_42 = pd.read_parquet(PARQUET_DIR / "val.parquet", columns=keep_42)

    for regime, tr_sub, va_sub, unsm in [
        ("full", df_tr_42, df_va_42, np.zeros(len(df_va_42), dtype=bool)),
        ("Z3_UNSW", df_tr_42[df_tr_42["z3_mask"]], df_va_42[df_va_42["z3_mask"]], df_va_42.loc[df_va_42["z3_mask"], "Label"].to_numpy() == 1),
    ]:
        if args.max_train_rows > 0 and len(tr_sub) > args.max_train_rows:
            tr_sub = tr_sub.sample(n=args.max_train_rows, random_state=args.seed)

        xtr_42 = tr_sub[ALL_MODEL_COLS].to_numpy(dtype=np.float32)
        yf_tr = tr_sub["family_id"].to_numpy(dtype=np.int64)
        xev_42 = va_sub[ALL_MODEL_COLS].to_numpy(dtype=np.float32)
        yf_ev = va_sub["family_id"].to_numpy(dtype=np.int64)
        yb_ev = va_sub["Label"].to_numpy(dtype=np.int32)

        xtr_hm, [xev_hm], _, _ = helios_minmax_fit_transform(xtr_42, [xev_42])
        mh_o = run_helios_fullscale(xtr_hm, yf_tr, xev_hm, yf_ev, yb_ev, unsm, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
        mh_o.update({"preproc": "Our_Causal42", "regime": regime, "model": "Helios_External"})

        mc_o = run_closr_fullscale(xtr_42, yf_tr, xev_42, yb_ev, unsm, epochs=args.epochs, batch_size=args.batch_size, use_amp=args.amp)
        mc_o.update({"preproc": "Our_Causal42", "regime": regime, "model": "CLOSR_External"})
        ms_o = run_ssf_model(xtr_42, va_sub["Label"].to_numpy(dtype=np.int32) if False else tr_sub["Label"].to_numpy(dtype=np.int32), xev_42, yb_ev, unsm, epochs=args.epochs, batch_size=args.batch_size, lr=1e-3)
        ms_o.update({"preproc": "Our_Causal42", "regime": regime, "model": "SSF_INFOCOM25"})
        rows.extend([mh_o, mc_o, ms_o])

    for r in rows:
        with mlflow.start_run(run_name=f"FullScale_{r['model']}_{r['preproc']}_{r['regime']}_seed{args.seed}"):
            mlflow.set_tag("stage", "external_2x2_fullscale")
            mlflow.log_params({"model": r["model"], "preproc": r["preproc"], "regime": r["regime"], "epochs": args.epochs})
            log_dict_metrics(r)

    out_csv = RESULTS_DIR / f"external_2x2_fullscale_seed{args.seed}.csv"
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_csv, index=False)
    log_artifact_if_exists(out_csv, "results")
    print("\nFull-Scale External 2x2 Summary:\n", df_out[["preproc", "regime", "model", "pr_auc", "recall_fpr_1.0pct", "binary_f1", "known_acc", "unseen_tpr"]].to_string(index=False))


if __name__ == "__main__":
    main()
