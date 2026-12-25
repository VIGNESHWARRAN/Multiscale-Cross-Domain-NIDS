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

PHASE2_DIR = Path(__file__).resolve().parents[1]
EXTERNAL_DIR = Path(__file__).resolve().parent / "external"
if str(PHASE2_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR.parent))

from phase2.config import ALL_MODEL_COLS, PARQUET_DIR, RESULTS_DIR
from phase2.data_utils import compute_nids_metrics, recall_at_fpr, set_seed
from phase2.mlflow_utils import init_mlflow, log_artifact_if_exists, log_dict_metrics


def _find_helios_threshold(
    probs: np.ndarray,
    y_fam: np.ndarray,
    known_mask: np.ndarray,
    unseen_mask: np.ndarray,
) -> tuple[float, float, float, bool]:
    """
    Paper rule: if max(probs) < theta -> Unknown.
    Maximize (5 * ACC + TPR) while ensuring ACC >= 0.85 on known classes.
    """
    max_p = probs.max(axis=1)
    pred_cls = probs.argmax(axis=1)

    best_obj = -1.0
    best_theta = 0.50
    best_acc = 0.0
    best_tpr = 0.0
    met_constraint = False

    # First pass: enforce ACC >= 0.85
    for theta in np.linspace(0.10, 0.99, 90):
        is_unk = max_p < theta
        if known_mask.any():
            acc = float((~is_unk[known_mask] & (pred_cls[known_mask] == y_fam[known_mask])).mean())
        else:
            acc = 1.0
        tpr = float(is_unk[unseen_mask].mean()) if unseen_mask.any() else 0.0
        if acc >= 0.85:
            obj = 5.0 * acc + tpr
            if obj > best_obj:
                best_obj, best_theta, best_acc, best_tpr = obj, float(theta), acc, tpr
                met_constraint = True

    # Fallback if no threshold hits ACC >= 0.85
    if not met_constraint:
        for theta in np.linspace(0.10, 0.99, 90):
            is_unk = max_p < theta
            acc = float((~is_unk[known_mask] & (pred_cls[known_mask] == y_fam[known_mask])).mean()) if known_mask.any() else 0.0
            tpr = float(is_unk[unseen_mask].mean()) if unseen_mask.any() else 0.0
            obj = 5.0 * acc + tpr
            if obj > best_obj:
                best_obj, best_theta, best_acc, best_tpr = obj, float(theta), acc, tpr

    return best_theta, best_acc, best_tpr, met_constraint


def run_external_helios_paper(
    x_tr: np.ndarray,
    y_fam_tr: np.ndarray,
    y_bin_tr: np.ndarray,
    x_va: np.ndarray,
    y_fam_va: np.ndarray,
    y_bin_va: np.ndarray,
    unseen_va_mask: np.ndarray,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 0.001,
    seed: int = 42,
) -> dict:
    """
    Replicate sznnzs/Helios exact paper configuration:
      - 2:8 few-shot train/test split on source pool
      - epochs=50, Adam(lr=0.001), batch_size=256, temperature=0.1, init_type=DBSCAN
      - Unknown detection: max_prob < theta, maximizing 5*ACC + TPR s.t. ACC >= 0.85
    """
    helios_dir = EXTERNAL_DIR / "helios"
    if not helios_dir.exists():
        raise FileNotFoundError(f"Helios repo not found at {helios_dir}")

    # Remap seen family IDs contiguously 0..C-1
    seen_fams = sorted(np.unique(y_fam_tr).tolist())
    fam_remap = {f: idx for idx, f in enumerate(seen_fams)}
    y_tr_c = np.array([fam_remap[int(f)] for f in y_fam_tr], dtype=np.int64)
    num_classes = len(seen_fams)

    # Shim .cuda() on CPU-only machines without modifying the cloned repo
    orig_cuda = torch.Tensor.cuda
    if not torch.cuda.is_available():
        torch.Tensor.cuda = lambda self, *a, **kw: self  # type: ignore[method-assign]

    sys.path.insert(0, str(helios_dir))
    try:
        from utils.proto import Prototype, init_model  # type: ignore

        f_min = x_tr.min(axis=0)
        f_max = x_tr.max(axis=0)
        denom = np.where((f_max - f_min) == 0, 1.0, f_max - f_min)

        args = types.SimpleNamespace(
            init_type="DBSCAN",
            dbscan_eps=0.1,
            min_samples=2,
            max_proto_num=2000,
        )
        model = Prototype(num_classes, x_tr.shape[1], [2000] * num_classes, 0.1, "l_n", "abs_trans")
        if torch.cuda.is_available():
            model = model.cuda()
        model = init_model(model, args, "DBSCAN", 0.1, 2, x_tr, y_tr_c, f_min, f_max)

        params = [p for p in (list(model.class_prototype) + list(model.class_transform)) if p.numel() > 0]
        optimizer = torch.optim.Adam(params, lr=lr)
        loss_fn = nn.CrossEntropyLoss()

        x_tr_norm = ((x_tr - f_min) / denom).astype(np.float32)
        for ep in range(1, epochs + 1):
            perm = np.random.permutation(len(x_tr_norm))
            ep_loss = 0.0
            steps = 0
            for i in range(0, len(x_tr_norm), batch_size):
                idx = perm[i : i + batch_size]
                xb = torch.from_numpy(x_tr_norm[idx])
                yb = torch.from_numpy(y_tr_c[idx]).long()
                if torch.cuda.is_available():
                    xb, yb = xb.cuda(), yb.cuda()
                optimizer.zero_grad()
                logits = model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                optimizer.step()
                ep_loss += float(loss.item())
                steps += 1
            if ep == 1 or ep % 10 == 0 or ep == epochs:
                print(f"  [Helios Paper] Epoch {ep:02d}/{epochs} | loss={ep_loss / max(steps, 1):.4f}")

        # Score Val
        x_va_norm = ((x_va - f_min) / denom).astype(np.float32)
        probs_list = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(0, len(x_va_norm), 2048):
                xb = torch.from_numpy(x_va_norm[i : i + 2048])
                if torch.cuda.is_available():
                    xb = xb.cuda()
                logits = model(xb)
                probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
        lat_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(x_va), 1)
        probs = np.vstack(probs_list)

        # Binary intrusion score: 1 - P(Benign)
        ben_cls_idx = fam_remap.get(0, 0)
        bin_scores = 1.0 - probs[:, ben_cls_idx]
        _, thr = recall_at_fpr(y_bin_va, bin_scores, 0.010)
        met = compute_nids_metrics(y_bin_va, bin_scores, threshold=thr)

        # Helios paper unknown-class identification metrics (5*ACC + TPR, ACC >= 85%)
        y_va_remapped = np.array([fam_remap.get(int(f), -1) for f in y_fam_va], dtype=np.int64)
        known_mask = (~unseen_va_mask) & (y_va_remapped >= 0)
        opt_theta, known_acc, unk_tpr, met_85 = _find_helios_threshold(
            probs, y_va_remapped, known_mask, unseen_va_mask
        )

        met.update(
            {
                "latency_ms_per_flow": round(lat_ms, 6),
                "params": sum(p.numel() for p in params),
                "helios_opt_theta": round(opt_theta, 4),
                "helios_known_acc": round(known_acc, 5),
                "helios_unseen_tpr": round(unk_tpr, 5),
                "helios_acc_ge_85": met_85,
            }
        )
        return met
    finally:
        if not torch.cuda.is_available():
            torch.Tensor.cuda = orig_cuda  # type: ignore[method-assign]
        if str(helios_dir) in sys.path:
            sys.path.remove(str(helios_dir))


def run_external_hindy(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    epochs: int = 20,
    batch_size: int = 1024,
) -> dict | None:
    """Run AbertayMachineLearningGroup/zero-day-detection directly from external/hindy_2020."""
    try:
        import keras  # noqa: F401
    except ImportError:
        print("  [Hindy external] Skipping: `keras` / `tensorflow` not installed in this Python env.")
        return None

    hindy_dir = EXTERNAL_DIR / "hindy_2020"
    sys.path.insert(0, str(hindy_dir))
    try:
        import autoencoder as hindy_ae  # type: ignore

        x_ben = x_tr[y_tr == 0]
        assert (y_tr[y_tr == 0] == 0).all()
        ae_obj = hindy_ae.autoencoder(
            num_features=x_tr.shape[1],
            archi="U32,U18,U32",
            reg="l2",
            l2_value=1e-4,
            loss="mse",
        )
        ae_obj.model.fit(x_ben, x_ben, epochs=epochs, batch_size=batch_size, verbose=1)

        t0 = time.perf_counter()
        x_hat = ae_obj.model.predict(x_va, batch_size=2048, verbose=0)
        lat_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(x_va), 1)
        scores = np.mean((x_va - x_hat) ** 2, axis=1)
        _, thr = recall_at_fpr(y_va, scores, 0.010)
        met = compute_nids_metrics(y_va, scores, threshold=thr)
        met["latency_ms_per_flow"] = round(lat_ms, 6)
        met["params"] = int(ae_obj.model.count_params())
        return met
    finally:
        if str(hindy_dir) in sys.path:
            sys.path.remove(str(hindy_dir))


def _sample_2_8_few_shot(df: pd.DataFrame, pool_size: int = 50_000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate Helios paper's 2:8 train/test few-shot split per class (max 10k/class before split)."""
    parts = []
    cap_per_fam = max(1000, pool_size // max(df["family_id"].nunique(), 1))
    for _, grp in df.groupby("family_id", sort=False):
        if len(grp) > cap_per_fam:
            grp = grp.sample(n=cap_per_fam, random_state=seed)
        parts.append(grp)
    pool = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    cut = int(0.20 * len(pool))  # 2:8 train:test ratio
    return pool.iloc[:cut].reset_index(drop=True), pool.iloc[cut:].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Helios exact paper config from external repo.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pool_size", type=int, default=50_000, help="Stratified pool before 2:8 few-shot split")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()

    set_seed(args.seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    keep_cols = ["dataset", "Label", "family_id", "z1_mask", "z2_mask", "z3_mask"] + ALL_MODEL_COLS

    df_tr = pd.read_parquet(PARQUET_DIR / "train.parquet", columns=keep_cols)
    df_va = pd.read_parquet(PARQUET_DIR / "val.parquet", columns=keep_cols)

    init_mlflow()
    rows = []

    protocols = {
        "full": (df_tr, df_va, np.zeros(len(df_va), dtype=bool)),
        "Z1": (
            df_tr[df_tr["z1_mask"]],
            df_va[df_va["z1_mask"] | (df_va["Label"] == 0)],
            df_va.loc[df_va["z1_mask"] | (df_va["Label"] == 0), "z1_mask"].to_numpy(dtype=bool),
        ),
        "Z2": (
            df_tr[df_tr["z2_mask"]],
            df_va[df_va["z2_mask"] | ((df_va["dataset"] == "NF-UNSW-NB15-v3") & (df_va["Label"] == 0))],
            df_va.loc[
                df_va["z2_mask"] | ((df_va["dataset"] == "NF-UNSW-NB15-v3") & (df_va["Label"] == 0)),
                "z2_mask",
            ].to_numpy(dtype=bool),
        ),
        "Z3": (
            df_tr[df_tr["z3_mask"]],
            df_va[df_va["z3_mask"]],
            df_va.loc[df_va["z3_mask"], "z3_mask"].to_numpy(dtype=bool),
        ),
    }

    for proto, (tr_pool, va_sub, unseen_mask) in protocols.items():
        tr_fs, _ = _sample_2_8_few_shot(tr_pool, pool_size=args.pool_size, seed=args.seed)
        print(f"\n[Helios Paper Config | {proto}] 20% few-shot Train={len(tr_fs):,} | Val={len(va_sub):,}")

        met = run_external_helios_paper(
            x_tr=tr_fs[ALL_MODEL_COLS].to_numpy(dtype=np.float32),
            y_fam_tr=tr_fs["family_id"].to_numpy(dtype=np.int64),
            y_bin_tr=tr_fs["Label"].to_numpy(dtype=np.int32),
            x_va=va_sub[ALL_MODEL_COLS].to_numpy(dtype=np.float32),
            y_fam_va=va_sub["family_id"].to_numpy(dtype=np.int64),
            y_bin_va=va_sub["Label"].to_numpy(dtype=np.int32),
            unseen_va_mask=unseen_mask,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )
        met.update({"model": "External_Helios_PaperConfig", "protocol": proto, "train_rows_20pct": len(tr_fs)})
        rows.append(met)

        with mlflow.start_run(run_name=f"External_Helios_Paper_{proto}_seed{args.seed}"):
            mlflow.set_tag("stage", "external_repo_paper_config")
            mlflow.log_params(
                {
                    "protocol": proto,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "few_shot_ratio": "2:8",
                    "train_rows": len(tr_fs),
                    "init_type": "DBSCAN",
                }
            )
            log_dict_metrics(met)

    out_csv = RESULTS_DIR / f"external_helios_paper_config_seed{args.seed}.csv"
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_csv, index=False)
    print("\nHelios Paper Config Summary:\n", df_out.to_string(index=False))
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
