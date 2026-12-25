import random
import time
from typing import Callable

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_curve
from torch.utils.data import Dataset

from phase2.config import CAUSAL_CONTEXT_COLS, K_NEIGHBORS, SINGLE_FLOW_COLS


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SetProtoDataset(Dataset):
    """Memory-efficient PyTorch Dataset gathering K=16 causal neighbor flows on the fly."""

    def __init__(self, df, flow_bank: np.ndarray) -> None:
        self.x_flow = df[SINGLE_FLOW_COLS].to_numpy(dtype=np.float32)
        self.x_ctx = df[CAUSAL_CONTEXT_COLS].to_numpy(dtype=np.float32)
        self.nb_idx = df[[f"nb_idx_{k}" for k in range(K_NEIGHBORS)]].to_numpy(dtype=np.int32)
        self.nb_dt = df[[f"nb_dt_{k}" for k in range(K_NEIGHBORS)]].to_numpy(dtype=np.float32)
        self.y_bin = df["Label"].to_numpy(dtype=np.float32)
        self.y_fam = df["family_id"].to_numpy(dtype=np.int64)
        self.dom_id = df["dataset_id"].to_numpy(dtype=np.int64)
        self.flow_bank = flow_bank

    def __len__(self) -> int:
        return len(self.y_bin)

    def __getitem__(self, idx: int):
        nb_ids = self.nb_idx[idx]
        pad_mask = nb_ids < 0
        safe_ids = np.where(pad_mask, 0, nb_ids)
        nb_feats = self.flow_bank[safe_ids].copy()
        nb_feats[pad_mask] = 0.0
        dt_col = self.nb_dt[idx][:, None]
        s_t = np.concatenate([nb_feats, dt_col], axis=1)  # [K, 33]

        return (
            torch.from_numpy(self.x_flow[idx]),
            torch.from_numpy(self.x_ctx[idx]),
            torch.from_numpy(s_t),
            torch.from_numpy(pad_mask),
            torch.tensor(self.y_bin[idx], dtype=torch.float32),
            torch.tensor(self.y_fam[idx], dtype=torch.long),
            torch.tensor(self.dom_id[idx], dtype=torch.long),
        )


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> tuple[float, float]:
    """Return (recall, threshold) at the largest threshold achieving FPR <= target_fpr."""
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    valid = np.flatnonzero(fpr <= target_fpr)
    if len(valid) == 0:
        return 0.0, float(thresholds[0])
    best = valid[-1]
    return float(tpr[best]), float(thresholds[best])


def compute_nids_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float | None = None,
    y_family: np.ndarray | None = None,
    unseen_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute PR-AUC, Recall@FPR={0.5%,1%,2%}, Binary F1, Macro F1, and Unseen Recall."""
    pr_auc = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0
    r05, _ = recall_at_fpr(y_true, y_score, 0.005)
    r10, thr_10 = recall_at_fpr(y_true, y_score, 0.010)
    r20, _ = recall_at_fpr(y_true, y_score, 0.020)

    thr = thr_10 if threshold is None else threshold
    y_pred = (y_score >= thr).astype(np.int32)
    bin_f1 = float(f1_score(y_true, y_pred, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    unseen_rec = float("nan")
    if unseen_mask is not None and unseen_mask.any():
        unseen_rec = float((y_pred[unseen_mask] == 1).mean())

    return {
        "pr_auc": round(pr_auc, 5),
        "recall_fpr_0.5pct": round(r05, 5),
        "recall_fpr_1.0pct": round(r10, 5),
        "recall_fpr_2.0pct": round(r20, 5),
        "binary_f1": round(bin_f1, 5),
        "macro_f1": round(macro_f1, 5),
        "unseen_family_recall": round(unseen_rec, 5) if np.isfinite(unseen_rec) else None,
        "threshold": round(float(thr), 6),
    }


def measure_inference_latency_ms(fn: Callable[[], None], n_flows: int) -> float:
    t0 = time.perf_counter()
    fn()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms / max(n_flows, 1), 6)
