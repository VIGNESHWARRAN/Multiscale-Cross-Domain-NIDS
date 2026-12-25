import argparse
import sys
import time
from collections import deque
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from torch.utils.data import DataLoader, TensorDataset

PHASE2_DIR = Path(__file__).resolve().parents[1]
if str(PHASE2_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR.parent))

from phase2.config import (
    ALL_MODEL_COLS,
    ARTIFACTS_DIR,
    BLIND_TARGET_DATASET,
    DATASETS,
    K_NEIGHBORS,
    OUTPUT_DIR,
    PARQUET_DIR,
    RESULTS_DIR,
    SCALED_CLIP,
    SINGLE_FLOW_COLS,
)
from phase2.data_utils import SetProtoDataset, compute_nids_metrics, recall_at_fpr, set_seed
from phase2.memory.dual_bank import DualBankMemory
from phase2.mlflow_utils import init_mlflow, log_artifact_if_exists, log_dict_metrics
from phase2.models.amcl_setproto import AMCLSetProto


# ---------------------------------------------------------------------------
# 1. Hindy et al. (2020) — Benign-Only Autoencoder (42 -> 32 -> 18 -> 32 -> 42)
# ---------------------------------------------------------------------------
class HindyAutoencoder(nn.Module):
    def __init__(self, in_dim: int = 42) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 18),
            nn.ReLU(),
            nn.Linear(18, 32),
            nn.ReLU(),
            nn.Linear(32, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_eval_hindy(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    device: torch.device,
    epochs: int = 50,
    batch_size: int = 1024,
    use_amp: bool = True,
) -> tuple[HindyAutoencoder, np.ndarray, float, list[float]]:
    ben_mask = y_tr == 0
    x_ben = x_tr[ben_mask]
    y_ben = y_tr[ben_mask]
    assert (y_ben == 0).all(), "Hindy AE must train ONLY on Benign flows!"

    model = HindyAutoencoder(in_dim=x_tr.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    loader = DataLoader(TensorDataset(torch.from_numpy(x_ben)), batch_size=batch_size, shuffle=True)

    losses = []
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for (xb,) in loader:
            xb = xb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                x_hat = model(xb)
                loss = F.mse_loss(x_hat, xb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.item())
        losses.append(ep_loss / max(len(loader), 1))

    scores, latency = score_hindy(model, x_va, device, batch_size)
    return model, scores, latency, losses


def score_hindy(
    model: HindyAutoencoder,
    x: np.ndarray,
    device: torch.device,
    batch_size: int = 2048,
) -> tuple[np.ndarray, float]:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=batch_size, shuffle=False)
    scores = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device, non_blocking=True)
            x_hat = model(xb)
            mse = ((xb - x_hat) ** 2).mean(dim=1)
            scores.append(mse.cpu().numpy())
    lat = ((time.perf_counter() - t0) * 1000.0) / max(len(x), 1)
    out = np.concatenate(scores)
    assert not np.isnan(out).any(), "NaN in Hindy scores"
    return out, lat


# ---------------------------------------------------------------------------
# 2. Mchina et al. (2026) — Adaptive Decision-Level CNN + AE Cascade
# ---------------------------------------------------------------------------
class MchinaGateCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(8),
            nn.Flatten(),
            nn.Linear(64 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x.unsqueeze(1)).squeeze(-1)


class MchinaBenignAE(nn.Module):
    def __init__(self, in_dim: int = 42) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(),
            nn.Linear(32, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _percentile_norm(arr: np.ndarray, ref_sorted: np.ndarray) -> np.ndarray:
    ranks = np.searchsorted(ref_sorted, arr, side="right") / max(len(ref_sorted), 1)
    return np.clip(ranks, 0.0, 1.0).astype(np.float32)


def adaptive_threshold_eval(
    y_true: np.ndarray,
    s_fused: np.ndarray,
    init_theta: float = 0.5,
    t_recall: float = 0.90,
) -> dict[str, float]:
    """Sliding-window (100 predictions) threshold adaptation with frozen model weights."""
    theta = float(init_theta)
    preds = np.zeros(len(s_fused), dtype=np.int32)
    win = deque(maxlen=100)
    for i, s in enumerate(s_fused):
        pred = 1 if s >= theta else 0
        preds[i] = pred
        if y_true[i] == 1:
            win.append(pred)
        if len(win) == 100 and (i + 1) % 100 == 0:
            r_recent = sum(win) / 100.0
            theta = float(np.clip(theta - 0.01 * (t_recall - r_recent), 0.05, 0.95))
    from sklearn.metrics import f1_score
    return {
        "adapted_final_theta": round(theta, 4),
        "adapted_f1": round(float(f1_score(y_true, preds, zero_division=0)), 5),
        "adapted_recall": round(float((preds[y_true == 1] == 1).mean()), 5) if (y_true == 1).any() else 0.0,
        "adapted_fpr": round(float((preds[y_true == 0] == 1).mean()), 5) if (y_true == 0).any() else 0.0,
    }


def train_eval_mchina(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    device: torch.device,
    cnn_epochs: int = 10,
    ae_epochs: int = 30,
    use_amp: bool = True,
    seed: int = 42,
) -> tuple[dict, np.ndarray, float, dict]:
    # Gate CNN
    cnn = MchinaGateCNN().to(device)
    opt_cnn = torch.optim.Adam(cnn.parameters(), lr=1e-3)
    scaler_cnn = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    cnn_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=128,
        shuffle=True,
    )
    bce_losses = []
    for _ in range(cnn_epochs):
        cnn.train()
        ep_l = 0.0
        for xb, yb in cnn_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt_cnn.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                loss = F.binary_cross_entropy_with_logits(cnn(xb), yb)
            scaler_cnn.scale(loss).backward()
            scaler_cnn.step(opt_cnn)
            scaler_cnn.update()
            ep_l += float(loss.item())
        bce_losses.append(ep_l / max(len(cnn_loader), 1))

    # Benign AE
    ben_mask = y_tr == 0
    x_ben = x_tr[ben_mask]
    y_ben = y_tr[ben_mask]
    assert (y_ben == 0).all(), "Mchina AE must train ONLY on Benign flows!"

    ae = MchinaBenignAE(in_dim=x_tr.shape[1]).to(device)
    opt_ae = torch.optim.Adam(ae.parameters(), lr=3e-4)
    scaler_ae = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    ae_loader = DataLoader(TensorDataset(torch.from_numpy(x_ben)), batch_size=256, shuffle=True)
    mse_losses = []
    for _ in range(ae_epochs):
        ae.train()
        ep_l = 0.0
        for (xb,) in ae_loader:
            xb = xb.to(device, non_blocking=True)
            opt_ae.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                loss = F.mse_loss(ae(xb), xb)
            scaler_ae.scale(loss).backward()
            scaler_ae.step(opt_ae)
            scaler_ae.update()
            ep_l += float(loss.item())
        mse_losses.append(ep_l / max(len(ae_loader), 1))

    # GMM on subsample of Benign Train
    rng = np.random.default_rng(seed)
    gmm_idx = rng.choice(len(x_ben), size=min(20_000, len(x_ben)), replace=False)
    gmm = GaussianMixture(n_components=4, covariance_type="diag", random_state=seed).fit(x_ben[gmm_idx])

    def _raw_components(x_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cnn.eval()
        ae.eval()
        dl = DataLoader(TensorDataset(torch.from_numpy(x_in)), batch_size=2048, shuffle=False)
        pg, ea, se = [], [], []
        with torch.no_grad():
            for (xb,) in dl:
                xb = xb.to(device, non_blocking=True)
                logits = cnn(xb)
                pg.append(torch.sigmoid(logits).cpu().numpy())
                ea.append(((xb - ae(xb)) ** 2).mean(dim=1).cpu().numpy())
                se.append(torch.abs(logits).cpu().numpy())
        g_score = -gmm.score_samples(x_in).astype(np.float32)
        return np.concatenate(pg), np.concatenate(ea), g_score, np.concatenate(se)

    # Fit percentile reference on Benign Train
    ref_sub = x_ben[gmm_idx]
    r_pg, r_ea, r_gm, r_se = _raw_components(ref_sub)
    refs = (np.sort(r_pg), np.sort(r_ea), np.sort(r_gm), np.sort(r_se))

    t0 = time.perf_counter()
    v_pg, v_ea, v_gm, v_se = _raw_components(x_va)
    w = (0.40, 0.30, 0.15, 0.15)
    s_fused = (
        w[0] * _percentile_norm(v_pg, refs[0])
        + w[1] * _percentile_norm(v_ea, refs[1])
        + w[2] * _percentile_norm(v_gm, refs[2])
        + w[3] * _percentile_norm(v_se, refs[3])
    )
    latency_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(x_va), 1)
    assert not np.isnan(s_fused).any(), "NaN in Mchina fused scores"

    artifacts = {"cnn": cnn, "ae": ae, "gmm": gmm, "refs": refs, "weights": w, "bce_losses": bce_losses, "mse_losses": mse_losses}
    adapted = adaptive_threshold_eval(y_va, s_fused, init_theta=0.5)
    return artifacts, s_fused, latency_ms, adapted


# ---------------------------------------------------------------------------
# 3. Fuhrman et al. (2026) — ACORN-IDS Core (CFE + Triplet + MSE + PCA)
# ---------------------------------------------------------------------------
class ACORNCFE(nn.Module):
    def __init__(self, in_dim: int = 42, latent_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, in_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return h, self.decoder(h)


def train_eval_acorn(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    device: torch.device,
    epochs: int = 15,
    batch_size: int = 512,
    use_amp: bool = True,
    seed: int = 42,
) -> tuple[dict, np.ndarray, float, list[tuple[float, float]]]:
    rng = np.random.default_rng(seed)
    ben_idx = np.flatnonzero(y_tr == 0)
    m_n_idx = rng.choice(ben_idx, size=min(10_000, len(ben_idx)), replace=False)
    m_t_idx = rng.choice(len(x_tr), size=min(10_000, len(x_tr)), replace=False)

    x_mn = x_tr[m_n_idx]
    y_mn = y_tr[m_n_idx]
    assert (y_mn == 0).all(), "ACORN M_N reservoir must contain ONLY clean Benign samples!"

    # Pseudo-labeling via MiniBatchKMeans: clusters with >=1 clean Benign sample -> 0, else 1
    x_stream = x_tr[m_t_idx]
    km = MiniBatchKMeans(n_clusters=32, random_state=seed, batch_size=1024, n_init=3)
    km.fit(np.vstack([x_mn, x_stream]))
    c_mn = set(km.predict(x_mn).tolist())
    c_stream = km.predict(x_stream)
    pseudo_y = np.array([0 if c in c_mn else 1 for c in c_stream], dtype=np.int64)

    x_mem = np.vstack([x_mn, x_stream]).astype(np.float32)
    y_mem = np.concatenate([np.zeros(len(x_mn), dtype=np.int64), pseudo_y])

    cfe = ACORNCFE(in_dim=x_tr.shape[1], latent_dim=64).to(device)
    opt = torch.optim.Adam(cfe.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    triplet_fn = nn.TripletMarginLoss(margin=0.2)

    idx_0 = np.flatnonzero(y_mem == 0)
    idx_1 = np.flatnonzero(y_mem == 1)
    if len(idx_1) == 0:
        idx_1 = idx_0

    epoch_logs = []
    n_steps = max(1, len(x_mem) // batch_size)
    for _ in range(epochs):
        cfe.train()
        t_sum, r_sum = 0.0, 0.0
        for _ in range(n_steps):
            anc_i = rng.choice(idx_0, size=batch_size // 2, replace=True)
            pos_i = rng.choice(idx_0, size=batch_size // 2, replace=True)
            neg_i = rng.choice(idx_1, size=batch_size // 2, replace=True)

            xa = torch.from_numpy(x_mem[anc_i]).to(device, non_blocking=True)
            xp = torch.from_numpy(x_mem[pos_i]).to(device, non_blocking=True)
            xn = torch.from_numpy(x_mem[neg_i]).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                ha, xa_hat = cfe(xa)
                hp = cfe.encode(xp)
                hn = cfe.encode(xn)
                l_trip = triplet_fn(ha, hp, hn)
                l_rec = F.mse_loss(xa_hat, xa)
                loss = l_trip + l_rec
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            t_sum += float(l_trip.item())
            r_sum += float(l_rec.item())
        epoch_logs.append((t_sum / n_steps, r_sum / n_steps))

    # Fit PCA(0.95) strictly on clean Benign embeddings
    cfe.eval()
    with torch.no_grad():
        h_clean = cfe.encode(torch.from_numpy(x_mn).to(device)).cpu().numpy()
    pca = PCA(n_components=0.95, random_state=seed).fit(h_clean)

    scores, latency = score_acorn(cfe, pca, x_va, device)
    return {"cfe": cfe, "pca": pca}, scores, latency, epoch_logs


def score_acorn(
    cfe: ACORNCFE,
    pca: PCA,
    x: np.ndarray,
    device: torch.device,
    batch_size: int = 2048,
) -> tuple[np.ndarray, float]:
    cfe.eval()
    dl = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=batch_size, shuffle=False)
    hs = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for (xb,) in dl:
            hs.append(cfe.encode(xb.to(device, non_blocking=True)).cpu().numpy())
    h_all = np.vstack(hs)
    h_rec = pca.inverse_transform(pca.transform(h_all))
    scores = ((h_all - h_rec) ** 2).mean(axis=1).astype(np.float32)
    lat = ((time.perf_counter() - t0) * 1000.0) / max(len(x), 1)
    assert not np.isnan(scores).any(), "NaN in ACORN-IDS scores"
    return scores, lat


# ---------------------------------------------------------------------------
# 4. Mandatory 4-Point Smoke Verification (B=32)
# ---------------------------------------------------------------------------
def run_smoke_verification(seed: int = 42) -> None:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b = 32
    rng = np.random.default_rng(seed)
    x_dummy = rng.normal(size=(b * 4, 42)).astype(np.float32)
    y_dummy = np.array([0] * (b * 2) + [1] * (b * 2), dtype=np.int32)

    hindy = HindyAutoencoder(42).to(device)
    mchina_cnn = MchinaGateCNN().to(device)
    mchina_ae = MchinaBenignAE(42).to(device)
    acorn = ACORNCFE(42).to(device)
    setproto = AMCLSetProto().to(device)

    print("=" * 70)
    print("4-POINT SMOKE VERIFICATION (B=32)")
    print("=" * 70)
    for name, m in [
        ("HindyAE", hindy),
        ("MchinaGateCNN", mchina_cnn),
        ("MchinaBenignAE", mchina_ae),
        ("ACORNCFE", acorn),
        ("AMCLSetProto", setproto),
    ]:
        n_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
        print(f"\n[{name}] trainable_params={n_p:,}\n{repr(m)}")

    # 2. Assertions on Benign-only & SMOTE
    _, s_h, _, l_h = train_eval_hindy(x_dummy, y_dummy, x_dummy[:b], y_dummy[:b], device, epochs=2, batch_size=b, use_amp=False)
    _, s_m, _, _ = train_eval_mchina(x_dummy, y_dummy, x_dummy[:b], y_dummy[:b], device, cnn_epochs=2, ae_epochs=2, use_amp=False, seed=seed)
    _, s_a, _, l_a = train_eval_acorn(x_dummy, y_dummy, x_dummy[:b], device, epochs=2, batch_size=b, use_amp=False, seed=seed)

    # 3. Per-epoch loss printout
    print("\nHindy MSE epochs:", [round(v, 5) for v in l_h])
    print("ACORN (triplet, recon) epochs:", [(round(t, 5), round(r, 5)) for t, r in l_a])

    # 4. Shapes & zero NaNs
    with torch.no_grad():
        out_sp = setproto(
            torch.randn(b, 32, device=device),
            torch.randn(b, 10, device=device),
            torch.randn(b, 16, 33, device=device),
            torch.zeros(b, 16, dtype=torch.bool, device=device),
        )
    assert s_h.shape == (b,) and s_m.shape == (b,) and s_a.shape == (b,)
    assert out_sp["z"].shape == (b, 64) and out_sp["alpha"].shape == (b, 3)
    assert not np.isnan(s_h).any() and not np.isnan(s_m).any() and not np.isnan(s_a).any()
    print("\nALL 4 VERIFICATION CHECKS PASSED.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Block B: Paper Baselines (Hindy, Mchina, ACORN-IDS).")
    parser.add_argument("--smoke", action="store_true", help="Run 4-point B=32 verification only.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--eval_blind", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        run_smoke_verification(seed=args.seed)
        return

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pr_dir = OUTPUT_DIR / "pr_curves"
    pr_dir.mkdir(parents=True, exist_ok=True)

    df_tr = pd.read_parquet(PARQUET_DIR / "train.parquet")
    df_va = pd.read_parquet(PARQUET_DIR / "val.parquet")

    x_tr = df_tr[ALL_MODEL_COLS].to_numpy(dtype=np.float32)
    y_tr = df_tr["Label"].to_numpy(dtype=np.int32)
    x_va = df_va[ALL_MODEL_COLS].to_numpy(dtype=np.float32)
    y_va = df_va["Label"].to_numpy(dtype=np.int32)

    # Z3 subsets
    tr_z3 = df_tr[df_tr["z3_mask"]]
    va_z3 = df_va[df_va["z3_mask"]]
    x_tr_z3 = tr_z3[ALL_MODEL_COLS].to_numpy(dtype=np.float32)
    y_tr_z3 = tr_z3["Label"].to_numpy(dtype=np.int32)
    x_va_z3 = va_z3[ALL_MODEL_COLS].to_numpy(dtype=np.float32)
    y_va_z3 = va_z3["Label"].to_numpy(dtype=np.int32)

    x_bl, y_bl = None, None
    if args.eval_blind:
        import joblib
        from phase2.build_causal_features import apply_log1p, compute_causal_features_and_neighbors, read_and_sort_dataset
        scaler = joblib.load(ARTIFACTS_DIR / "pooled_robust_scaler.joblib")
        df_b = read_and_sort_dataset(DATASETS[BLIND_TARGET_DATASET])
        df_b, _, _ = compute_causal_features_and_neighbors(df_b)
        df_b = apply_log1p(df_b)
        df_b[ALL_MODEL_COLS] = np.clip(
            scaler.transform(df_b[ALL_MODEL_COLS].to_numpy(dtype=np.float32)),
            SCALED_CLIP[0],
            SCALED_CLIP[1],
        ).astype(np.float32)
        x_bl = df_b[ALL_MODEL_COLS].to_numpy(dtype=np.float32)
        y_bl = df_b["Label"].to_numpy(dtype=np.int32)

    rows = []

    # 1. Hindy et al. (2020)
    m_h, s_h_va, lat_h, _ = train_eval_hindy(x_tr, y_tr, x_va, y_va, device, use_amp=args.amp)
    met_h = compute_nids_metrics(y_va, s_h_va)
    m_h_z3, s_h_z3, _, _ = train_eval_hindy(x_tr_z3, y_tr_z3, x_va_z3, y_va_z3, device, use_amp=args.amp)
    met_h_z3 = compute_nids_metrics(y_va_z3, s_h_z3)
    np.savez(pr_dir / "Hindy_AE_Z3_pr.npz", y_true=y_va_z3, y_score=s_h_z3)
    bl_pr_h, bl_r1_h = None, None
    if x_bl is not None:
        s_h_bl, _ = score_hindy(m_h, x_bl, device)
        met_h_bl = compute_nids_metrics(y_bl, s_h_bl)
        bl_pr_h, bl_r1_h = met_h_bl["pr_auc"], met_h_bl["recall_fpr_1.0pct"]
        np.savez(pr_dir / "Hindy_AE_Blind_pr.npz", y_true=y_bl, y_score=s_h_bl)

    rows.append({
        "model": "Hindy_et_al_2020_AE", "feature_set": "causal_42", "imbalance_method": "benign_only",
        "params": sum(p.numel() for p in m_h.parameters()), "latency_ms_per_flow": round(lat_h, 6),
        "val_pr_auc": met_h["pr_auc"], "val_recall_at_1pct_fpr": met_h["recall_fpr_1.0pct"],
        "z1_recall_at_1pct_fpr": None, "z2_recall_at_1pct_fpr": None,
        "z3_unsw_pr_auc": met_h_z3["pr_auc"], "z3_unsw_recall_at_1pct_fpr": met_h_z3["recall_fpr_1.0pct"],
        "blind_toniot_pr_auc": bl_pr_h, "blind_toniot_recall_at_1pct_fpr": bl_r1_h,
    })

    # 2. Mchina et al. (2026)
    art_m, s_m_va, lat_m, m_adap = train_eval_mchina(x_tr, y_tr, x_va, y_va, device, use_amp=args.amp, seed=args.seed)
    met_m = compute_nids_metrics(y_va, s_m_va)
    art_m_z3, s_m_z3, _, _ = train_eval_mchina(x_tr_z3, y_tr_z3, x_va_z3, y_va_z3, device, use_amp=args.amp, seed=args.seed)
    met_m_z3 = compute_nids_metrics(y_va_z3, s_m_z3)
    np.savez(pr_dir / "Mchina_Cascade_Z3_pr.npz", y_true=y_va_z3, y_score=s_m_z3)
    bl_pr_m, bl_r1_m = None, None
    if x_bl is not None:
        # Score blind using frozen Mchina components
        art_m["cnn"].eval(); art_m["ae"].eval()
        dl_b = DataLoader(TensorDataset(torch.from_numpy(x_bl)), batch_size=2048, shuffle=False)
        pg, ea, se = [], [], []
        with torch.no_grad():
            for (xb,) in dl_b:
                xb = xb.to(device)
                lg = art_m["cnn"](xb)
                pg.append(torch.sigmoid(lg).cpu().numpy())
                ea.append(((xb - art_m["ae"](xb)) ** 2).mean(dim=1).cpu().numpy())
                se.append(torch.abs(lg).cpu().numpy())
        gm = -art_m["gmm"].score_samples(x_bl).astype(np.float32)
        w = art_m["weights"]; refs = art_m["refs"]
        s_m_bl = (
            w[0] * _percentile_norm(np.concatenate(pg), refs[0])
            + w[1] * _percentile_norm(np.concatenate(ea), refs[1])
            + w[2] * _percentile_norm(gm, refs[2])
            + w[3] * _percentile_norm(np.concatenate(se), refs[3])
        )
        met_m_bl = compute_nids_metrics(y_bl, s_m_bl)
        bl_pr_m, bl_r1_m = met_m_bl["pr_auc"], met_m_bl["recall_fpr_1.0pct"]
        np.savez(pr_dir / "Mchina_Cascade_Blind_pr.npz", y_true=y_bl, y_score=s_m_bl)

    n_m_params = sum(p.numel() for p in art_m["cnn"].parameters()) + sum(p.numel() for p in art_m["ae"].parameters())
    rows.append({
        "model": "Mchina_et_al_2026_Cascade", "feature_set": "causal_42", "imbalance_method": "benign_ae_gate",
        "params": n_m_params, "latency_ms_per_flow": round(lat_m, 6),
        "val_pr_auc": met_m["pr_auc"], "val_recall_at_1pct_fpr": met_m["recall_fpr_1.0pct"],
        "z1_recall_at_1pct_fpr": None, "z2_recall_at_1pct_fpr": None,
        "z3_unsw_pr_auc": met_m_z3["pr_auc"], "z3_unsw_recall_at_1pct_fpr": met_m_z3["recall_fpr_1.0pct"],
        "blind_toniot_pr_auc": bl_pr_m, "blind_toniot_recall_at_1pct_fpr": bl_r1_m,
    })

    # 3. ACORN-IDS (2026)
    art_a, s_a_va, lat_a, _ = train_eval_acorn(x_tr, y_tr, x_va, device, use_amp=args.amp, seed=args.seed)
    met_a = compute_nids_metrics(y_va, s_a_va)
    _, s_a_z3, _, _ = train_eval_acorn(x_tr_z3, y_tr_z3, x_va_z3, device, use_amp=args.amp, seed=args.seed)
    met_a_z3 = compute_nids_metrics(y_va_z3, s_a_z3)
    np.savez(pr_dir / "ACORN_IDS_Z3_pr.npz", y_true=y_va_z3, y_score=s_a_z3)
    bl_pr_a, bl_r1_a = None, None
    if x_bl is not None:
        s_a_bl, _ = score_acorn(art_a["cfe"], art_a["pca"], x_bl, device)
        met_a_bl = compute_nids_metrics(y_bl, s_a_bl)
        bl_pr_a, bl_r1_a = met_a_bl["pr_auc"], met_a_bl["recall_fpr_1.0pct"]
        np.savez(pr_dir / "ACORN_IDS_Blind_pr.npz", y_true=y_bl, y_score=s_a_bl)

    rows.append({
        "model": "Fuhrman_et_al_2026_ACORN", "feature_set": "causal_42", "imbalance_method": "reservoir_pseudo",
        "params": sum(p.numel() for p in art_a["cfe"].parameters()), "latency_ms_per_flow": round(lat_a, 6),
        "val_pr_auc": met_a["pr_auc"], "val_recall_at_1pct_fpr": met_a["recall_fpr_1.0pct"],
        "z1_recall_at_1pct_fpr": None, "z2_recall_at_1pct_fpr": None,
        "z3_unsw_pr_auc": met_a_z3["pr_auc"], "z3_unsw_recall_at_1pct_fpr": met_a_z3["recall_fpr_1.0pct"],
        "blind_toniot_pr_auc": bl_pr_a, "blind_toniot_recall_at_1pct_fpr": bl_r1_a,
    })

    df_out = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / f"block_b_paper_baselines_seed{args.seed}.csv"
    df_out.to_csv(out_csv, index=False)

    init_mlflow()
    for row in rows:
        with mlflow.start_run(run_name=f"{row['model']}_seed{args.seed}"):
            mlflow.set_tag("stage", "block_b_paper_baseline")
            mlflow.log_params({"model": row["model"], "feature_set": row["feature_set"], "imbalance_method": row["imbalance_method"], "seed": args.seed})
            log_dict_metrics(row)
            if row["model"] == "Mchina_et_al_2026_Cascade":
                log_dict_metrics(m_adap, prefix="mchina_")
            log_artifact_if_exists(out_csv, "results")

    print("\nMchina Adaptive Threshold Eval (Val):", m_adap)
    print("\nBlock B Summary:\n", df_out.to_string(index=False))


if __name__ == "__main__":
    main()
