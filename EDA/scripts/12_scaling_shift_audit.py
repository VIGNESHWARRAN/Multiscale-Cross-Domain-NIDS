import sys
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, RobustScaler

# Allow running from either EDA/ or EDA/scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ALL_NUMERIC_COLS, FIGURES_DIR, SOURCE_DATASETS, TABLES_DIR
from src.data_loader import sample_dataset_by_family

DROP_FOR_VETTED = {
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "MIN_TTL",
    "MAX_TTL",
    "L7_PROTO",
    "ICMP_TYPE",
    "ICMP_IPV4_TYPE",
    "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT",
    "PROTOCOL",
    "TCP_FLAGS",
    "CLIENT_TCP_FLAGS",
    "SERVER_TCP_FLAGS",
    "DNS_QUERY_ID",
}


def build_vetted_log(df: pd.DataFrame) -> pd.DataFrame:
    base_cols = [c for c in ALL_NUMERIC_COLS if c not in DROP_FOR_VETTED]
    X = df[base_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()
    for col in X.columns:
        v = X[col].to_numpy(dtype=np.float64)
        X[col] = np.sign(v) * np.log1p(np.abs(v))
    proto = pd.to_numeric(df["PROTOCOL"], errors="coerce").fillna(-1).astype(np.int64)
    tcp = pd.to_numeric(df["TCP_FLAGS"], errors="coerce").fillna(0).astype(np.int64)
    X["is_tcp"] = (proto == 6).astype(np.float64)
    X["is_udp"] = (proto == 17).astype(np.float64)
    X["flag_syn"] = ((tcp & 2) > 0).astype(np.float64)
    X["flag_ack"] = ((tcp & 16) > 0).astype(np.float64)
    X["flag_fin"] = ((tcp & 1) > 0).astype(np.float64)
    X["flag_rst"] = ((tcp & 4) > 0).astype(np.float64)
    X["flag_psh"] = ((tcp & 8) > 0).astype(np.float64)
    return X


def wasserstein_1d(a: np.ndarray, b: np.ndarray) -> float:
    a_s = np.sort(a)
    b_s = np.sort(b)
    all_v = np.sort(np.concatenate([a_s, b_s]))
    cdf_a = np.searchsorted(a_s, all_v, side="right") / len(a_s)
    cdf_b = np.searchsorted(b_s, all_v, side="right") / len(b_s)
    return float(np.sum(np.abs(cdf_a - cdf_b)[:-1] * np.diff(all_v)))


def mean_pairwise_w1(X: np.ndarray, ds_ids: np.ndarray, cols: list[str]) -> float:
    vals = []
    for j in range(len(cols)):
        for a, b in combinations(range(len(SOURCE_DATASETS)), 2):
            xa = np.clip(X[ds_ids == a, j], -10, 10)
            xb = np.clip(X[ds_ids == b, j], -10, 10)
            vals.append(wasserstein_1d(xa, xb))
    return float(np.mean(vals))


def eval_domain_acc(X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    lr_accs, lgb_accs = [], []
    X_clip = np.clip(X, -20, 20)
    for tr, va in skf.split(X_clip, y):
        lr = LogisticRegression(max_iter=500, n_jobs=-1)
        lr.fit(X_clip[tr], y[tr])
        lr_accs.append(accuracy_score(y[va], lr.predict(X_clip[va])))

        clf = lgb.LGBMClassifier(
            n_estimators=120, learning_rate=0.08, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1
        )
        clf.fit(X_clip[tr], y[tr])
        lgb_accs.append(accuracy_score(y[va], clf.predict(X_clip[va])))
    return float(np.mean(lr_accs)), float(np.mean(lgb_accs))


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CHECK #6: POOLED vs PER-DOMAIN FEATURE SCALING SHIFT AUDIT")
    print(f"Datasets: {SOURCE_DATASETS}  (chance = 33.3%)")
    print("=" * 80)

    frames = []
    for name in SOURCE_DATASETS:
        s = sample_dataset_by_family(name, max_per_family=12_000, per_chunk_cap=2_000)
        frames.append(s[s["family"] == "Benign"].copy())
    df = pd.concat(frames, ignore_index=True)
    min_n = int(df["dataset"].value_counts().min())
    df = (
        df.groupby("dataset", group_keys=False)[df.columns.tolist()]
        .apply(lambda g: g.sample(n=min_n, random_state=42))
        .reset_index(drop=True)
    )
    print(f"\nBalanced Benign pool: {len(df):,} rows ({min_n:,}/dataset)")

    X_df = build_vetted_log(df)
    cols = list(X_df.columns)
    X_raw = X_df.to_numpy(dtype=np.float64)
    ds_to_id = {n: i for i, n in enumerate(SOURCE_DATASETS)}
    y = df["dataset"].map(ds_to_id).to_numpy()

    # 1. Pooled log1p + RobustScaler
    X_pooled_rs = RobustScaler().fit_transform(X_raw)

    # 2. Per-domain log1p + RobustScaler (full benign slice)
    X_per_rs = np.zeros_like(X_raw)
    for i in range(len(SOURCE_DATASETS)):
        m = y == i
        X_per_rs[m] = RobustScaler().fit_transform(X_raw[m])

    # 3. Per-domain log1p + QuantileTransformer (normal output = rank-Gauss)
    X_per_qt = np.zeros_like(X_raw)
    for i in range(len(SOURCE_DATASETS)):
        m = y == i
        qt = QuantileTransformer(n_quantiles=min(500, int(m.sum())), output_distribution="normal", random_state=42)
        X_per_qt[m] = qt.fit_transform(X_raw[m])

    # 4. Small-sample sensitivity for per-domain RobustScaler (fit on 100 / 500 / 2000 benign flows)
    rows = []
    for label, X_mat in [
        ("pooled_log1p_RobustScaler", X_pooled_rs),
        ("per_domain_log1p_RobustScaler_full", X_per_rs),
        ("per_domain_log1p_QuantileNormal_full", X_per_qt),
    ]:
        w1 = mean_pairwise_w1(X_mat, y, cols)
        lr_a, lgb_a = eval_domain_acc(X_mat, y)
        rows.append({
            "method": label,
            "mean_pairwise_w1": round(w1, 4),
            "logreg_domain_acc": round(lr_a, 4),
            "lgbm_domain_acc": round(lgb_a, 4),
        })

    for n_fit in [100, 500, 2000]:
        if n_fit > min_n:
            continue
        rng = np.random.RandomState(42)
        X_small = np.zeros_like(X_raw)
        for i in range(len(SOURCE_DATASETS)):
            m = y == i
            idxs = np.where(m)[0]
            fit_idx = rng.choice(idxs, size=n_fit, replace=False)
            rs = RobustScaler().fit(X_raw[fit_idx])
            X_small[m] = rs.transform(X_raw[m])
        w1 = mean_pairwise_w1(X_small, y, cols)
        lr_a, lgb_a = eval_domain_acc(X_small, y)
        rows.append({
            "method": f"per_domain_RobustScaler_n{n_fit}",
            "mean_pairwise_w1": round(w1, 4),
            "logreg_domain_acc": round(lr_a, 4),
            "lgbm_domain_acc": round(lgb_a, 4),
        })

    df_res = pd.DataFrame(rows)
    out_csv = TABLES_DIR / "scaling_shift_audit.csv"
    df_res.to_csv(out_csv, index=False)

    print("\n" + "=" * 80)
    print("SCALING SHIFT COMPARISON (lower W1 & lower domain acc = more invariant)")
    print(df_res.to_string(index=False))

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    short_lbl = [m.replace("per_domain_", "per_dom_").replace("RobustScaler", "RS").replace("QuantileNormal", "QN") for m in df_res["method"]]
    y_pos = np.arange(len(df_res))

    axes[0].barh(y_pos, df_res["mean_pairwise_w1"], color="#1b9e77")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(short_lbl, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean Pairwise 1-Wasserstein (Benign)")
    axes[0].set_title("Cross-Dataset Benign Shift (W1)")

    w = 0.35
    axes[1].barh(y_pos - w / 2, df_res["logreg_domain_acc"], height=w, label="LogisticRegression", color="#4c72b0")
    axes[1].barh(y_pos + w / 2, df_res["lgbm_domain_acc"], height=w, label="LightGBM", color="#d95f02")
    axes[1].axvline(1 / 3, color="gray", linestyle="--", label="Chance (33.3%)")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(short_lbl, fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Domain Classifier Accuracy")
    axes[1].set_title("Residual dataset_id Separability")
    axes[1].legend(fontsize=8)

    plt.suptitle("Check #6: Pooled vs Per-Domain Feature Scaling Audit (Benign Flows)", fontsize=12)
    plt.tight_layout()
    fig_path = FIGURES_DIR / "scaling_shift_audit.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)

    print(f"\nSaved: {out_csv}")
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
