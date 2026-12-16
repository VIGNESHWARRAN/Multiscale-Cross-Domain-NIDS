import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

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


def build_vetted_features(df: pd.DataFrame, apply_log: bool = False) -> pd.DataFrame:
    """Build vetted cross-dataset candidate features (no structural leaks or artifacts)."""
    base_cols = [c for c in ALL_NUMERIC_COLS if c not in DROP_FOR_VETTED]
    X = df[base_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()

    if apply_log:
        for col in X.columns:
            vals = X[col].to_numpy(dtype=np.float64)
            X[col] = np.sign(vals) * np.log1p(np.abs(vals))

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


def eval_domain_classifier(X: pd.DataFrame, y: np.ndarray, label: str) -> tuple[list[dict], pd.Series]:
    """3-fold CV evaluating how easily models identify dataset_id from Benign flows."""
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    lr_accs, lgb_accs, lgb_f1s = [], [], []
    feat_imp = np.zeros(X.shape[1], dtype=np.float64)
    X_np = X.to_numpy(dtype=np.float64)

    for tr, va in skf.split(X_np, y):
        # Logistic Regression (linear separability check)
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(X_np[tr])
        Xva_s = scaler.transform(X_np[va])
        lr = LogisticRegression(max_iter=500, n_jobs=-1)
        lr.fit(Xtr_s, y[tr])
        lr_accs.append(accuracy_score(y[va], lr.predict(Xva_s)))

        # LightGBM (non-linear / multivariate shortcut check)
        clf = lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.08,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(X_np[tr], y[tr])
        preds = clf.predict(X_np[va])
        lgb_accs.append(accuracy_score(y[va], preds))
        lgb_f1s.append(f1_score(y[va], preds, average="macro"))
        feat_imp += clf.booster_.feature_importance(importance_type="gain")

    feat_imp /= skf.get_n_splits()
    imp_pct = pd.Series(100.0 * feat_imp / max(feat_imp.sum(), 1e-12), index=X.columns).sort_values(ascending=False)

    results = [
        {"feature_set": label, "model": "LogisticRegression", "n_features": X.shape[1], "accuracy": round(float(np.mean(lr_accs)), 4), "macro_f1": np.nan},
        {"feature_set": label, "model": "LightGBM", "n_features": X.shape[1], "accuracy": round(float(np.mean(lgb_accs)), 4), "macro_f1": round(float(np.mean(lgb_f1s)), 4)},
    ]
    return results, imp_pct


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CHECK #1: MULTIVARIATE BENIGN DOMAIN-SHIFT CLASSIFIER AUDIT")
    print(f"Datasets: {SOURCE_DATASETS}  (random chance = {100.0 / len(SOURCE_DATASETS):.1f}%)")
    print("=" * 80)

    # Sample Benign flows evenly across the 3 source datasets
    frames = []
    for name in SOURCE_DATASETS:
        df_s = sample_dataset_by_family(name, max_per_family=15_000, per_chunk_cap=2_000)
        df_ben = df_s[df_s["family"] == "Benign"].copy()
        frames.append(df_ben)
    df = pd.concat(frames, ignore_index=True)

    # Balance Benign sample size exactly across all 3 datasets
    min_n = int(df["dataset"].value_counts().min())
    df = (
        df.groupby("dataset", group_keys=False)
        .apply(lambda g: g.sample(n=min_n, random_state=42))
        .reset_index(drop=True)
    )
    print(f"\nBalanced Benign pool: {len(df):,} rows ({min_n:,} per dataset)")

    ds_to_id = {name: i for i, name in enumerate(SOURCE_DATASETS)}
    y = df["dataset"].map(ds_to_id).to_numpy()

    X_raw = df[ALL_NUMERIC_COLS].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_vetted = build_vetted_features(df, apply_log=False)
    X_vetted_log = build_vetted_features(df, apply_log=True)

    all_results = []
    for label, X_mat in [
        ("all_49_raw", X_raw),
        ("vetted_behavioral", X_vetted),
        ("vetted_log1p", X_vetted_log),
    ]:
        res, imp = eval_domain_classifier(X_mat, y, label)
        all_results.extend(res)
        if label == "vetted_log1p":
            imp_vetted = imp
        if label == "all_49_raw":
            imp_raw = imp

    # Iterative pruning check: drop top 5 / top 10 most dataset-identifying features from vetted_log1p
    for k in [5, 10, 15]:
        drop_k = imp_vetted.head(k).index.tolist()
        X_pruned = X_vetted_log.drop(columns=drop_k)
        res, _ = eval_domain_classifier(X_pruned, y, f"vetted_log1p_minus_top{k}")
        all_results.extend(res)

    df_res = pd.DataFrame(all_results)
    df_imp = pd.DataFrame(
        {
            "feature": imp_vetted.index,
            "gain_pct_vetted_log1p": imp_vetted.values.round(3),
        }
    )

    p_res = TABLES_DIR / "domain_shift_classifier_results.csv"
    p_imp = TABLES_DIR / "domain_shift_feature_importance.csv"
    df_res.to_csv(p_res, index=False)
    df_imp.to_csv(p_imp, index=False)

    print("\n" + "=" * 80)
    print("DOMAIN-CLASSIFIER ACCURACY (lower = more domain-invariant; chance = 0.3333)")
    print(df_res.to_string(index=False))

    print("\n" + "=" * 80)
    print("TOP 15 DATASET-FINGERPRINTING FEATURES (INSIDE VETTED BENIGN FLOWS)")
    print(df_imp.head(15).to_string(index=False))

    print("\n" + "=" * 80)
    print("TOP 10 DATASET-FINGERPRINTING FEATURES (RAW 49 FEATURES, BEFORE PRUNING)")
    print(imp_raw.head(10).round(3).to_string())

    # Plot top 15 vetted feature importances
    fig, ax = plt.subplots(figsize=(10, 6))
    top15 = df_imp.head(15)
    ax.barh(top15["feature"], top15["gain_pct_vetted_log1p"], color="#d95f02")
    ax.invert_yaxis()
    ax.set_xlabel("% of Total LightGBM Gain (Benign dataset_id Prediction)")
    ax.set_title("Check #1: Top Multivariate Dataset-Fingerprinting Features (After Dropping Artifacts)")
    plt.tight_layout()
    fig_path = FIGURES_DIR / "domain_shift_classifier_importance.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)

    print(f"\nSaved: {p_res}")
    print(f"Saved: {p_imp}")
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
