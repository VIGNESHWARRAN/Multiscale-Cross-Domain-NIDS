import argparse
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

PHASE2_DIR = Path(__file__).resolve().parent
if str(PHASE2_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR.parent))

from phase2.config import (
    ALL_MODEL_COLS,
    CHECKPOINTS_DIR,
    PARQUET_DIR,
    RESULTS_DIR,
    SINGLE_FLOW_COLS,
)
from phase2.data_utils import compute_nids_metrics, recall_at_fpr
from phase2.mlflow_utils import init_mlflow, log_artifact_if_exists, log_dict_metrics


def train_and_eval_lgbm(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    feat_cols: list[str],
    exp_name: str,
    protocol: str,
    seed: int,
) -> tuple[dict, lgb.LGBMClassifier]:
    x_tr = df_tr[feat_cols].to_numpy(dtype=np.float32)
    y_tr = df_tr["Label"].to_numpy(dtype=np.int32)
    x_va = df_va[feat_cols].to_numpy(dtype=np.float32)
    y_va = df_va["Label"].to_numpy(dtype=np.int32)

    clf = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=63,
        subsample_for_bin=100_000,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(x_tr, y_tr)

    t0 = time.perf_counter()
    scores = clf.predict_proba(x_va)[:, 1]
    latency_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(x_va), 1)

    _, thr_1pct = recall_at_fpr(y_va, scores, 0.010)
    unseen_mask = (y_va == 1) if protocol in ("Z1", "Z2") else None
    metrics = compute_nids_metrics(y_va, scores, threshold=thr_1pct, unseen_mask=unseen_mask)
    metrics.update(
        {
            "experiment": exp_name,
            "protocol": protocol,
            "n_features": len(feat_cols),
            "seed": seed,
            "latency_ms_per_flow": round(latency_ms, 6),
        }
    )
    return metrics, clf


def check_ftp_vs_slowhttp(
    df_va: pd.DataFrame,
    clf_e1: lgb.LGBMClassifier,
    clf_e2: lgb.LGBMClassifier,
) -> dict:
    """Mixed-traffic check on NF-CICIDS2018-v3 Val for FTP-BruteForce vs DoS_attacks-SlowHTTPTest."""
    sub = df_va[
        (df_va["dataset"] == "NF-CICIDS2018-v3")
        & (df_va["Attack"].isin(["FTP-BruteForce", "DoS_attacks-SlowHTTPTest"]))
    ]
    if len(sub) == 0:
        return {"n_rows": 0, "e1_recall": None, "e2_recall": None}

    p1 = (clf_e1.predict_proba(sub[SINGLE_FLOW_COLS].to_numpy(dtype=np.float32))[:, 1] >= 0.5).astype(int)
    p2 = (clf_e2.predict_proba(sub[ALL_MODEL_COLS].to_numpy(dtype=np.float32))[:, 1] >= 0.5).astype(int)
    y_true = sub["Label"].to_numpy(dtype=int)

    # Also train a direct 2-class discriminator on Val slice to verify separability
    y_pair = (sub["Attack"] == "FTP-BruteForce").astype(int).to_numpy()
    pair_e1 = lgb.LGBMClassifier(n_estimators=50, random_state=42, verbose=-1).fit(
        sub[SINGLE_FLOW_COLS].to_numpy(dtype=np.float32), y_pair
    )
    pair_e2 = lgb.LGBMClassifier(n_estimators=50, random_state=42, verbose=-1).fit(
        sub[ALL_MODEL_COLS].to_numpy(dtype=np.float32), y_pair
    )
    acc_e1 = accuracy_score(y_pair, pair_e1.predict(sub[SINGLE_FLOW_COLS].to_numpy(dtype=np.float32)))
    acc_e2 = accuracy_score(y_pair, pair_e2.predict(sub[ALL_MODEL_COLS].to_numpy(dtype=np.float32)))

    return {
        "n_rows": int(len(sub)),
        "e1_binary_recall": round(float((p1 == y_true).mean()), 5),
        "e2_binary_recall": round(float((p2 == y_true).mean()), 5),
        "ftp_vs_slowhttp_w1_acc": round(float(acc_e1), 5),
        "ftp_vs_slowhttp_causal_acc": round(float(acc_e2), 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train E1 & E2 LightGBM baselines.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    df_train = pd.read_parquet(PARQUET_DIR / "train.parquet")
    df_val = pd.read_parquet(PARQUET_DIR / "val.parquet")

    init_mlflow()
    all_rows = []
    protocols = {
        "full": (df_train, df_val),
        "Z1": (df_train[df_train["z1_mask"]], df_val[df_val["z1_mask"] | (df_val["Label"] == 0)]),
        "Z2": (df_train[df_train["z2_mask"]], df_val[df_val["z2_mask"] | ((df_val["dataset"] == "NF-UNSW-NB15-v3") & (df_val["Label"] == 0))]),
        "Z3": (df_train[df_train["z3_mask"]], df_val[df_val["z3_mask"]]),
    }

    for proto, (tr_sub, va_sub) in protocols.items():
        m1, clf1 = train_and_eval_lgbm(tr_sub, va_sub, SINGLE_FLOW_COLS, "E1_LGBM_W1", proto, args.seed)
        m2, clf2 = train_and_eval_lgbm(tr_sub, va_sub, ALL_MODEL_COLS, "E2_LGBM_Causal42", proto, args.seed)
        all_rows.extend([m1, m2])
        print(
            f"[{proto}] E1 PR-AUC={m1['pr_auc']:.4f} R@1%={m1['recall_fpr_1.0pct']:.4f} | "
            f"E2 PR-AUC={m2['pr_auc']:.4f} R@1%={m2['recall_fpr_1.0pct']:.4f}"
        )

        for m, clf in [(m1, clf1), (m2, clf2)]:
            with mlflow.start_run(run_name=f"{m['experiment']}_{proto}_seed{args.seed}"):
                mlflow.set_tag("stage", "baseline_lgbm")
                mlflow.log_params({"experiment": m["experiment"], "protocol": proto, "n_features": m["n_features"], "seed": args.seed})
                log_dict_metrics(m)
                if proto == "full":
                    ckpt_p = CHECKPOINTS_DIR / f"lgbm_{'e1' if m['n_features']==32 else 'e2'}_seed{args.seed}.joblib"
                    joblib.dump(clf, ckpt_p)
                    log_artifact_if_exists(ckpt_p, "models")

        if proto == "full":
            ftp_stats = check_ftp_vs_slowhttp(va_sub, clf1, clf2)
            print("FTP-BruteForce vs SlowHTTPTest mixed-traffic check:", ftp_stats)
            ftp_csv = RESULTS_DIR / "ftp_vs_slowhttp_mixed_check.csv"
            pd.DataFrame([ftp_stats]).to_csv(ftp_csv, index=False)
            with mlflow.start_run(run_name=f"FTP_vs_SlowHTTP_Check_seed{args.seed}"):
                mlflow.set_tag("stage", "verification")
                log_dict_metrics(ftp_stats)
                log_artifact_if_exists(ftp_csv, "results")

    df_res = pd.DataFrame(all_rows)
    out_csv = RESULTS_DIR / f"lgbm_baselines_seed{args.seed}.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
