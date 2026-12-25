import argparse
import json
import sys
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PHASE2_DIR = Path(__file__).resolve().parent
if str(PHASE2_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR.parent))

from phase2.build_causal_features import (
    apply_log1p,
    compute_causal_features_and_neighbors,
    read_and_sort_dataset,
)
from phase2.config import (
    ALL_MODEL_COLS,
    ARTIFACTS_DIR,
    BLIND_TARGET_DATASET,
    DATASETS,
    K_NEIGHBORS,
    OUTPUT_DIR,
    RESULTS_DIR,
    SCALED_CLIP,
    SINGLE_FLOW_COLS,
)
from phase2.data_utils import SetProtoDataset, compute_nids_metrics, recall_at_fpr
from phase2.memory.dual_bank import DualBankMemory
from phase2.mlflow_utils import init_mlflow, log_artifact_if_exists, log_dict_metrics
from phase2.models.amcl_setproto import AMCLSetProto
from phase2.train_setproto import extract_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="One-shot blind evaluation on locked NF-ToN-IoT-v3 (E8–E10).")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cal_benign_n", type=int, default=2_000, help="Local Benign flows for E9 calibration")
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load frozen scaler & frozen model checkpoint
    scaler = joblib.load(ARTIFACTS_DIR / "pooled_robust_scaler.joblib")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = AMCLSetProto(**ckpt["model_cfg"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    dual_bank = DualBankMemory.from_state_dict(ckpt["dual_bank"])
    frozen_thr = float(ckpt["threshold_1pct"])

    # 2. Load & causally preprocess locked NF-ToN-IoT-v3 (NO fitting on target!)
    print(f"Evaluating frozen checkpoint on locked target: {BLIND_TARGET_DATASET}")
    df = read_and_sort_dataset(DATASETS[BLIND_TARGET_DATASET])
    df["dataset"] = BLIND_TARGET_DATASET
    df["dataset_id"] = np.int8(3)

    df, nb_idx, nb_log_dt = compute_causal_features_and_neighbors(df, k_neighbors=K_NEIGHBORS)
    df_log = apply_log1p(df)
    x_scaled = scaler.transform(df_log[ALL_MODEL_COLS].to_numpy(dtype=np.float32))
    df_log[ALL_MODEL_COLS] = np.clip(x_scaled, SCALED_CLIP[0], SCALED_CLIP[1]).astype(np.float32)

    for k in range(K_NEIGHBORS):
        df_log[f"nb_idx_{k}"] = nb_idx[:, k].astype(np.int32)
        df_log[f"nb_dt_{k}"] = nb_log_dt[:, k].astype(np.float32)

    flow_bank = df_log[SINGLE_FLOW_COLS].to_numpy(dtype=np.float32)
    ds = SetProtoDataset(df_log, flow_bank)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    out = extract_outputs(model, loader, device, args.amp)
    scores = dual_bank.score(out["z"], out["p_sup"], benign_only=(ckpt["ablation"] == "E6"))
    y_true = out["y_bin"]

    # E8: Blind Zero-Shot (using frozen source threshold)
    e8_metrics = compute_nids_metrics(y_true, scores, threshold=frozen_thr)
    e8_metrics["eval_mode"] = "E8_Blind_Zero_Shot"
    e8_metrics["fpr_at_frozen_thr"] = round(float(((scores >= frozen_thr) & (y_true == 0)).sum() / max((y_true == 0).sum(), 1)), 5)

    # E9: Adapted Transfer (Local Benign Threshold Calibration on earliest N Benign flows, evaluated on remainder)
    ben_indices = np.flatnonzero(y_true == 0)
    cal_idx = ben_indices[: min(args.cal_benign_n, len(ben_indices) // 2)]
    eval_mask = np.ones(len(y_true), dtype=bool)
    eval_mask[cal_idx] = False

    cal_thr = float(np.percentile(scores[cal_idx], 99.0))  # 1% target FPR on local benign anchor
    e9_metrics = compute_nids_metrics(y_true[eval_mask], scores[eval_mask], threshold=cal_thr)
    e9_metrics["eval_mode"] = "E9_Adapted_Transfer_LocalCal"
    e9_metrics["fpr_at_cal_thr"] = round(
        float(((scores[eval_mask] >= cal_thr) & (y_true[eval_mask] == 0)).sum() / max((y_true[eval_mask] == 0).sum(), 1)),
        5,
    )

    # E10: Post-Hoc Breakdown (per Attack, unseen mitm & ransomware, gate weights)
    df_post = pd.DataFrame(
        {
            "Attack": df_log["Attack"].to_numpy(),
            "family": df_log["family"].to_numpy(),
            "y_true": y_true,
            "score": scores,
            "pred_e8": (scores >= frozen_thr).astype(int),
            "pred_e9": (scores >= cal_thr).astype(int),
            "alpha_flow": out["alpha"][:, 0],
            "alpha_set": out["alpha"][:, 1],
            "alpha_ctx": out["alpha"][:, 2],
        }
    )

    e10_rows = []
    for atk, grp in df_post.groupby("Attack"):
        e10_rows.append(
            {
                "Attack": atk,
                "family": grp["family"].iloc[0],
                "count": int(len(grp)),
                "e8_recall_or_tnr": round(float((grp["pred_e8"] == grp["y_true"]).mean()), 5),
                "e9_recall_or_tnr": round(float((grp["pred_e9"] == grp["y_true"]).mean()), 5),
                "mean_score": round(float(grp["score"].mean()), 4),
                "alpha_flow": round(float(grp["alpha_flow"].mean()), 4),
                "alpha_set": round(float(grp["alpha_set"].mean()), 4),
                "alpha_ctx": round(float(grp["alpha_ctx"].mean()), 4),
            }
        )

    e8_e9_csv = RESULTS_DIR / "blind_toniot_e8_e9.csv"
    e10_csv = RESULTS_DIR / "blind_toniot_e10_breakdown.csv"
    pd.DataFrame([e8_metrics, e9_metrics]).to_csv(e8_e9_csv, index=False)
    df_e10 = pd.DataFrame(e10_rows)
    df_e10.to_csv(e10_csv, index=False)
    pr_dir = OUTPUT_DIR / "pr_curves"
    pr_dir.mkdir(parents=True, exist_ok=True)
    np.savez(pr_dir / "AMCL_SetProto_Blind_pr.npz", y_true=y_true, y_score=scores)

    init_mlflow()
    with mlflow.start_run(run_name=f"Blind_ToN_IoT_{args.checkpoint.stem}"):
        mlflow.set_tag("stage", "blind_eval")
        mlflow.log_params({"checkpoint": args.checkpoint.name, "cal_benign_n": args.cal_benign_n})
        log_dict_metrics(e8_metrics, prefix="e8_")
        log_dict_metrics(e9_metrics, prefix="e9_")
        for _, r in df_e10[df_e10["Attack"].isin(["mitm", "ransomware"])].iterrows():
            mlflow.log_metric(f"e10_{r['Attack']}_e8_recall", float(r["e8_recall_or_tnr"]))
            mlflow.log_metric(f"e10_{r['Attack']}_e9_recall", float(r["e9_recall_or_tnr"]))
        log_artifact_if_exists(e8_e9_csv, "blind_eval")
        log_artifact_if_exists(e10_csv, "blind_eval")

    print("\nE8 (Blind Zero-Shot):", json.dumps(e8_metrics, indent=2))
    print("E9 (Adapted Transfer):", json.dumps(e9_metrics, indent=2))
    print("\nE10 (Unseen mitm & ransomware):")
    print(pd.DataFrame(e10_rows).query("Attack in ['mitm', 'ransomware']").to_string(index=False))


if __name__ == "__main__":
    main()
