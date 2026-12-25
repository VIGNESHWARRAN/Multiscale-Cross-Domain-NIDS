import argparse
import json
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PHASE2_DIR = Path(__file__).resolve().parent
if str(PHASE2_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR.parent))

from phase2.config import (
    CHECKPOINTS_DIR,
    LOSS_CFG,
    MEMORY_CFG,
    MODEL_CFG,
    OUTPUT_DIR,
    PARQUET_DIR,
    RESULTS_DIR,
)
from phase2.data_utils import SetProtoDataset, compute_nids_metrics, recall_at_fpr, set_seed
from phase2.losses import CORALLoss, FocalLoss, SupConLoss, gate_diversity_loss
from phase2.memory.dual_bank import DualBankMemory
from phase2.mlflow_utils import init_mlflow, log_artifact_if_exists, log_dict_metrics
from phase2.models.amcl_setproto import AMCLSetProto


def extract_outputs(
    model: AMCLSetProto,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> dict[str, np.ndarray]:
    model.eval()
    zs, ps, alphas, ys, fams = [], [], [], [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for x_flow, x_ctx, s_t, pad_mask, y_bin, y_fam, _ in loader:
            x_flow = x_flow.to(device, non_blocking=True)
            x_ctx = x_ctx.to(device, non_blocking=True)
            s_t = s_t.to(device, non_blocking=True)
            pad_mask = pad_mask.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                out = model(x_flow, x_ctx, s_t, pad_mask)
            zs.append(out["z"].cpu().numpy())
            ps.append(out["p_sup"].cpu().numpy())
            alphas.append(out["alpha"].cpu().numpy())
            ys.append(y_bin.numpy())
            fams.append(y_fam.numpy())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n_total = sum(len(y) for y in ys)
    return {
        "z": np.vstack(zs),
        "p_sup": np.concatenate(ps),
        "alpha": np.vstack(alphas),
        "y_bin": np.concatenate(ys).astype(np.int32),
        "y_fam": np.concatenate(fams).astype(np.int32),
        "latency_ms_per_flow": elapsed_ms / max(n_total, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AMCL-SetProto (ablations E3–E7).")
    parser.add_argument("--ablation", type=str, default="E7", choices=["E3", "E4", "E5", "E6", "E7"])
    parser.add_argument("--protocol", type=str, default="full", choices=["full", "Z1", "Z2", "Z3"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_train_rows", type=int, default=0, help="Optional cap for fast CPU runs")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_train = pd.read_parquet(PARQUET_DIR / "train.parquet")
    df_val = pd.read_parquet(PARQUET_DIR / "val.parquet")
    flow_bank = np.load(PARQUET_DIR / "flow_bank.npy")

    if args.protocol == "Z1":
        df_train = df_train[df_train["z1_mask"]].reset_index(drop=True)
        df_val = df_val[df_val["z1_mask"] | (df_val["Label"] == 0)].reset_index(drop=True)
    elif args.protocol == "Z2":
        df_train = df_train[df_train["z2_mask"]].reset_index(drop=True)
        df_val = df_val[
            df_val["z2_mask"] | ((df_val["dataset"] == "NF-UNSW-NB15-v3") & (df_val["Label"] == 0))
        ].reset_index(drop=True)
    elif args.protocol == "Z3":
        df_train = df_train[df_train["z3_mask"]].reset_index(drop=True)
        df_val = df_val[df_val["z3_mask"]].reset_index(drop=True)

    if args.max_train_rows > 0 and len(df_train) > args.max_train_rows:
        df_train = df_train.sample(n=args.max_train_rows, random_state=args.seed).reset_index(drop=True)

    tr_ds = SetProtoDataset(df_train, flow_bank)
    va_ds = SetProtoDataset(df_val, flow_bank)

    tr_loader = DataLoader(
        tr_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    tr_eval_loader = DataLoader(
        tr_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = AMCLSetProto(**MODEL_CFG).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"AMCLSetProto params: {n_params:,} | Ablation={args.ablation} | Protocol={args.protocol} | Device={device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    focal_fn = FocalLoss(gamma=LOSS_CFG["focal_gamma"], alpha=LOSS_CFG["focal_alpha"])
    supcon_fn = SupConLoss(temperature=LOSS_CFG["supcon_temp"])
    coral_fn = CORALLoss()

    use_supcon = args.ablation in ("E4", "E5", "E6", "E7")
    use_coral = args.ablation in ("E5", "E6", "E7")

    init_mlflow()
    with mlflow.start_run(run_name=f"AMCL_{args.ablation}_{args.protocol}_seed{args.seed}"):
        mlflow.set_tag("stage", "amcl_setproto")
        mlflow.log_params(
            {
                "ablation": args.ablation,
                "protocol": args.protocol,
                "seed": args.seed,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "n_params": n_params,
                "train_rows": len(df_train),
                "val_rows": len(df_val),
                "use_supcon": use_supcon,
                "use_coral": use_coral,
            }
        )

        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.0
            steps = 0
            for x_flow, x_ctx, s_t, pad_mask, y_bin, y_fam, dom_id in tr_loader:
                x_flow = x_flow.to(device, non_blocking=True)
                x_ctx = x_ctx.to(device, non_blocking=True)
                s_t = s_t.to(device, non_blocking=True)
                pad_mask = pad_mask.to(device, non_blocking=True)
                y_bin = y_bin.to(device, non_blocking=True)
                y_fam = y_fam.to(device, non_blocking=True)
                dom_id = dom_id.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                    out = model(x_flow, x_ctx, s_t, pad_mask)
                    loss = focal_fn(out["logits"], y_bin) + LOSS_CFG["w_gate_reg"] * gate_diversity_loss(out["alpha"])
                    if use_supcon:
                        loss = loss + LOSS_CFG["w_supcon"] * supcon_fn(out["z"], y_fam)
                    if use_coral:
                        ben_mask = y_bin == 0
                        if ben_mask.sum() >= 8:
                            loss = loss + LOSS_CFG["w_coral"] * coral_fn(out["z"][ben_mask], dom_id[ben_mask])

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                total_loss += float(loss.item())
                steps += 1

            avg_loss = total_loss / max(steps, 1)
            mlflow.log_metric("train_loss", avg_loss, step=epoch)
            print(f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f}")

        # Build Dual-Bank Memory on Train embeddings if E6 or E7
        dual_bank = DualBankMemory(**MEMORY_CFG, random_state=args.seed)
        if args.ablation in ("E6", "E7"):
            tr_out = extract_outputs(model, tr_eval_loader, device, args.amp)
            ben_mask = tr_out["y_bin"] == 0
            dual_bank.fit_benign(tr_out["z"][ben_mask])
            if args.ablation == "E7":
                att_mask = tr_out["y_bin"] == 1
                att_fams = df_train["family"].to_numpy()[att_mask]
                dual_bank.fit_attack(tr_out["z"][att_mask], att_fams)

        # Evaluate on Val
        va_out = extract_outputs(model, va_loader, device, args.amp)
        if args.ablation in ("E3", "E4", "E5"):
            scores = va_out["p_sup"]
        elif args.ablation == "E6":
            scores = dual_bank.score(va_out["z"], va_out["p_sup"], benign_only=True)
        else:
            scores = dual_bank.score(va_out["z"], va_out["p_sup"], benign_only=False)

        _, thr_1pct = recall_at_fpr(va_out["y_bin"], scores, 0.010)
        unseen_mask = (va_out["y_bin"] == 1) if args.protocol in ("Z1", "Z2") else None
        metrics = compute_nids_metrics(
            va_out["y_bin"],
            scores,
            threshold=thr_1pct,
            y_family=va_out["y_fam"],
            unseen_mask=unseen_mask,
        )
        mean_alpha = va_out["alpha"].mean(axis=0)
        metrics.update(
            {
                "ablation": args.ablation,
                "protocol": args.protocol,
                "seed": args.seed,
                "n_params": n_params,
                "alpha_flow": round(float(mean_alpha[0]), 4),
                "alpha_set": round(float(mean_alpha[1]), 4),
                "alpha_ctx": round(float(mean_alpha[2]), 4),
                "latency_ms_per_flow": round(float(va_out["latency_ms_per_flow"]), 6),
            }
        )

        ckpt_path = CHECKPOINTS_DIR / f"amcl_{args.ablation}_{args.protocol}_seed{args.seed}.pt"
        torch.save(
            {
                "model_state": model.state_dict(),
                "model_cfg": MODEL_CFG,
                "dual_bank": dual_bank.state_dict(),
                "threshold_1pct": float(thr_1pct),
                "ablation": args.ablation,
                "protocol": args.protocol,
                "seed": args.seed,
            },
            ckpt_path,
        )

        res_path = RESULTS_DIR / f"metrics_{args.ablation}_{args.protocol}_seed{args.seed}.json"
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        if args.protocol == "Z3" and args.ablation == "E7":
            pr_dir = OUTPUT_DIR / "pr_curves"
            pr_dir.mkdir(parents=True, exist_ok=True)
            np.savez(pr_dir / "AMCL_SetProto_Z3_pr.npz", y_true=va_out["y_bin"], y_score=scores)

        log_dict_metrics(metrics)
        log_artifact_if_exists(ckpt_path, "checkpoints")
        log_artifact_if_exists(res_path, "results")

    print("Metrics:", json.dumps(metrics, indent=2))
    print(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
