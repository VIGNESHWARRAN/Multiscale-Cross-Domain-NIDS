# Cross-Dataset NetFlow v3 NIDS (`AMCL-SetProto`)

Exploratory data analysis (EDA) and Phase 2 modeling pipeline for a cross-dataset, domain-general Network Intrusion Detection System (NIDS) built on the NetFlow v3 benchmark datasets (~66.9M flows total).

---

## 1. Datasets & Blind Firewall

Datasets are stored locally under `datasets/` (ignored by Git via `.gitignore`):

| Dataset | Role | Flows | Benign % |
|---|---|---:|---:|
| `NF-CICIDS2018-v3` | Source (Train / Val) | 20,115,529 | 87.07% |
| `NF-UNSW-NB15-v3` | Source (Train / Val + Z3 LODO) | 2,365,424 | 94.60% |
| `NF-BoT-IoT-v3` | Source (balanced/capped in Train) | 16,933,808 | 0.31% |
| `NF-ToN-IoT-v3` | **Locked blind target** | 27,520,260 | 61.02% |

> **Strict Blind Firewall:** `NF-ToN-IoT-v3` is kept completely locked out of feature engineering, scaling, training, and threshold tuning. It is evaluated **once** via `phase2/eval_blind_toniot.py` using a frozen checkpoint and frozen thresholds (including unseen `mitm` and `ransomware` zero-day classes).

---

## 2. Repository Structure

```text
.
├── .gitignore
├── datasets/                              # Local NetFlow v3 CSVs (not tracked in Git)
├── EDA/                                   # Phase 1: 18 empirical findings & verification scripts
│   ├── README.md                          # Detailed EDA findings & architecture rationale
│   ├── src/                               # config.py, data_loader.py (progressive thinning)
│   ├── scripts/                           # 01–16 audit scripts
│   └── outputs/                           # figures/ & tables/
└── phase2/                                # Phase 2: AMCL-SetProto & Panel Comparison Suite
    ├── config.py                          # Paths, seeds [42,123,2026], 42-feature schema, hyperparams
    ├── build_causal_features.py           # Chronological sort, sessionization, causal 5s/60s windows, scaler
    ├── data_utils.py                      # SetProtoDataset (K=16 neighbor gather) & NIDS metrics
    ├── mlflow_utils.py                    # Local SQLite MLflow tracking (phase2/outputs/mlflow.db)
    ├── losses.py                          # FocalLoss, SupConLoss, CORALLoss, gate_diversity_loss
    ├── models/amcl_setproto.py            # AMCL-SetProto (~141K params)
    ├── memory/dual_bank.py                # Dual-Bank Prototype Memory (M_benign + M_attack)
    ├── train_lgbm_baseline.py             # E1 (W=1, 32) & E2 (Causal 42) LightGBM baselines
    ├── train_setproto.py                  # E3–E7 ablations + Z1/Z2/Z3 zero-day protocols
    ├── eval_blind_toniot.py               # One-shot blind evaluation on NF-ToN-IoT-v3 (E8–E10)
    ├── baselines/
    │   ├── run_feature_smote_ablations.py # Block A: F1–F4 (Raw 49, SMOTE, ClassWt, Causal 42)
    │   └── run_paper_baselines.py         # Block B: Hindy (2020), Mchina (2026), ACORN-IDS (2026)
    ├── AMCL_SetProto_Colab.ipynb          # Colab T4 notebook for E1–E10
    └── AMCL_Panel_Comparison_Colab.ipynb  # Colab T4 notebook for full panel comparison
```

---

## 3. Why Our Feature Engineering Beats Raw & Naive Baselines

Our feature pipeline (`phase2/build_causal_features.py`) is built directly from the empirical proofs in [EDA/README.md](EDA/README.md):

| Aspect | Naive / Raw Approach (e.g., F1 Raw-49) | Our Vetted Causal 42-Feature Pipeline | Empirical Reason |
|---|---|---|---|
| **Testbed Artifacts** | Keeps all 49 raw numeric columns (`MIN/MAX_TTL`, `L4_SRC_PORT`, `L4_DST_PORT`, `L7_PROTO`, `TCP_WIN_MAX_*`, `ICMP_*`, sparse `DNS_*`/`FTP_*`). | **Drops 21 leak/fingerprint columns** and keeps **32 vetted `W=1` behavioral features**. | Raw `MIN/MAX_TTL` ($W_1=2.35$), `L4_SRC_PORT` ($W_1=1.28$), and `L4_DST_PORT` encode lab topology & inverted port priors (e.g., port 445 is 0.27% attack in CICIDS vs. 100% in UNSW). |
| **Protocol & TCP Flags** | Uses raw integer `PROTOCOL` (255 values in UNSW) & raw `TCP_FLAGS` bitmask. | Decodes into **4 clean binaries**: `is_tcp`, `is_udp`, `flag_syn`, `flag_ack`. | Raw `PROTOCOL` teaches inverted rules; decoded `flag_syn` ($W_1=0.16$) cuts Benign shift **4.1×** vs. raw `TCP_FLAGS` ($0.65$). |
| **Scaling** | Per-domain `RobustScaler` or `QuantileNormal`. | `log1p` on 28 heavy-tailed cols + **ONE pooled `RobustScaler`** clipped to `[-10, 10]`. | Per-domain `RobustScaler` stamps unique zero-offsets per lab, pushing `dataset_id` separability to **100%** (Finding 14). |
| **Temporal Context** | Single-flow only (`W=1`), fixed buckets (future leakage), or global windows. | **10 strictly causal `dst_grouped` rolling features** over `[t-5s, t]` & `[t-60s, t]` inside `session_id` (`gap > 60s` reset). | Rescues sparse attacks on benign-heavy networks and separates identical `W=1` clones (`FTP-BruteForce` vs. `SlowHTTPTest`: **0.50 → 1.00** accuracy). |
| **Imbalance & Clones** | Train-wide SMOTE (creates synthetic points in sparse regions) or un-capped `BoT-IoT` (99.69% attack). | **Window features computed BEFORE deduplication**; Train-only cap (`BoT-IoT` 50k/attack, max 5,000 exact dupes/session) + Focal/class weights. | Preserves true burst rates (`flow_count`, `dt_cv`) while preventing `BoT-IoT` and synthetic clones from dominating gradients. |

---

## 4. Why Our Architecture (`AMCL-SetProto`) Beats Existing Baselines

All Block B baselines run on the **exact same 42 causal features and chronological/purge splits** for a fair apples-to-apples comparison:

| Model | Architecture | Key Limitation on Cross-Dataset NIDS | How `AMCL-SetProto` Solves It |
|---|---|---|---|
| **LightGBM (E1/E2, F1–F4)** | Axis-aligned GBDT on tabular `W=1` or `42` features. | No learned cross-domain embedding alignment; cannot model concurrent neighbor sets or flag novel zero-days via prototype distance. | Learns an L2-normalized domain-aligned embedding space (`SupCon + CORAL`) + Dual-Bank cosine rejection. |
| **Hindy et al. (2020)** | Symmetric Benign-Only MLP Autoencoder (`42→32→18→32→42`, MSE). | Assumes Benign traffic is unimodal/simple and has zero attack-signature memory; Benign domain shift spikes reconstruction error (high FPR on new networks). | Uses **multi-prototype Benign memory (`K_B=20`)** matching Benign multimodality (Finding 12) + `CORAL` alignment across source domains. |
| **Mchina et al. (2026)** | 1D-CNN Gate + Benign AE + GMM + Energy fusion + sliding-window threshold. | Treats 42 tabular features as a 1D spatial sequence (`Conv1d` assumes local feature adjacency) and lacks concurrent flow-set attention. | Replaces 1D-CNN over arbitrary column order with **`TimeAwareSetAttention`** over actual concurrent neighbor flows (`K=16` within 60s + `log1p(Δt)`). |
| **ACORN-IDS (2026)** | 4-layer MLP CFE (`[256,512,256]`) + `Triplet + MSE` + K-Means pseudo-labels + PCA reconstruction. | Pseudo-labeling relies on raw K-Means clusters (noisy under domain shift) and scores only via global PCA residual on Benign embeddings. | Combines **Supervised Contrastive (`SupCon`)** on canonical families, **Benign `CORAL` alignment**, **Adaptive Context Gate (`α_flow, α_set, α_ctx`)**, and **Dual-Bank Memory (`M_benign` + `M_attack`)**. |

---

## 5. Team Experiment Plan (CPU vs. GPU Laptop Split)

### Step 0: Shared Setup & Artifact Sync (Do Once)
1. **Preprocessing is already run on CPU** (`phase2/build_causal_features.py --seed 42`), producing:
   - `phase2/outputs/parquet/train.parquet` (15,868,449 rows)
   - `phase2/outputs/parquet/val.parquet` (11,117,775 rows)
   - `phase2/outputs/parquet/flow_bank.npy` (`(27,668,252, 32)`)
   - `phase2/outputs/artifacts/pooled_robust_scaler.joblib` & `feature_schema.json`
2. **Copy `phase2/outputs/parquet/` and `phase2/outputs/artifacts/`** to the GPU laptop (or Google Drive) so your friend **skips the long preprocessing step** and starts training immediately.
3. On the GPU laptop, install dependencies (with CUDA PyTorch):
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   pip install polars pyarrow lightgbm scikit-learn imbalanced-learn mlflow matplotlib seaborn joblib
   ```
4. **Clone the external baseline repos** into `phase2/baselines/external/` (ignored by `.gitignore` so they are not pushed to your remote repo):
   ```bash
   mkdir -p phase2/baselines/external
   git clone --depth 1 https://github.com/sznnzs/Helios phase2/baselines/external/helios
   git clone --depth 1 https://github.com/jackwilkie/CLOSR phase2/baselines/external/closr
   git clone --depth 1 https://github.com/xinchen930/SSF-Strategic-Selection-and-Forgetting phase2/baselines/external/ssf
   ```

---

### Workload A — Your Machine (CPU + MLflow Tracking) — **COMPLETED**
All CPU preprocessing and LightGBM baselines/ablations (`seed=42`) are finished and logged to MLflow (`phase2/outputs/mlflow.db`):

1. **E1 & E2 LightGBM Baselines** (`python -u phase2/train_lgbm_baseline.py --seed 42`) — **Done:**
   - `FTP-BruteForce` vs. `SlowHTTPTest` (`141,690` Val rows): `W=1` Acc = `0.7906` → **Causal 42 Acc = `1.0000`**
   - `full` Val: `E1 PR-AUC = 0.9970 (R@1% = 0.9837)` | `E2 PR-AUC = 0.9939 (R@1% = 0.9728)`
   - `Z1` (Stealthy Unseen): `E1 R@1% = 0.0558` → **`E2 R@1% = 0.2170`** (~3.9× gain)
   - `Z2` (Unseen `Scanning/Recon`): `E1 R@1% = 1.0000` | `E2 R@1% = 1.0000`
   - `Z3` (LODO Blind `UNSW-NB15`): `E1 R@1% = 0.0162` | `E2 R@1% = 0.0000` *(proves tree collapse on unseen networks)*
2. **Block A Feature & SMOTE Ablations (F1–F4)** (`python -u phase2/baselines/run_feature_smote_ablations.py --seed 42`) — **Done:**

   | Model | Features | Imbalance | `Val PR-AUC` | `Val R@1%` | `Z1 R@1%` | `Z2 R@1%` | `Z3 PR-AUC` | `Z3 R@1%` |
   |---|---|---|---:|---:|---:|---:|---:|---:|
   | `F1_LGBM_Raw49` | `raw_49` | `none` | 0.99355 | 0.99128 | 0.22461 | 0.99977 | 0.12031 | 0.00000 |
   | `F2_LGBM_W1_SMOTE` | `vetted_32` | `smote_train_only` | 0.99504 | 0.98302 | 0.05730 | 1.00000 | 0.14538 | 0.04271 |
   | `F3_LGBM_W1_ClassWt` | `vetted_32` | `is_unbalance` | 0.99709 | 0.98743 | 0.05377 | 1.00000 | 0.06920 | 0.00019 |
   | `F4_LGBM_Causal42_ClassWt` | `causal_42` | `is_unbalance` | 0.99022 | 0.92716 | **0.20824** | 1.00000 | 0.05117 | 0.00000 |

3. **Launch MLflow UI** to inspect all logged parameters, metrics, and saved artifacts:
   ```bash
   mlflow ui --backend-store-uri sqlite:///phase2/outputs/mlflow.db --port 5000
   ```
   Open `http://127.0.0.1:5000` in your browser.

---

### Workload B — Your Friend's GPU Laptop (PyTorch Models, Ablations & Blind Test)
Your friend runs all GPU-intensive neural experiments (with `--amp` for mixed precision):

1. **Mandatory 4-Point Smoke Verification (`B=32`)** *(verify environment before full runs)*:
   ```bash
   python phase2/baselines/run_paper_baselines.py --smoke --seed 42
   ```
2. **Block B Paper Baselines (Hindy 2020, Mchina 2026, ACORN-IDS 2026)** on `full` & `Z3`:
   ```bash
   python -u phase2/baselines/run_paper_baselines.py --seed 42 --amp
   ```
3. **`AMCL-SetProto` Loss & Memory Ablations (E3–E7)** on `full`:
   ```bash
   python -u phase2/train_setproto.py --ablation E3 --protocol full --seed 42 --epochs 8 --batch_size 2048 --amp
   python -u phase2/train_setproto.py --ablation E4 --protocol full --seed 42 --epochs 8 --batch_size 2048 --amp
   python -u phase2/train_setproto.py --ablation E5 --protocol full --seed 42 --epochs 8 --batch_size 2048 --amp
   python -u phase2/train_setproto.py --ablation E6 --protocol full --seed 42 --epochs 8 --batch_size 2048 --amp
   python -u phase2/train_setproto.py --ablation E7 --protocol full --seed 42 --epochs 8 --batch_size 2048 --amp
   ```
4. **Zero-Day & Stress-Test Protocols (`Z1`, `Z2`, `Z3`) on Full Model (`E7`)**:
   ```bash
   python -u phase2/train_setproto.py --ablation E7 --protocol Z1 --seed 42 --epochs 8 --batch_size 2048 --amp
   python -u phase2/train_setproto.py --ablation E7 --protocol Z2 --seed 42 --epochs 8 --batch_size 2048 --amp
   python -u phase2/train_setproto.py --ablation E7 --protocol Z3 --seed 42 --epochs 8 --batch_size 2048 --amp
   ```
5. **Multi-Seed Robustness (`seeds 123, 2026`)**:
   ```bash
   python -u phase2/train_setproto.py --ablation E7 --protocol full --seed 123 --epochs 8 --batch_size 2048 --amp
   python -u phase2/train_setproto.py --ablation E7 --protocol full --seed 2026 --epochs 8 --batch_size 2048 --amp
   ```
6. **One-Shot Blind Evaluation on Locked `NF-ToN-IoT-v3` (E8–E10)** *(run ONLY once after all source models are frozen)*:
   ```bash
   python -u phase2/eval_blind_toniot.py --checkpoint phase2/outputs/checkpoints/amcl_E7_full_seed42.pt --cal_benign_n 2000 --batch_size 2048 --amp
   ```
   *(And to add blind `NF-ToN-IoT-v3` numbers for Block A & Block B, run them once with `--eval_blind`.)*
7. **Extra External Repo 2×2 Comparisons (Helios WWW '25, CLOSR, & SSF INFOCOM '25 vs. `AMCL-SetProto` — run directly from `phase2/baselines/external/`):**
   - **Full-Scale (`100%` of `train.parquet` / `raw49_train.parquet`) on GPU:**
     ```bash
     python -u phase2/baselines/run_external_2x2_fullscale.py --seed 42 --epochs 10 --batch_size 2048 --amp
     ```
   - **Exact Same-Config (`2:8` few-shot, `epochs=50`, `batch_size=256`, `lr=0.001`) 2×2 runs** *(already run on CPU; optional on GPU to verify)*:
     ```bash
     python -u phase2/baselines/run_helios_vs_amcl_same_preproc.py --seed 42 --epochs 50 --batch_size 256 --lr 0.001
     python -u phase2/baselines/run_helios_vs_amcl_our_preproc.py --seed 42 --epochs 50 --batch_size 256 --lr 0.001
     python -u phase2/baselines/run_closr_vs_amcl_2x2.py --seed 42 --epochs 50
     python -u phase2/baselines/run_ssf_vs_amcl_2x2.py --seed 42 --epochs 50
     ```
   See [HELIOS_COMPARISON_README.md](phase2/baselines/HELIOS_COMPARISON_README.md), [CLOSR_COMPARISON_README.md](phase2/baselines/CLOSR_COMPARISON_README.md), and [SSF_COMPARISON_README.md](phase2/baselines/SSF_COMPARISON_README.md) for the observed 2×2 findings.

> **Alternatively (Google Colab T4):** Open [phase2/AMCL_Panel_Comparison_Colab.ipynb](phase2/AMCL_Panel_Comparison_Colab.ipynb) to run the entire suite and generate `panel_comparison_table.csv` + `panel_pr_curves.png` automatically.

---

## 6. Merging Results & Generating Final Plots

Once your friend sends back `phase2/outputs/results/`, `phase2/outputs/checkpoints/`, and `phase2/outputs/pr_curves/` (or `mlflow.db`), run cell 8 of [AMCL_Panel_Comparison_Colab.ipynb](phase2/AMCL_Panel_Comparison_Colab.ipynb) to produce:
- `phase2/outputs/panel_comparison_table.csv` (unified comparison across F1–F4, Hindy, Mchina, ACORN-IDS, and `AMCL-SetProto`)
- `phase2/outputs/figures/panel_pr_curves.png` (overlaid Precision–Recall curves on **Z3** and **Blind `NF-ToN-IoT-v3`**)

---

## Getting Started (EDA)

See [EDA/README.md](EDA/README.md) for the full Phase 1 findings log. To re-run any EDA script:
```bash
cd EDA
python scripts/01_dataset_inspection.py
```
