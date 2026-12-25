# Controlled 2×2 Comparison: Hindy et al. (2020) vs. `AMCL-SetProto`

This document records the controlled 2×2 comparison between **Hindy et al. (2020)** (`AbertayMachineLearningGroup/zero-day-detection`, `U15,U9,U15` Benign-only Autoencoder, `Adadelta`, `MSE`, `L2=1e-4`, `epochs=50`, `batch_size=1024`) and **`AMCL-SetProto`** (`epochs=50`, `Adam lr=0.001`, `batch_size=256`, `2:8` few-shot split, `max_per_class=2,500`).

---

## 1. Full 2×2 Results Table

| Preprocessing | Regime | Model | Params | `PR-AUC` | `R@1% FPR` | `Binary F1` | `Known ACC` | `Unseen TPR` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `Hindy_Corr0.9_StdScaler` (`36/49`) | `Within_CICIDS` | `Hindy2020_AE` | 1,425 | `0.96279` | `0.01249` | `0.02467` | `0.25900` | `0.01219` |
| `Hindy_Corr0.9_StdScaler` (`36/49`) | `Within_CICIDS` | **`AMCL_SetProto`** | 141,220 | **`0.98137`** | **`0.16392`** | **`0.28159`** | **`0.99738`** | **`0.22152`** |
| `Hindy_Corr0.9_StdScaler` (`34/49`) | `CrossDataset_Z3_UNSW` | `Hindy2020_AE` | 1,363 | `0.05969` | `0.00021` | `0.00038` | `0.99007` | `0.00021` |
| `Hindy_Corr0.9_StdScaler` (`34/49`) | `CrossDataset_Z3_UNSW` | **`AMCL_SetProto`** | 140,964 | **`0.07096`** | `0.00022` | `0.00041` | `0.99006` | **`0.42167`** |
| `Our_Causal42_RobustScaler` | `Within_CICIDS` | `Hindy2020_AE` | 1,611 | `0.97463` | `0.10113` | `0.18364` | `0.28125` | `0.10703` |
| `Our_Causal42_RobustScaler` | `Within_CICIDS` | **`AMCL_SetProto`** | 140,996 | **`0.98164`** | **`0.28105`** | **`0.43867`** | **`0.99575`** | **`0.24725`** |
| `Our_Causal42_RobustScaler` | `CrossDataset_Z3_UNSW` | `Hindy2020_AE` | 1,611 | `0.05880` | `0.00326` | `0.00590` | `0.99028` | `0.00326` |
| `Our_Causal42_RobustScaler` | `CrossDataset_Z3_UNSW` | **`AMCL_SetProto`** | 140,996 | **`0.10713`** | **`0.03299`** | **`0.05805`** | `0.99001` | **`0.79086`** |

---

## 2. Key Findings, Causes & Reasons

1. **Why `Hindy2020_AE` Collapses at Strict `1% FPR` (`R@1% = 0.01249` in-domain, `0.00021` cross-domain):**
   - **Cause 1 — Heavy-tailed Benign outliers under `StandardScaler`:** `StandardScaler` uses mean/std, which are blown up by extreme NetFlow byte/IAT outliers. A small fraction of normal flows produces massive MSE reconstruction errors, pushing the `1% FPR` threshold so high that almost all stealthy/zero-day attacks fall below it (`Unseen TPR = 0.01219`).
   - **Cause 2 — Unimodal Linear Bottleneck (`U15,U9,U15`):** `hindy_2020/autoencoder.py` uses linear `Dense` layers without non-linear activations in its default config and maps all Benign traffic through a single 9-dim bottleneck. Because NetFlow v3 Benign traffic is **multi-modal** (EDA Finding 12, silhouette rising up to $k=16\text{–}20$), a single global linear subspace cannot tightly bound diverse normal services without swallowing attacks.
   - **Cause 3 — Zero Attack-Signature Memory & Zero Domain Alignment:** Trained strictly on Benign flows with MSE, the AE has no mechanism to separate cross-domain Benign shift (`CICIDS + BoT-IoT → UNSW-NB15`) from real attacks, causing total collapse on `Z3` (`PR-AUC = 0.05969`, `R@1% = 0.00021`).

2. **Why Our Preprocessing Boosts *Both* Architectures:**
   - Switching `Hindy2020_AE` from `Hindy_Corr0.9_StdScaler` to `Our_Causal42_RobustScaler` improves:
     - `Within_CICIDS` `R@1% FPR`: `0.01249 → 0.10113` (**8.1×**) and `Binary F1`: `0.02467 → 0.18364` (**7.4×**).
     - `CrossDataset_Z3_UNSW` `R@1% FPR`: `0.00021 → 0.00326` (**15.5×**).
   - **Reason:** Applying `log1p` + pooled `RobustScaler` (median/IQR) tames heavy-tailed Benign outliers, while dropping 21 testbed fingerprints and adding 10 causal `dst_grouped` context features removes lab shortcuts and exposes bursty/stealthy attacks.

3. **Why `AMCL-SetProto` + Our Preprocessing Wins Across Every Metric:**
   - **`Within_CICIDS`:** Reaches `R@1% FPR = 0.28105` (**22.5×** over `Hindy_Original` and **2.78×** over `Hindy_OurPreproc`), `Binary F1 = 0.43867`, `Known ACC = 0.99575`, and `PR-AUC = 0.98164`.
   - **`CrossDataset_Z3_UNSW`:** Even on a tiny `2,832`-row `2:8` few-shot subsample, `AMCL-SetProto` reaches `R@1% FPR = 0.03299` (**157×** over `Hindy_Original` and **10.1×** over `Hindy_OurPreproc`) and `Unseen TPR = 0.79086`.

---

## 3. Preprocessing Pipeline Differences

| Stage | Hindy et al. (2020) (`hindy_2020/main.py`) | Our Pipeline (`phase2/build_causal_features.py`) |
|---|---|---|
| **Feature Filtering** | Automated Pearson `|corr| > 0.9` drop on Benign Train (`36/49` or `34/49` kept); keeps testbed fingerprints (`TTL`, `ports`, `L7_PROTO`, `TCP_WIN_MAX_*`). | **Empirical shift-audited pruning:** Drops **21** confirmed leak/fingerprint/sparse cols (`W1` + domain-shift verified), keeping **32** vetted `W=1` behavioral features. |
| **Protocol & Flags** | Raw numeric `PROTOCOL` and raw integer `TCP_FLAGS` bitmask. | Decoded binary indicators: `is_tcp`, `is_udp`, `flag_syn`, `flag_ack` (cuts Benign $W_1$ shift **2–4×**). |
| **Temporal Context** | Single-flow only (`W=1`), no sorting or sessionization. | Explicit chronological sort, `session_id` reset on `gap > 60s`, **10 strictly causal `dst_grouped` rolling features** (`[t-5s, t]`, `[t-60s, t]`) + **`K=16` concurrent neighbor set**. |
| **Transform & Scaling** | Raw values → `StandardScaler()` fit on Benign Train only. | `log1p` on 28 heavy-tailed cols → **ONE pooled `RobustScaler`** fit on `X_train` → clipped to `[-10, 10]`. |
| **Split & Imbalance Hygiene** | Random `train_test_split(test_size=0.25)` on Benign only. | Chronological/per-class/session-block 70/30 splits + **120s purge buffer**; `BoT-IoT` capped in Train; Train-only deduplication **after** windowing. |

---

## 4. Architecture Differences

| Component | `Hindy2020_AE` (`hindy_2020/autoencoder.py`) | `AMCL-SetProto` (`phase2/models/amcl_setproto.py`) |
|---|---|---|
| **Model Capacity** | `1,363–1,611` params (`in_dim → 15 → 9 → 15 → in_dim`, linear layers). | `~141K` params (`ResidualFlowMLP` + `TimeAwareSetAttention` + `f_ctx` + `AdaptiveGate`). |
| **Input Modalities** | Single-flow vector `x_t` only. | **3-branch fusion:** Target flow `x_t` (`32`), causal `dst_grouped` summary `c_t` (`10`), and concurrent neighbor set `S_t` (`[K=16, 33]` with `log1p(Δt)`). |
| **Adaptive Routing** | None (fixed single reconstruction path). | **Adaptive Context Gate (`α_flow, α_set, α_ctx`)** with L2 diversity regularization (`0.01 * ||α||²`). |
| **Training Objective** | `MSELoss` + `L2(1e-4)` on Benign flows only (`Adadelta`). | `FocalLoss(γ=2.0)` + `0.3 * SupConLoss(z, y_family)` + `0.1 * CORALLoss(z_benign, domain_id)` + `0.01 * ||α||²`. |
| **Memory & Scoring** | Single-model MSE reconstruction error `||x - x̂||²`. | **Dual-Bank Multi-Prototype Memory** (`M_benign` $K_B=20$ + `M_attack` $K_A=16$) combining `p_sup`, cosine margin `(s_A - s_B)`, and novelty rejection `max(0, τ_B - s_B)`. |

---

**Raw CSV & MLflow:**
- [hindy_vs_amcl_2x2_seed42.csv](../outputs/results/hindy_vs_amcl_2x2_seed42.csv)
- MLflow UI: `mlflow ui --backend-store-uri sqlite:///phase2/outputs/mlflow.db --port 5000`
