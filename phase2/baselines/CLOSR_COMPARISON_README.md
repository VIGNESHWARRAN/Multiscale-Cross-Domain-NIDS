# Controlled 2×2 Comparison: `CLOSR` (`jackwilkie/CLOSR`) vs. `AMCL-SetProto`

This document records the controlled 2×2 comparison between **`CLOSR`** (`jackwilkie/CLOSR`, *"A Novel Contrastive Loss for Zero-Day Network Intrusion Detection"*, `CLOSRMLP [256,256,256]→64` + `CLOSRLoss`) and **`AMCL-SetProto`** (`141K` params) under identical training settings (`epochs=50`, `batch_size=256`, `lr=1e-3`, `2:8` few-shot split, `max_per_class=2,500`).

---

## 1. Full 2×2 Results Table

| Preprocessing | Regime | Model | Params | `PR-AUC` | `R@1% FPR` | `Binary F1` | `Known ACC` | `Unseen TPR` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `CLOSR_ZNorm46` (`dim=45`) | `Within_CICIDS` | `CLOSR_External` | 210,180 | `0.97773` | `0.25402` | `0.40502` | `0.99500` | `0.17594` |
| `CLOSR_ZNorm46` (`dim=45`) | `Within_CICIDS` | **`AMCL_SetProto`** | 142,372 | **`0.98122`** | `0.25149` | `0.40181` | `0.99413` | **`0.20962`** |
| `CLOSR_ZNorm46` (`dim=45`) | `CrossDataset_Z3_UNSW` | `CLOSR_External` | 260,295 | `0.07826` | `0.00829` | `0.01492` | `0.99000` | `0.00829` |
| `CLOSR_ZNorm46` (`dim=45`) | `CrossDataset_Z3_UNSW` | **`AMCL_SetProto`** | 142,372 | **`0.10162`** | **`0.00955`** | **`0.01716`** | **`0.99004`** | **`0.42612`** |
| `Our_Causal42_RobustScaler` | `Within_CICIDS` | `CLOSR_External` | 209,412 | `0.98255` | `0.27610` | `0.43262` | `0.99750` | `0.20000` |
| `Our_Causal42_RobustScaler` | `Within_CICIDS` | **`AMCL_SetProto`** | 140,996 | **`0.98559`** | **`0.27887`** | **`0.43602`** | `0.99738` | **`0.29186`** |
| `Our_Causal42_RobustScaler` | `CrossDataset_Z3_UNSW` | `CLOSR_External` | 259,527 | `0.06411` | `0.02774` | `0.04905` | `0.99003` | `0.02774` |
| `Our_Causal42_RobustScaler` | `CrossDataset_Z3_UNSW` | **`AMCL_SetProto`** | **140,996** | **`0.28498`** | **`0.14279`** | **`0.22913`** | `0.99000` | **`0.91218`** |

---

## 2. Key Findings, Causes & Reasons

1. **Why `CLOSR` Is Much Stronger Than `Hindy2020_AE` — Yet Still Collapses Cross-Dataset (`Z3`):**
   - `CLOSR` is a modern contrastive open-set recognizer (`CLOSRMLP` + `CLOSRLoss`), so in-domain (`Within_CICIDS`) it achieves strong `R@1% = 0.2540–0.2761` and `99.5%–99.8%` known accuracy.
   - **However, on `CrossDataset_Z3_UNSW`**, `CLOSR` collapses (`PR-AUC = 0.064–0.078`, `R@1% = 0.008–0.028`, `Unseen TPR = 0.008–0.028`) for three reasons:
     1. **Single Benign Centroid:** `CLOSR` scores anomalies against **one** mean Benign centroid (`get_centroids`), which fails when Benign traffic is multi-modal (EDA Finding 12).
     2. **No Cross-Domain Alignment:** `CLOSRLoss` has no domain-alignment term (`CORAL`) across source networks, so UNSW-NB15 Benign shifts away from the CICIDS+BoT-IoT Benign centroid.
     3. **No Concurrent Neighbor Set (`K=16`):** `CLOSR` processes each flow independently (`W=1`).

2. **Our Preprocessing Improves Both Models:**
   - Switching `CLOSR` from `CLOSR_ZNorm46` to `Our_Causal42_RobustScaler` boosts `Within_CICIDS` `R@1%` (`0.25402 → 0.27610`), `Unseen TPR` (`0.17594 → 0.20000`), and `Z3` `R@1%` (`0.00829 → 0.02774`, **3.3×**).

3. **`AMCL-SetProto` + Our Preprocessing Dominates on Unseen & Cross-Dataset (`Z3`) With 46% Fewer Params:**
   - On `Within_CICIDS`, `AMCL-SetProto` (`141K` params vs. `CLOSR` `209K`) achieves **`0.98559` `PR-AUC`**, **`0.27887` `R@1%`**, and **`0.29186` `Unseen TPR`** (**+46%** higher than `CLOSR` `0.20000`).
   - On `CrossDataset_Z3_UNSW` (even at `2,832` training rows!), `AMCL-SetProto` beats `CLOSR` by **4.4×** in `PR-AUC` (`0.28498` vs. `0.06411`), **5.1×** in `R@1%` (`0.14279` vs. `0.02774`), **4.7×** in `Binary F1` (`0.22913` vs. `0.04905`), and **32.9×** in `Unseen TPR` (`0.91218` vs. `0.02774`), while keeping **`99.00%` Known Benign ACC**.

---

## 3. Preprocessing & Architecture Differences

| Aspect | `CLOSR` (`jackwilkie/CLOSR`) | `AMCL-SetProto` (`phase2/`) |
|---|---|---|
| **Preprocessing** | Drops `ports`, `protocol`, and all-zero cols + `ZNormaliser` (`StandardScaler`). | Drops **21** shift-audited leak cols, decodes `is_tcp/is_udp/flag_syn/flag_ack`, `log1p` + **pooled `RobustScaler`**, + **10 causal `dst_grouped` (`5s/60s`)** features + **`K=16` neighbor set**. |
| **Architecture** | Single-flow `CLOSRMLP` (`[256,256,256]→64` per-class projection heads, `~210–260K` params). | 3-branch fusion (`ResidualFlowMLP` + `TimeAwareSetAttention` + `f_ctx`) + **Adaptive Context Gate (`α`)** (`~141K` params). |
| **Loss** | `CLOSRLoss` (classwise contrastive margin `1.0`). | `FocalLoss` + `0.3*SupConLoss` + `0.1*CORALLoss(Z_benign)` + `0.01*||α||²`. |
| **Memory & Scoring** | Single centroid per class (`get_centroids`). | **Dual-Bank Multi-Prototype Memory** (`M_benign` $K_B=20$ + `M_attack` $K_A=16$) + `p_sup` + novelty rejection `max(0, τ_B - s_B)`. |

**Raw CSV & MLflow:**
- [closr_vs_amcl_2x2_seed42.csv](../outputs/results/closr_vs_amcl_2x2_seed42.csv)
- MLflow UI: `mlflow ui --backend-store-uri sqlite:///phase2/outputs/mlflow.db --port 5000`
