# Controlled 2×2 Comparison: `SSF` (IEEE INFOCOM 2025) vs. `AMCL-SetProto`

This document records the controlled 2×2 comparison between **`SSF`** (`xinchen930/SSF-Strategic-Selection-and-Forgetting`, IEEE INFOCOM 2025, `AE_classifier` + `InfoNCELoss` + `MSE` + `BCELoss`) and **`AMCL-SetProto`** (`141K` params) under identical training settings (`epochs=50`, `batch_size=256`, `lr=1e-3`, `2:8` few-shot split, `max_per_class=2,500`).

---

## 1. Full 2×2 Results Table

| Preprocessing | Regime | Model | Params | `PR-AUC` | `R@1% FPR` | `Binary F1` | `Known ACC` | `Unseen TPR` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `SSF_MinMax49` | `Within_CICIDS` | `SSF_INFOCOM25` | 4,339 | `0.98018` | `0.23987` | `0.38683` | `0.99400` | `0.16046` |
| `SSF_MinMax49` | `Within_CICIDS` | **`AMCL_SetProto`** | 142,884 | **`0.98425`** | **`0.24089`** | **`0.38816`** | **`0.99738`** | **`0.21514`** |
| `SSF_MinMax49` | `CrossDataset_Z3_UNSW` | `SSF_INFOCOM25` | 4,339 | `0.06926` | `0.00000` | `0.00000` | `0.99004` | `0.00000` |
| `SSF_MinMax49` | `CrossDataset_Z3_UNSW` | **`AMCL_SetProto`** | 142,884 | `0.06415` | **`0.00720`** | **`0.01297`** | `0.99002` | **`0.35938`** |
| `Our_Causal42_RobustScaler` | `Within_CICIDS` | `SSF_INFOCOM25` | 1,725 | **`0.98795`** | `0.26895` | `0.42379` | **`0.99750`** | `0.19210` |
| `Our_Causal42_RobustScaler` | `Within_CICIDS` | **`AMCL_SetProto`** | 140,996 | `0.98348` | **`0.27822`** | **`0.43522`** | `0.99687` | **`0.26414`** |
| `Our_Causal42_RobustScaler` | `CrossDataset_Z3_UNSW` | `SSF_INFOCOM25` | 1,725 | `0.05034` | `0.00135` | `0.00244` | `0.99001` | `0.00135` |
| `Our_Causal42_RobustScaler` | `CrossDataset_Z3_UNSW` | **`AMCL_SetProto`** | 140,996 | **`0.17351`** | **`0.08341`** | **`0.14055`** | `0.99001` | **`0.48590`** |

---

## 2. Key Findings, Causes & Reasons

1. **Why `SSF_INFOCOM25` Collapses Cross-Dataset (`Z3`: `R@1% = 0.0000–0.0014`):**
   - `SSF` uses a tiny single-flow `AE_classifier` (`49→32→16→32→49→1`, `1.7K–4.3K` params) with `MinMaxScaler` and a single binary `Sigmoid` head (`InfoNCE` on binary labels only, no domain alignment, no multi-prototype memory, no concurrent neighbor set).
   - While `SSF` performs well in-domain (`Within_CICIDS` `PR-AUC = 0.980–0.988`), without `CORAL` alignment or `DualBankMemory`, cross-network shift on `Z3` (`NF-UNSW-NB15-v3`) collapses its `R@1%` to **`0.00000`** (`SSF_MinMax49`) and **`0.00135`** (`Our_Causal42`).
2. **Our Preprocessing Improves Both Models:**
   - Switching `SSF` to `Our_Causal42_RobustScaler` boosts `Within_CICIDS` `R@1%` (`0.23987 → 0.26895`) and `Unseen TPR` (`0.16046 → 0.19210`).
3. **`AMCL-SetProto` + Our Preprocessing Wins on Unseen & Cross-Dataset (`Z3`):**
   - **`Within_CICIDS`:** `R@1% = 0.27822`, `Binary F1 = 0.43522`, and **`Unseen TPR = 0.26414`** (**+37.5%** over `SSF` `0.19210`).
   - **`CrossDataset_Z3_UNSW`:** **3.4× higher `PR-AUC`** (`0.17351` vs. `0.05034`), **61.8× higher `R@1%`** (`0.08341` vs. `0.00135`), and **`Unseen TPR = 0.48590`** (vs. `0.00135`) at `99.00%` Known Benign ACC.

**Raw CSV & MLflow:**
- [ssf_vs_amcl_2x2_seed42.csv](../outputs/results/ssf_vs_amcl_2x2_seed42.csv)
- MLflow UI: `mlflow ui --backend-store-uri sqlite:///phase2/outputs/mlflow.db --port 5000`
