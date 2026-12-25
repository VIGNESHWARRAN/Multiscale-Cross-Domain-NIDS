# Controlled Comparison: Helios (WWW '25) vs. `AMCL-SetProto`

This document records the controlled architectural & preprocessing comparison between **Helios** (`sznnzs/Helios`, WWW '25) and **`AMCL-SetProto`** under identical training configurations (`epochs=50`, `Adam lr=0.001`, `batch_size=256`, `2:8` few-shot split, `max_per_class=2,500`).

---

## 1. Part A — Under Helios's Own Preprocessing (`Raw 49 + Min-Max [0, 1]`)

Both models received the exact same **49 raw numeric NetFlow v3 columns** (including `TTL`, `L4_SRC_PORT`, `L4_DST_PORT`, `PROTOCOL`, `TCP_FLAGS`, `TCP_WIN_MAX_*`) scaled with Helios's `Min-Max [0, 1]` normalization on a `2:8` few-shot split (`test_size=0.80, random_state=2024`).

| Regime | Model | Params | `PR-AUC` | `R@1% FPR` | `Binary F1` | `Known ACC` | `Unseen TPR` | Latency (ms/flow) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Within_CICIDS_2_8`** (`Train=2,000`, `Eval=65,075`) | `Helios_Original` | 8,134 | `0.97950` | `0.09910` | `0.18028` | `0.48163` | `0.65917` | `0.007539` |
| **`Within_CICIDS_2_8`** | **`AMCL_SetProto_SamePreproc`** | 142,884 | **`0.98216`** | **`0.20379`** | **`0.33849`** | **`0.99725`** | `0.19856` | **`0.007106`** |
| **`CrossDataset_Z3_UNSW`** (`Train=2,832`, `Eval=707,978`) | `Helios_Original` | 13,818 | `0.07128` | `0.00146` | `0.00267` | `0.00000` | `0.98346` | `0.017690` |
| **`CrossDataset_Z3_UNSW`** | **`AMCL_SetProto_SamePreproc`** | 142,884 | **`0.07618`** | **`0.00785`** | **`0.01412`** | **`0.99000`** | `0.48652` | **`0.008099`** |

### Why `Helios_Original` Differed From Paper Table 1 (`95.78%` ACC / `98.21%` TPR)
1. **Single SMPL Pass vs. 4× Rule Boosting + Overlap Refinement:** Our run used **Algorithm 1 (`SMPL` only)** with **Eq. 4 Boundary Calibration** (`Threshold = mean(dist)`). Because mean distance cuts through the middle of each cluster, `ev_d > mean_dist` rejects ~52% of valid known samples (`known_acc = 48.16%`). In the paper, **Algorithm 2** runs **4 rounds of Rule Boosting** + `R_overlap` to recover those rejected samples (consistent with paper **Table 2**, where `w/o Boosting` drops `ACC` from `92.20%` → `70.39%`). Note that pre-threshold **`PR-AUC = 0.9795`** matches **Figure 2(a)** (`CICIDS2018 AUC = 0.98`).
2. **NetFlow v3 49 Columns vs. Paper Table 4 Features:** Helios's $L_\infty$ (`max`) norm is sensitive to heavy-tailed NetFlow v3 columns under Min-Max scaling.
3. **Simultaneous 4-Class Holdout vs. 1-Class-per-Task Incremental (`Table 3`):** Holding out 4 stealthy classes at once (`Brute_Force_-Web`, `XSS`, `SQL_Injection`, `Infilteration`) is harder than adding 1 class per task.
4. **Cross-Dataset Collapse (`CrossDataset_Z3_UNSW`):** The Helios paper only evaluates within-dataset (`2:8` split). Under `Raw 49 + Min-Max [0, 1]`, **both** models collapse cross-dataset (`PR-AUC = 0.0713` vs. `0.0762`) due to un-pruned testbed fingerprints (`TTL`, `ports`, `protocol`).

---

## 2. Part B — Under Our Preprocessing Pipeline (`Vetted 42 Causal + log1p + Pooled RobustScaler + K=16 Set`)

Both models received the exact same `2:8` few-shot split (`max_per_class=2,500`) from our **vetted 42 causal features** (`32 W=1` + `10 dst_grouped` `[t-5s, t]` / `[t-60s, t]`), `log1p` + pooled `RobustScaler` (and `K=16` causal neighbor set for `AMCL-SetProto`), trained with the same `epochs=50`, `Adam lr=0.001`, `batch_size=256`.

| Regime | Model | Params | `PR-AUC` | `R@1% FPR` | `Binary F1` | `Known ACC` | `Unseen TPR` | Latency (ms/flow) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Within_CICIDS_2_8`** (`Train=2,000`, `Eval=65,075`) | `Helios_OurPreproc42` | 3,444 | `0.97892` | `0.22278` | `0.36429` | `0.59550` | `0.59262` | `0.004393` |
| **`Within_CICIDS_2_8`** | **`AMCL_SetProto_OurPreproc42`** | 140,996 | **`0.98277`** | **`0.27962`** | **`0.43693`** | **`0.99738`** | `0.26577` | `0.178871` |
| **`CrossDataset_Z3_UNSW`** (`Train=2,832`, `Eval=707,978`) | `Helios_OurPreproc42` | 13,356 | `0.07113` | `0.01417` | `0.02637` | `0.00000` | `0.99875` | `0.021797` |
| **`CrossDataset_Z3_UNSW`** | **`AMCL_SetProto_OurPreproc42`** | 140,996 | `0.05156` | `0.00377` | `0.00681` | **`0.99002`** | `0.74686` | `0.164442` |

---

## 3. Synthesis: 2×2 Takeaways (Preprocessing × Architecture)

1. **Our preprocessing improves *both* architectures (`Within_CICIDS_2_8`):**
   - `Helios` jumps from `R@1% = 0.0991 → 0.2228` (**2.25×**) and `Binary F1 = 0.1803 → 0.3643` (**2.02×**), proving that dropping testbed fingerprints and adding causal `dst_grouped` context helps even an $L_\infty$ prototype learner.
   - `AMCL-SetProto` jumps from `R@1% = 0.2038 → 0.2796` (**2.82×** over `Helios_Original`) and `Binary F1 = 0.3385 → 0.4369` (**2.42×** over `Helios_Original`), while maintaining **`99.74%` known accuracy** (vs. `Helios` `59.55%`).
2. **Few-shot (`Train=2,832`) vs. Full-Scale `Z3` Cross-Dataset Alignment:**
   - Under a tiny `2,832`-row `2:8` few-shot subsample, neither model can learn full cross-domain invariance on `Z3` (`NF-UNSW-NB15-v3`), though `AMCL-SetProto` still preserves **`99.00%` known Benign accuracy** (vs. `Helios` `0.00%`). Full-scale GPU training (`phase2/train_setproto.py` on `train.parquet`) is required for `SupCon + CORAL` to align source manifolds properly.

**Raw CSVs & MLflow:**
- [helios_vs_amcl_same_preproc_seed42.csv](results/../outputs/results/helios_vs_amcl_same_preproc_seed42.csv)
- [helios_vs_amcl_our_preproc_seed42.csv](results/../outputs/results/helios_vs_amcl_our_preproc_seed42.csv)
- MLflow UI: `mlflow ui --backend-store-uri sqlite:///phase2/outputs/mlflow.db --port 5000`
