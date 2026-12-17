# EDA Notes: Key Doubts & Decisions (NetFlow v3 Cross-Dataset NIDS)

This README tracks important methodological questions, findings, and architecture implications discovered during EDA across the 4 NetFlow v3 datasets:
- `NF-CICIDS2018-v3` (4.03 GB)
- `NF-BoT-IoT-v3` (3.64 GB)
- `NF-UNSW-NB15-v3` (0.55 GB)
- `NF-ToN-IoT-v3` (5.06 GB)

---

## 1. Why does `NF-BoT-IoT-v3` only have ~0.31% Benign traffic?

**Status:** Verified (no column mismatch).

A read-only check of the first 5 rows confirmed `Label == 0` maps cleanly to `Benign`, `PROTOCOL` uses valid IANA values (`6`=TCP, `17`=UDP), and `FLOW_START_MILLISECONDS` is a valid Unix ms timestamp.

- **Cause:** This is a known property of the BoT-IoT family (UNSW Canberra Cyber Range). The dataset was generated with massive automated DoS/DDoS, Reconnaissance, and Theft floods against a small simulated IoT lab with minimal baseline normal traffic (~52k benign out of ~16.9M flows).
- **Architecture & evaluation implication:**
  - **Good for:** Mining/learning attack-pattern diversity (especially volumetric DoS/DDoS & Reconnaissance signatures), *provided you balance/sample it* so it does not overwhelm training with one dataset's testbed artifacts.
  - **Risk:** If you train heavily on `NF-BoT-IoT-v3` without balancing, the model can memorize BoT-IoT's testbed signature as "attack" (huge shortcut/bias) and suffer high false positives on normal enterprise/IoT traffic.
  - **Not ideal for:** Standalone blind real-network evaluation, because ~0.31% benign traffic cannot reliably measure real-world false-positive rate (FPR) or precision.

---

## 2. Are timestamps overlapping, continuous, or full of gaps? How does this affect the model & architecture?

**Status:** Empirically verified on all 4 datasets (~66.9M flows, zero invalid timestamps) via `scripts/02b_timestamp_audit.py` → see **Finding 3** below.

### What happens in real networks and NetFlow v3 captures
1. **Flows overlap in time (always true in networks):**
   - Multiple flows happen concurrently (e.g., Flow A runs `t = 1000–5000 ms`, while Flows B, C, D start at `t = 1005, 1008, 1012 ms`).
   - So `FLOW_START_MILLISECONDS` is **not** strictly increasing in disjoint intervals — intervals `[start, end]` routinely overlap across different hosts/sessions.
2. **Capture sessions have gaps (common in benchmark datasets):**
   - Benchmark datasets are typically captured across multiple scheduled attack days/sessions (e.g., BoT-IoT spans ~35 days across separate attack runs, CICIDS2018 runs across specific weekdays).
   - That means you will often see long **idle gaps** (minutes, hours, or days) between bursts of traffic rather than 24/7 continuous real-world traffic.
3. **CSV row order is NOT guaranteed to be chronological:**
   - Flows are often exported when they expire/terminate or in file-merge order. Always **sort explicitly by `FLOW_START_MILLISECONDS`** before building any temporal window.

### How this affects modeling & architecture planning

| Aspect | If you ignore overlaps/gaps | What to do instead |
|---|---|---|
| **Absolute timestamps (`FLOW_START/END_MILLISECONDS`)** | Huge **data leakage** — the model memorizes capture date/hour/dataset instead of attack behavior. | Never feed raw timestamps into the model. Use them **only** for sorting, splitting, and window aggregation. |
| **Fixed flow-count windows ($W = 10, 25, 50$ flows)** | Can accidentally **bridge across an hours-long gap**, mixing two unrelated sessions into one "burst." | Either break windows when `gap > max_gap_threshold` (session/gap-aware windowing) or compare flow-count windows ($W$) against fixed **time windows** ($\Delta t \in \{1\text{s}, 5\text{s}, 15\text{s}, 60\text{s}\}$). |
| **Fixed time windows ($\Delta t$)** | Gaps produce empty or ultra-sparse windows; overlapping long-lived flows span multiple windows. | Define clear semantics: group flows by `FLOW_START_MILLISECONDS` (or active-interval overlap), and handle empty/low-count windows explicitly rather than forcing fake continuity. |
| **Sequence models (RNN/LSTM/Transformer)** | Treating a global stream across unrelated hosts/gaps as one sentence feeds noisy, non-causal context. | Build **grouped sequences** (e.g., per `IPV4_DST_ADDR` or per session within a gap limit), using **relative inter-flow time** ($\Delta t = t_i - t_{i-1}$, clipped or log-scaled) instead of absolute time. |
| **Train/val/test splitting** | Random row splitting leaks overlapping bursts/attacks into both train and test (inflated scores). | Use **time-based / session-based splits** within source datasets, and keep the target dataset strictly locked for blind cross-dataset testing. |
| **Overlapping concurrent flows** | Single-flow models miss multi-flow cadence (scans, brute force, floods). | Leverage **NetFlow v3 IAT features** (`SRC_TO_DST_IAT_*`, `DST_TO_SRC_IAT_*`) for intra-flow timing **plus** multi-scale window features (flow rate, unique dst ports/IPs, burst variance) for concurrent cross-flow behavior. |

### Next empirical check to run (before freezing windowing design)
Once `02_attack_distribution.py` finishes, add a lightweight timestamp audit on the source datasets to measure:
- Whether CSV rows are already sorted by `FLOW_START_MILLISECONDS` (yes/no + % out-of-order).
- Fraction of overlapping consecutive flow intervals (`start[i] < end[i-1]`).
- Distribution of inter-flow gaps (median, p95, p99, max gap, and count of gaps > 1 min / 1 hr / 1 day).
- Number of distinct capture sessions/days per dataset.

---

## 3. Are `config.py` feature groups final truth or hypotheses?

**Status:** Initial hypotheses only.

Only 6 columns are **structurally** fixed:
- Targets: `Label`, `Attack`
- Identifiers: `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`
- Timestamps: `FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS`

All remaining **49 numeric features** (including `MIN_TTL`, `MAX_TTL`, `L4_*_PORT`, `L7_PROTO`, `DNS_QUERY_ID`, `TCP_WIN_MAX_*`, raw volume/packet counts, and v3 IAT features) are **hypotheses to be tested empirically** via:
1. Mode / unique-value concentration per dataset (detecting testbed fingerprints).
2. Sparsity / zero-inflation & NaN/Inf heatmaps per dataset.
3. Cross-dataset **1-Wasserstein distance** and **KS statistic** (within `Benign` and within shared attack families).
4. Side-by-side distribution proof plots before finalizing which columns to keep, transform, or drop.

---

## 4. Empirical Findings Log

### Finding 1 — `NF-UNSW-NB15-v3` has `255` unique `PROTOCOL` values (vs. 5–6 in the other 3 datasets)
- **Source:** Batch 2 (`02_attack_distribution.py` → `outputs/tables/dataset_summary.csv`).
- **Observed counts of unique `PROTOCOL` values:**
  - `NF-CICIDS2018-v3`: **6**
  - `NF-BoT-IoT-v3`: **5**
  - `NF-ToN-IoT-v3`: **5**
  - `NF-UNSW-NB15-v3`: **255** (nearly the entire 0–255 IP protocol byte range)
- **Why this matters:**
  - This is a concrete cross-dataset distribution difference. If rare/unseen protocol numbers appear strongly associated with certain UNSW-NB15 attacks (e.g., `Exploits` or `Fuzzers`), a model could treat `PROTOCOL` as a dataset/attack shortcut and fail to generalize.
- **Follow-up check (COMPLETED via `scripts/04b_protocol_audit.py`):**
  - **99.81%–99.999%** of all flows in all 3 source datasets are just `TCP (6)`, `UDP (17)`, and `ICMP (1)`.
    - `NF-CICIDS2018-v3`: TCP `61.37%`, UDP `38.29%`, ICMP `0.15%`, Other `0.185%` (**`0.13%` attack**).
    - `NF-UNSW-NB15-v3`: TCP `76.32%`, UDP `23.53%`, ICMP `0.02%`, Other `0.135%` (**`60.08%` attack** — `SCTP(132)`, `IGMP(2)`, `47`, `103`, `33`, `41` are **100% attack**, mostly `Dataset-Specific/Other`!).
    - `NF-BoT-IoT-v3`: TCP `57.27%`, UDP `42.73%`, ICMP `0.006%`, Other `0.001%` (**`0.00%` attack**).
  - **Shortcut-leakage risk proven:** Raw numeric `PROTOCOL` would teach an inverted rule from UNSW-NB15 (*"rare protocol = attack"*) that contradicts CICIDS2018/BoT-IoT (*"rare protocol ≈ 100% Benign"*), causing false positives. Even `ICMP` attack share flips completely (`0.4%` vs `29.2%` vs `99.1%`).
  - **Recommendation:** **Drop raw numeric `PROTOCOL`** (arbitrary integer ordering + 255-value tail). Use only binary `is_tcp` / `is_udp` (or 3-way `{TCP, UDP, Other}`) — or drop `PROTOCOL` entirely in ablation.
  - Full outputs: `outputs/tables/protocol_distribution.csv`, `outputs/tables/protocol_shift_comparison.csv`, `outputs/figures/protocol_tcp_udp_icmp_other.png`.

### Finding 2 — Batch 2 Dataset Realism Summary

| Dataset | Total Flows | Benign % | Attack % | Attack Labels | Unique `PROTOCOL` | Unique `L7_PROTO` | Time Span (days) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NF-CICIDS2018-v3` | 20,115,529 | 87.07% | 12.93% | 14 | 6 | 149 | 16.32 |
| `NF-BoT-IoT-v3` | 16,933,808 | 0.31% | 99.69% | 4 | 5 | 164 | 35.16 |
| `NF-UNSW-NB15-v3` | 2,365,424 | 94.60% | 5.40% | 9 | **255** | 141 | 27.03 |
| `NF-ToN-IoT-v3` | 27,520,260 | 61.02% | 38.98% | 9 | 5 | 133 | 6.03 |

### Finding 3 — Empirical Timestamp Audit (`scripts/02b_timestamp_audit.py`)

| Dataset | Invalid TS | Out-of-Order % | Overlap Prev % | Overlap Any Earlier % | Gap Median (s) | Gap p95 (s) | Gap p99 (s) | Max Gap (hr) | Idle >1m | Idle >1h | Idle >1d | Active/Span Hours | Active % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NF-CICIDS2018-v3` | 0 | 0.00% | 62.45% | **100.00%** | 0.004 | 0.070 | 0.138 | 86.40 | 150 | 12 | 2 | 141 / 391.6 | 36.01% |
| `NF-BoT-IoT-v3` | 0 | 0.24% | **94.44%** | 99.89% | **0.000** | **0.000** | 0.093 | 327.27 | 17 | 7 | 4 | 31 / 843.8 | **3.67%** |
| `NF-UNSW-NB15-v3` | 0 | **14.18%** | 55.03% | 99.94% | 0.013 | 0.100 | 0.152 | **623.97** | 3 | 1 | 1 | 27 / 648.7 | **4.16%** |
| `NF-ToN-IoT-v3` | 0 | 0.00% | 28.09% | 96.09% | 0.000 | 0.038 | 0.231 | 15.15 | 28 | 10 | 0 | 108 / 144.6 | **74.69%** |

**What this proves for architecture & windowing:**
1. **Always sort before windowing:** `NF-UNSW-NB15-v3` has **14.18% out-of-order rows** and `NF-BoT-IoT-v3` has **0.24%**.
2. **Traffic is massively concurrent (overlapping):** `96.1%–100.0%` of flows start while an earlier flow is still active; `NF-BoT-IoT-v3` has `94.44%` consecutive overlap with 0.000s median/p95 inter-start gap (simultaneous automated flood bursts).
3. **Captures are session-based, NOT continuous:**
   - `NF-BoT-IoT-v3` (**3.67%** active hours) and `NF-UNSW-NB15-v3` (**4.16%** active hours, 26-day gap!) are short, isolated capture sessions.
   - `NF-CICIDS2018-v3` (**36.01%**) has **150 gaps > 1 min** and **12 gaps > 1 hr**.
   - `NF-ToN-IoT-v3` (**74.69%**, zero gaps > 1 day) is the **most continuous** of all 4 datasets.
4. **Concrete windowing rule:** Reset/break any fixed flow-count window $W$ whenever `idle_gap > 60s` (or use fixed $\Delta t$ time windows) so windows never bridge across unrelated sessions, and never feed raw `FLOW_START/END_MILLISECONDS` into the model.

### Finding 4 — Canonical Attack-Family Overlap Matrix (`scripts/03_attack_distribution_visualization.py`)

| Dataset | Benign | DoS/DDoS | Scanning/Recon | BruteForce | Web/Injection | Backdoor/Bot | Dataset-Specific | Benign % | General Attack % | General Families |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NF-CICIDS2018-v3` | 17,514,626 | 1,627,316 | 0 | 576,812 | 920 | 395,855 | 0 | 87.07% | 100.00% | 4 / 5 |
| `NF-BoT-IoT-v3` | 51,989 | 15,185,072 | 1,695,132 | 0 | 0 | 0 | 1,615 | 0.31% | 99.99% | 2 / 5 |
| `NF-UNSW-NB15-v3` | 2,237,731 | 5,980 | 17,074 | 0 | 0 | 4,659 | 99,980 | 94.60% | 21.70% | 3 / 5 |
| `NF-ToN-IoT-v3` | 16,792,214 | 4,344,712 | 1,358,977 | 1,594,777 | 3,216,212 | 203,384 | 9,984 | 61.02% | **99.91%** | **5 / 5** |

**Recommended role split (pending confirmation):**
- **Blind target (LOCKED until post-hoc error analysis):** `NF-ToN-IoT-v3`
  - **All 5 / 5 general attack families** present (`99.91%` of its attacks are general cross-network families).
  - **Most continuous capture** (`74.69%` active hours, zero gaps > 1 day) and substantial benign baseline (`16.8M` flows, `61.02%`) for reliable FPR evaluation.
  - Naturally includes `mitm` (`6,013`) and `ransomware` (`3,971`) as **unseen zero-day classes**.
- **Source datasets (used for EDA, feature selection, scale tuning, & training):**
  - `NF-CICIDS2018-v3` — primary realistic enterprise source (`87.07%` benign, `4 / 5` general families).
  - `NF-UNSW-NB15-v3` — secondary source (`94.60%` benign; supplies `Scanning/Recon` + `Backdoor`, but note `78.30%` dataset-specific attacks and `255` unique `PROTOCOL` values).
  - `NF-BoT-IoT-v3` — auxiliary source (**heavily stratified/balanced** so its `15.2M` DoS/DDoS and `1.7M` Recon flows don't overwhelm training or leak testbed artifacts).
- **Coverage check:** Together, the 3 source datasets cover **all 5 / 5 general families** present in `NF-ToN-IoT-v3`.

---

## 5. Why Sample up to `20,000` Rows per Canonical Family in `data_loader.py`?

1. **Memory & Speed:** The 3 source CSVs alone contain **~39.4M rows** (~8.2 GB on disk). Loading all 49 `float64` columns into RAM would require **~15+ GB**, and sorting them repeatedly for exact KS / 1-Wasserstein distances would be very slow. At `20k`/family, the working set is ~100 MB and runs in seconds after scanning.
2. **Statistical Precision (Diminishing Returns):** For 1D distribution metrics (ECDF, KS, 1-Wasserstein, mode %, zero %), sampling error scales as $1/\sqrt{n}$. At $n = 20{,}000$, the 95% ECDF/KS margin of error is already under **~0.01 (1%)** — more than enough to distinguish a strongly shifted feature (`W1 = 0.7–1.5`) from a stable one (`W1 = 0.05–0.25`).
3. **Balanced Comparison:** Without a cap, huge classes like `NF-BoT-IoT-v3`'s `15.2M` `DoS/DDoS` flows would dominate smaller ones like `NF-UNSW-NB15-v3`'s `5,980` `DoS/DDoS` flows.
4. **Full-File Coverage & Progressive Thinning (`(family, Attack)` Sub-Stratification):**
   - **Problem identified:** A fixed per-chunk cap without early thinning either buffers unbounded rows across long files (`41 × 2,000 = 82k` rows) or, if capped early at `20k`, stops sampling dense classes like `Benign` after the first ~25–30% of the file (biasing toward early capture days). Additionally, grouping only by `family` lets high-volume sub-attacks (e.g., `DDOS_attack-HOIC`) drown out low-volume ones (`DoS_attacks-Slowloris`).
   - **Solution implemented:** `sample_dataset_by_family()` now performs **progressive thinning** per `(family, Attack)` key: whenever a buffer reaches `2 * max_per_family`, it randomly halves the buffer and halves `per_chunk_cap` for that key, keeping peak RAM bounded at `O(max_per_family)` while covering every chunk evenly. At the end of the stream, `_allocate_family_budget()` splits `max_per_family` evenly across all observed `Attack` sub-classes in each family (redistributing unused quota from rare attacks).
5. **Caveat:** Ultra-rare values (<0.01% frequency, such as some of `NF-UNSW-NB15-v3`'s 255 rare `PROTOCOL` values) may be missed in a `20k` sample — so exact full-dataset counts belong in streaming scripts (`02_attack_distribution.py`, `02b_timestamp_audit.py`).

### Finding 5 — Empirical Feature Audit Across Source Datasets (`scripts/04_individual_flow_signatures.py`)

Tested **all 49 numeric features equally** on `NF-CICIDS2018-v3` (72,538 rows), `NF-UNSW-NB15-v3` (45,929 rows), and `NF-BoT-IoT-v3` (40,082 rows). `NF-ToN-IoT-v3` remained locked out.

**1. Confirmed high-shift / testbed-artifact features (top of `benign_w1` / `dos_w1`):**
- `L4_SRC_PORT` (`benign_w1 = 1.0726`, `benign_ks = 0.6271`, `dos_w1 = 0.7923`)
- `MIN_TTL` (`benign_w1 = 0.9473`, `dos_w1 = 1.4794`) and `MAX_TTL` (`benign_w1 = 0.9468`, `dos_w1 = 1.4797`)
- `ICMP_TYPE` / `ICMP_IPV4_TYPE` (`benign_w1 = 0.8123`, `zero_gap_pct = 67.16%–67.17%`)
- `L7_PROTO` (`benign_w1 = 0.8135`, `benign_ks = 0.5464`, `zero_gap_pct = 58.81%`)
- `TCP_WIN_MAX_OUT` (`benign_w1 = 0.7969`, `dos_w1 = 1.0446`) and `TCP_WIN_MAX_IN` (`benign_w1 = 0.7288`, `dos_w1 = 1.2149`) — **important surprise:** originally placed in `PROTOCOL_AND_FLAGS_COLS`, but empirically behave like OS/testbed fingerprints.

**2. Raw TCP flag bitmasks also shift heavily across networks:**
- `CLIENT_TCP_FLAGS` (`benign_w1 = 0.8985`, `dos_w1 = 1.2175`) and `TCP_FLAGS` (`benign_w1 = 0.6544`, `dos_w1 = 0.9842`).
- Different OSes and attack tools emit different cumulative integer flag combinations. Rather than feeding raw integer bitmasks, consider decoding individual binary flag indicators (SYN, ACK, FIN, RST, PSH) or testing them in transformed form.

**3. Watch for zero-inflation when reading "most stable" features:**
- Several low-`benign_w1` columns (`DST_TO_SRC_IAT_MIN`, `SRC_TO_DST_IAT_MIN`, `RETRANSMITTED_OUT_BYTES`, `DNS_TTL_ANSWER`, `DNS_QUERY_TYPE`) have `max_mode_pct` of **97.0%–99.99%** (mostly zero). Low Wasserstein distance on a near-constant column means "mostly zero in all datasets," not necessarily high discriminative signal.
- Next check: evaluate **scale-invariant derived ratios** (bytes/pkt, directional asymmetry, retransmission density, IAT CV) and confirm discriminative power across multi-scale windows (`05_multiscale_analysis.py`).

### Finding 5b — 100% Full-Dataset Exact Feature Audit (`scripts/04c_full_dataset_feature_audit.py`)

Streamed **100% of all ~39.4M source rows** across all 49 numeric features (10 batches of 5 columns, sorted chronologically by `FLOW_START_MILLISECONDS`; `NF-ToN-IoT-v3` kept locked). Outputs: `outputs/tables/full_dataset_feature_audit.csv`, `outputs/tables/full_dataset_feature_stats_per_dataset.csv`.

- **Testbed fingerprints confirmed even stronger at 100% scale:** `MIN_TTL` (`benign_w1_full = 2.3482`) and `MAX_TTL` (`2.3295`) jumped from ~`0.95` (sampled) to `>2.3`, alongside `L4_SRC_PORT` (`1.2778`), `IN_PKTS` (`1.1456`), `MIN_IP_PKT_LEN` (`1.1054`), `IN_BYTES` (`0.9159`), `CLIENT_TCP_FLAGS` (`0.8965`), and `ICMP_TYPE` / `ICMP_IPV4_TYPE` (`0.8890`, and `dos_w1_full = 10.1402`).
- **Full-scan catch — `SRC_TO_DST_IAT_MIN` (`benign_w1_full = 1.1716`):** Looked low-shift in the 20k sample (`0.2721`), but across 100% of rows (`zero_gap_pct_full = 87.69%`, `max_mode = 99.94%`) rare extreme values create a large Benign shift.
- **Within-dataset Benign temporal drift (`within_benign_temporal_w1`) is small:** First-half vs. second-half chronological drift stays between `0.0034` and `0.1691` across all 49 features (highest in `L4_SRC_PORT` `0.1691` and `DST_TO_SRC_SECOND_BYTES` `0.1678`), confirming that **cross-network shift (`0.30–2.35`) dominates within-network drift**.
- **Most stable NetFlow v3 features confirmed at 100% scale:** `DST_TO_SRC_IAT_AVG` (`0.3040`), `DST_TO_SRC_IAT_MAX` (`0.3269`), `SRC_TO_DST_IAT_STDDEV` (`0.3302`), `DST_TO_SRC_IAT_STDDEV` (`0.3394`), `DURATION_OUT` (`0.3796`), `SRC_TO_DST_IAT_AVG` (`0.3931`), and `SRC_TO_DST_IAT_MAX` (`0.3981`).

### Finding 6 — Derived Ratios, Decoded TCP Flags & Gap-Aware Multi-Scale Analysis (`scripts/05_multiscale_analysis.py`)

**Part A — Derived ratios vs. raw features (Benign 1-Wasserstein shift across source datasets):**
- **Big win from decoding `TCP_FLAGS` into binary bits:**
  - Raw `TCP_FLAGS`: `benign_w1 = 0.6544`, `dos_ddos_w1 = 0.9842`, `scanning_recon_w1 = 1.1271`
  - **`flag_syn`**: `benign_w1 = 0.1596` (**4.1× lower**), `benign_ks = 0.0797`, `dos_ddos_w1 = 0.3296` (**3.0× lower**)
  - **`flag_ack`**: `benign_w1 = 0.3310` (**2.0× lower**), `benign_ks = 0.1605`
  - By contrast, `flag_psh` (`0.9051`), `flag_rst` (`0.7402`), and `flag_fin` (`0.7334`) shift heavily in Benign traffic.
- **Important surprise — naive ratios did NOT automatically reduce shift:**
  - `retrans_out_ratio` (`1.0429`), `byte_asymmetry` (`0.7574`), `pkt_asymmetry` (`0.7384`), and `retrans_in_ratio` (`0.7296`) shifted **more** in Benign than raw `OUT_BYTES` (`0.3448`), `DST_TO_SRC_IAT_STDDEV` (`0.3495`), `SRC_TO_DST_IAT_STDDEV` (`0.3621`), and `IN_BYTES` (`0.5742`).
  - **Takeaway:** Always verify derived features empirically instead of assuming "ratio = domain-invariant."
- **Best-performing NetFlow v3 timing features in this check:** `DST_TO_SRC_IAT_STDDEV` (`0.3495`) and `SRC_TO_DST_IAT_STDDEV` (`0.3621`) were among the most stable non-binary features overall (and more stable than `src_iat_cv` = `0.4337` / `dst_iat_cv` = `0.4716`).

**Part B — Gap-aware multi-scale temporal separability (Fisher ratio, break on idle gap > 60s):**
- **Multi-flow aggregation strongly boosts bursty attacks:**
  - `NF-CICIDS2018-v3` **`BruteForce`**: `1.07` (`W=1`) → `2.39` (`W=5`) → **`2.57` (`W=10`, peak)** (~2.4× higher).
  - `NF-BoT-IoT-v3` **`DoS/DDoS`**: `0.82` (`W=1`) → `2.22` (`W=5`) → `3.73` (`W=10`) → **`10.16` (`W=25`, peak)** *(caveat: only 15–31 benign windows at `W=25–100`)*.
- **Majority-vote dilution warning (`NF-UNSW-NB15-v3`, 94.6% Benign):**
  - Sparse attacks disappear inside global flow windows as `W` grows (e.g., `Scanning/Recon`: `3,260` flows at `W=1` → `18` majority-attack windows at `W=5` → `0` at `W≥10`).
  - **Architecture implication:** Don't rely on a single large global window. Use a **multi-scale design** (combining `W=1` with `W=5–25`), and prefer **host/destination-grouped windows** (or fraction/any-attack window labels) so rare attacks aren't drowned out by benign traffic.

### Finding 7 — Attack Episode Flow Count, Duration & Single-Flow Size (`scripts/06_attack_size_and_duration.py`)

Exact full-dataset audit across the 3 source datasets (episodes grouped by same `Attack` label separated by `<= 60s` idle gap; `NF-ToN-IoT-v3` remains locked). Full tables: `outputs/tables/attack_episode_stats.csv` and `outputs/tables/canonical_attack_episode_stats.csv`.

**Key cross-dataset observations:**
1. **Same attack family, completely different episode scale across networks:**
   - `DoS/DDoS`: UNSW-NB15 averages **81.9 flows/ep** (90.6 KB/flow), CICIDS2018 averages **77,491 flows/ep** (21.7 KB/flow), BoT-IoT averages **1,380,461 flows/ep** (438 B/flow).
   - `Scanning/Recon`: UNSW-NB15 averages **461.5 flows/ep** (1.9 KB/flow) vs. BoT-IoT **34,594.5 flows/ep** (185 B/flow).
   - `Backdoor/Bot`: UNSW-NB15 averages **22.4 flows/ep** (28.7 s, 34.3 KB/flow) vs. CICIDS2018 **16,494 flows/ep** (3,639.5 s, 1.2 KB/flow).
2. **Visible NetFlow exporter active timeout (~120 s):**
   - `flow_dur_ms_max` repeatedly hits **~120,000–120,999 ms** across all 3 datasets — long-lived flows are automatically sliced by the NetFlow exporter timeout.
3. **Synthetic zero-variance attacks in `NF-CICIDS2018-v3`:**
   - `FTP-BruteForce` (`386,720` flows) and `DoS_attacks-SlowHTTPTest` (`105,550` flows) have **every single flow** at exactly `100 bytes`, `2 packets`, `1 ms` — indistinguishable from each other on single-flow size/duration alone.

**What factors constitute the length of an attack?**
- **Attack mechanism:** Volumetric floods/scans run continuously until stopped; web/exploit/XSS attacks are short, targeted transactions (2–14 flows/ep).
- **Attacker tool & campaign script:** Benchmark datasets run scheduled campaigns (e.g., 1 continuous 5.6-hr `Bot` run vs. 187 short `XSS` bursts).
- **Concurrency & number of attacker/victim hosts:** More bots/targets multiply flow count per second without necessarily extending wall-clock duration.
- **Target response & protocol timeouts:** Dropped/half-open connections keep sockets alive until TCP/HTTP timeout; fast `RST` kills flows in ~1 ms.
- **NetFlow exporter active timeout (~120 s):** Slices any single long-lived connection into ~120s flow records, artificially capping `FLOW_DURATION_MILLISECONDS`.
- **Our episode-gap threshold (`60s`):** Defines when a pause splits one campaign into multiple episodes.

### Finding 8 — Global vs. Destination-Grouped Multi-Scale Test (`scripts/05b_dst_grouped_multiscale.py`)

Compared **global** vs. **destination-grouped (`IPV4_DST_ADDR`)** windows on `W = [1, 5, 10, 25, 64, 128]` and `Δt = [1s, 5s, 15s, 60s, 120s]`. Full results: `outputs/tables/dst_grouped_multiscale_fisher.csv`, `outputs/figures/dst_grouped_vs_global_W.png`, `outputs/figures/dst_grouped_time_windows_dt.png`.

1. **Destination grouping completely rescues sparse attacks on benign-heavy networks (`NF-UNSW-NB15-v3`, 94.6% Benign):**
   - Under **global** `Δt`, `Scanning/Recon` and `Backdoor/Bot` vanished completely (`0` windows) at `Δt = 15s, 60s, 120s`.
   - Under **`dst_grouped`** `Δt`, every attack family remained visible all the way to `120s`:
     - `Scanning/Recon`: `1,772` windows at `Δt = 5s` (Fisher **`0.7947`, peak**), `1,058` at `15s` (`0.7153`), `294` at `60s` (`0.6470`), `180` at `120s` (`0.4895`).
     - `DoS/DDoS`: `615` at `5s` (`0.2623`), `347` at `15s` (`0.2848`), `96` at `60s` (`0.2116`), `61` at `120s` (`0.1642`).
     - `Backdoor/Bot`: `469` at `5s` (`0.2903`), `275` at `15s` (`0.2891`), `107` at `60s` (`0.2324`), `73` at `120s` (`0.2291`).
2. **Global windows achieve higher Fisher ratios on loud/high-volume attacks (`CICIDS2018`, `BoT-IoT`):**
   - `NF-CICIDS2018-v3` `BruteForce`: peaks at `W = 10` (`2.57`) and **`Δt = 60s` (`5.01`)**, dipping at `120s` (`3.91`).
   - `NF-BoT-IoT-v3` `DoS/DDoS`: peaks at **`W = 25` (`10.33`)** and `Δt = 60s–120s` (`12.06–14.12`; caveat: only 19–38 benign windows).
   - *Why `dst_grouped` had lower raw Fisher there:* Splitting benign traffic across 3,324 dst IPs creates thousands of noisy 1-flow benign windows (`24,559` vs `42` global at `Δt = 60s`), raising within-class variance.
3. **Architecture implication (Dual-View Multi-Scale):**
   - **Global context** suppresses background noise for loud/distributed attacks (`BruteForce`, `DDoS`).
   - **Destination-grouped context** preserves sparse/targeted attacks (`Scanning/Recon`, `Backdoor/Bot`) on benign-heavy real networks.
   - **Practical upper limit confirmed:** **`W <= 64–128`** and **`Δt <= 60s–120s`** capture the observed peaks cleanly without unnecessary latency or dilution.

---

## 6. Evidence-Backed Recommendations & Adaptive System Architecture

Every decision below is tied directly to empirical proof from Findings 1–8 (all measured on the 3 source datasets; `NF-ToN-IoT-v3` remains strictly locked).

### A. Feature-Engineering Decisions (With Empirical Proof)

| Decision | Columns | Empirical Proof | Source |
|---|---|---|---|
| **DROP (structural leaks)** | `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS` | Encode lab host IDs and capture dates (e.g., 16/27/35-day separate campaigns). Use only for grouping, sorting, and session/window logic. | Findings 2 & 3 |
| **DROP (testbed fingerprints)** | `L4_SRC_PORT`, `MIN_TTL`, `MAX_TTL`, `L7_PROTO`, `ICMP_TYPE`, `ICMP_IPV4_TYPE` | Top-shifted in Benign & DoS (`L4_SRC_PORT`: `benign_w1 = 1.07`; `MIN/MAX_TTL`: `benign_w1 = 0.94`, `dos_w1 = 1.49`; `ICMP_*`: `zero_gap = 70.3%`; `L7_PROTO`: `benign_w1 = 0.81`). | Finding 5 (`04`) |
| **DROP (OS window fingerprints)** | `TCP_WIN_MAX_IN`, `TCP_WIN_MAX_OUT` | Initially hypothesized as protocol features, but empirically top-shifted (`benign_w1 = 0.73 / 0.80`, `dos_w1 = 1.26 / 1.08`). | Finding 5 (`04`) |
| **DROP raw → REPLACE with binary** | `PROTOCOL` → `is_tcp`, `is_udp` (or 3-way `{TCP, UDP, Other}`) | UNSW-NB15 has **255** unique protocols vs. **5–6** elsewhere. Rare protocols (`!=1,6,17`) are **60.08% Attack** in UNSW (`SCTP`, `IGMP`, `47`, `103`, `33`, `41` are 100% Attack) vs. **0.13%** in CICIDS2018 and **0.00%** in BoT-IoT. `ICMP` attack share also flips (`0.4%` vs `29.2%` vs `99.1%`). Ablate against dropping `PROTOCOL` entirely. | Finding 1 (`04b`) |
| **TRANSFORM raw bitmask → binary flags** | `TCP_FLAGS` → `flag_syn`, `flag_ack` (ablate `fin`/`rst`/`psh`) | Raw `TCP_FLAGS` (`benign_w1 = 0.66`, `dos_w1 = 1.13`) shifts strongly as integers. Decoded `flag_syn` drops to **`0.16`** (**4.1×** lower) and `flag_ack` to **`0.33`** (**2.0×** lower). `flag_psh` (`0.91`), `flag_rst` (`0.74`), `flag_fin` (`0.73`) shift more in Benign. | Finding 6 (`05`) |
| **KEEP (vetted v3 timing)** | `SRC_TO_DST_IAT_STDDEV`, `DST_TO_SRC_IAT_STDDEV` (+ validate `*_AVG`/`*_MAX`) | Among the most stable non-binary features overall (`benign_w1 = 0.35–0.36`), outperforming `src/dst_iat_cv` (`0.43–0.47`). | Finding 6 (`05`) |
| **DO NOT blindly replace raw with naive ratios** | `retrans_*_ratio`, `byte_asymmetry`, `pkt_asymmetry` | Shifted **more** in Benign (`0.73–1.04`) than raw `OUT_BYTES` (`0.35`) and `IN_BYTES` (`0.58`). Treat derived ratios as ablation candidates, not automatic defaults. | Finding 6 (`05`) |
| **AUDIT before keeping (near-constant)** | `DST_TO_SRC_IAT_MIN`, `SRC_TO_DST_IAT_MIN`, `RETRANSMITTED_OUT_BYTES`, `DNS_*` | Low `benign_w1` mainly because `max_mode_pct = 97.0%–99.99%` (mostly zero). Verify actual discriminative value before allocating model capacity. | Finding 5 (`04`) |

### B. Adaptive System Architecture (Layered, Real-World Workable)

Rather than forcing one monolithic model to process every flow identically from start to finish, structure the NIDS as **modular, adaptive layers**:

1. **Layer 1 — Stream Hygiene & Normalization Gate**
   - Sort/micro-buffer out-of-order flows (proof: `NF-UNSW-NB15-v3` is **14.18%** out-of-order).
   - Detect session boundaries on `idle_gap > 60s` so windows never bridge dead air across separate sessions (proof: `3.67%–74.69%` active hours, multi-hour/multi-day gaps).
   - Strip leaks/artifacts and apply vetted transforms (`is_tcp`/`is_udp`, decoded TCP flags, NetFlow v3 IAT stats).
   - *Design rule:* Keep `NF-BoT-IoT-v3` balanced/capped during training (**0.31% Benign** would bias any single model toward predicting "attack").

2. **Layer 2 — Parallel Multi-Scale & Dual-View Analyzers**
   - **Fast Single-Flow Analyzer (`W = 1` + v3 IAT):** Catches targeted, sparse attacks (`XSS`, `SQLi`, `Worms`, `Backdoor`) immediately without waiting for a window to fill.
   - **Medium Burst Analyzer (`W = 8–16` / `Δt = 1–5s`):** Targets scans and brute force (proof: `BruteForce` jumps **2.4×** at `W = 10`; `Scanning/Recon` peaks at **`Δt = 5s`**).
   - **Long / Low-and-Slow Analyzer (`W = 64–128` / `Δt = 60–120s`):** Targets persistent/stealthy traffic (`Slowloris`, `SlowHTTPTest`, `Infiltration`, C2). Natural upper bound is **`60–120s`**, matching the NetFlow exporter active timeout (**~120,999 ms**).
   - **Dual-View Context:** Run **destination-grouped (`IPV4_DST_ADDR`)** context to rescue sparse attacks on benign-heavy networks (`NF-UNSW-NB15-v3` kept `Scanning/Recon` & `Backdoor/Bot` alive to `120s`, vs. `0` windows globally) **alongside** a **global/wide** context view that suppresses noise for loud volumetric floods (`BruteForce` `5.01` at `60s`, `DoS/DDoS` `10.33` at `W = 25`).

3. **Layer 3 — Adaptive Gating / Routing**
   - Weight or route across the analyzers based on **live traffic state** (e.g., destination flow rate, window fill level, concurrency), so quiet hosts rely more on `W = 1` / `dst_grouped` signals while busy bursts activate medium/long/global views.
   - *Built-in ablation test:* `FTP-BruteForce` and `DoS_attacks-SlowHTTPTest` in `NF-CICIDS2018-v3` are identical at `W = 1` (`100 B, 2 pkts, 1 ms`) — directly proves whether context gating resolves ambiguity.

4. **Layer 4 — Lightweight Target-Domain Calibration (Deploy-Time Adaptation)**
   - Cross-dataset baseline shift (even after dropping artifacts) means thresholds/norms tuned on source datasets won't transfer cleanly out of the box.
   - Support an optional **benign-anchor calibration step** on a small slice of unlabeled/normal traffic from the deployed network (always reporting **Blind Zero-Shot** first, and labeling calibrated runs separately as **Adapted Transfer**).

5. **Layer 5 — Downstream Incident Aggregator (Real-Time Alerting)**
   - Decouple **detection** from **incident duration**: sliding windows (`W = 1, 8–16, 25–128`) raise real-time alerts in milliseconds–seconds; a stateful aggregator merges nearby alerts (same target IP, gap `<= 60s`) into single incidents (handling 4.05M-flow DDoS floods and 5.6-hr `Bot` campaigns cleanly).

6. **Layer 6 — Post-Hoc Audit & Continuous Feedback**
   - Keep `NF-ToN-IoT-v3` strictly locked until blind evaluation is recorded.
   - Afterward, inspect failures (e.g., unseen `mitm`/`ransomware`, shifted features, which scale gate fired) to guide future iterations honestly.

### C. Candidate Idea (Exploratory — Not Yet Locked as Concrete Plan): Decoupled Stage 1 + Stage 2

- **Concept:** Split *normal vs. suspicious* detection from *attack signature identification* instead of forcing `NF-BoT-IoT-v3` (`0.31%` Benign) through an end-to-end binary detector:
  - **Stage 1 — Benign / Anomaly Gate:** Trained on realistic benign-heavy datasets (`NF-CICIDS2018-v3`, `NF-UNSW-NB15-v3`). Keeps `NF-BoT-IoT-v3` out of the benign boundary.
  - **Stage 2 — Attack Signature Bank / Identifier:** Trained on **attack flows only** (can leverage `NF-BoT-IoT-v3`'s `15.2M` `DoS/DDoS` and `1.7M` `Scanning/Recon` flows without benign-imbalance distortion). Could store normalized attack prototypes/embeddings (cosine similarity) so low-similarity suspicious flows get flagged as **"Unknown / Novel (Zero-Day)"**, and new signatures can be added without retraining Stage 1.
- **Risks to keep in mind when evaluating this idea:**
  - *Cross-dataset shortcut inside Stage 2:* Still cap flows per `(dataset, family)`, keep only vetted low-shift features (Section 6A), and build multi-source prototypes for shared families so Stage 2 doesn't confuse *testbed style* with *attack family*.
  - *Stage 1 recall bottleneck:* Use soft/confidence-based routing (send both anomalous and uncertain flows to Stage 2) instead of a brittle hard cutoff.
- **Why it's appealing:** Decouples deploy-time local benign calibration (Stage 1 only) from the updatable attack-signature library (Stage 2).

### D. Candidate Idea (Exploratory — Not Yet Locked): 5-Bank Continual-Learning Memory

Extends Section 6C so all normal, anomalous, and unverified patterns live in **5 dedicated prototype banks** sharing one L2-normalized embedding space (cosine similarity):

| # | Bank | Role | Update / Eviction Policy |
|---|---|---|---|
| 1 | **Common Benign** | Routine everyday normal traffic (fast-path allow) | Fixed small `K` prototypes; gently adapts to local baseline during calibration |
| 2 | **Odd Benign** | Rare/unusual verified-safe traffic (backups, firmware updates, unusual telemetry) | Narrow radius, local-network scoped, **TTL/expiry** so stale exceptions don't persist forever |
| 3 | **Common Attack** | High-volume known attacks (`DoS/DDoS`, `BruteForce`, `Scanning/Recon`) | Fixed `K` prototypes per family; fast-path alert |
| 4 | **Rare Attack** | Low-frequency / emerging attacks (`XSS`, `SQLi`, `Worms`, `Theft`, confirmed zero-days) | **Protected quota** — never evicted by common attacks |
| 5 | **Quarantine Buffer** | Unverified novel/ambiguous embeddings awaiting confirmation | Bounded FIFO/clustering queue; **never directly trusted** for auto-allow or overwriting Banks 1–4 |

- **Routing & promotion lifecycle:**
  - Strong match to **Bank 3/4** → Alert *(attack always beats a weak/broad benign match)*.
  - Strong match to **Bank 1/2** (and no strong attack match) → Allow / low-priority log.
  - Weak or conflicting match → **Bank 5 (Quarantine)** → after verification/out-of-band check, promote to Bank 1 (safe, frequent), Bank 2 (safe, rare), Bank 4 (attack, rare), or Bank 3 (attack, frequent).
- **Safety rules against continual-learning failure modes:**
  - *No blind auto-writes* into Banks 1–4 (prevents memory poisoning).
  - *Freeze the encoder* during online memory updates (prevents embedding drift / catastrophic forgetting); re-embed all 5 banks cleanly on periodic offline encoder retraining.
  - *Separate similarity thresholds* per bank + tight radius cap on `Odd Benign` so rare attacks aren't shadowed.
- **Post-hoc evaluation hook (on locked `NF-ToN-IoT-v3`, after blind zero-shot baseline):**
  - Test *Odd-Benign adaptation* (FPR drop without recall loss) and *few-shot `mitm`/`ransomware` insertion* into Bank 4 (new-class detection with zero forgetting on `DoS/DDoS`, `BruteForce`, `Scanning/Recon`).

---

## 7. Open Architecture Exploration Questions & Options (To Explore Later)

1. **Shared Embedding Encoder (What produces `z` for the 5-bank memory?)**
   - *Residual Tabular MLP:* Fast, clean baseline; easy to freeze/export.
   - *1D-CNN / TCN / GRU:* Captures burst order across `W = 8–16` and `W = 64–128`.
   - *Time-Aware Set / Attention Encoder:* Natural fit for NetFlow v3 since **96%–100% of flows overlap concurrently** (Finding 3), using relative $\Delta t$ instead of strict left-to-right order.

2. **Cross-Dataset Alignment Loss (Making different networks share one embedding space)**
   - *Supervised Contrastive / Prototype Loss:* Pulls same-family attacks across `CICIDS2018` + `UNSW-NB15` + `BoT-IoT` together while pushing Benign/other families apart — aligns natively with cosine-similarity banks.
   - *Domain-Adversarial Head (GRL) or MMD/CORAL:* Penalizes the encoder for encoding *which dataset* a flow came from.
   - *Benign-Anchor Regularization:* Keeps `Common Benign` compact so it doesn't sprawl and swallow stealthy attacks.

3. **Multi-Scale & Dual-View Fusion**
   - *Static Concatenation:* `[z_short, z_med, z_long]` (baseline for ablation).
   - *Context-Conditioned Gating ($\alpha_{\text{short}}, \alpha_{\text{med}}, \alpha_{\text{long}}$):* Live gate fed by flow rate, window occupancy, and unique dst ports.
   - *Early-Exit Routing:* High-confidence `Common Benign` matches at `W = 1` skip heavier medium/long analyzers for higher live throughput.

4. **Dual-Signal Novelty Detection (True Zero-Days)**
   - Pair 5-bank cosine similarity with an orthogonal normality score (e.g., *Mahalanobis distance* to `Common Benign` or a small *Benign-only Autoencoder* reconstruction error) to catch unseen attacks like `mitm` / `ransomware`.

5. **Real-Time Streaming & Memory Safety**
   - Fixed-size ring buffers + LRU eviction per `IPV4_DST_ADDR` (guards against spoofed-IP memory blowup).
   - Lightweight streaming stats (EWMA arrival rate, Welford mean/std, sketch/approximate distinct port count) instead of storing raw flow tables.

6. **Built-In Explainability (Analyst-Ready Alerts)**
   - Output: matched bank & prototype (+ cosine similarity), dominant scale/view gate (`W=1`/`med`/`long`, `dst_grouped`/`global`), top triggering features, and confidence band (`Attack` / `Quarantine` / `Odd Benign`).

### Suggested Order When Ready to Explore
1. Encoder design (Set Attention vs. TCN vs. MLP)
2. Loss & alignment design (Contrastive + 5-bank prototype geometry)
3. Adaptive gating + early-exit routing
4. Streaming & live deployment mechanics

---

## 8. Pre-Modeling Verification Checks (Checks #1–#5)

### Finding 9 — Check #5: Chronological Class Timeline & Naive 70/30 Split Audit (`scripts/07_chronological_timeline.py`)

Audited all **30 `(dataset, Attack)` classes** across the 3 source datasets (`NF-ToN-IoT-v3` locked). Full outputs: `outputs/tables/chronological_split_audit.csv`, `outputs/figures/chronological_class_timeline.png`.

**Critical finding — `18 / 30` classes FAIL a naive global 70/30 chronological split:**
- **`NF-CICIDS2018-v3` (`14 / 15` classes fail):** Recorded one attack type per day.
  - **100% TRAIN_ONLY (0% Val):** All 7 `DoS/DDoS` classes, all 3 `BruteForce` classes, and both `Web/Injection` classes (`Brute_Force_-XSS`, `SQL_Injection`).
  - **100% VAL_ONLY (0% Train):** Both `Backdoor/Bot` classes (`Bot`, `Infilteration`).
- **`NF-BoT-IoT-v3` (`4 / 5` classes fail):** Recorded sequentially by attack phase.
  - `Reconnaissance` (0.0–10.3%): **100% TRAIN_ONLY**.
  - `DoS` (10.3–57.8%): **100% TRAIN_ONLY**.
  - `Theft` (99.99–100.0%): **100% VAL_ONLY**.
  - `Benign`: **96.8% Train / 3.2% Val** (SKEWED).
- **`NF-UNSW-NB15-v3` (`10 / 10` classes PASS):** Every class spans the full timeline (`47%–71%` Train / `29%–53%` Val).

**Splitting rule locked in by this check:**
- `NF-UNSW-NB15-v3`: global chronological **70/30** split works cleanly.
- `NF-CICIDS2018-v3` & `NF-BoT-IoT-v3`: use a **per-class chronological (blocked) split** (first 70% of each class's timeline → Train, last 30% → Val, with a short purge buffer at the boundary so overlapping bursts don't leak).

### Finding 10 — Check #1: Multivariate Benign Domain-Shift Classifier (`scripts/08_domain_shift_classifier.py`)

Trained `LogisticRegression` and `LightGBM` (3-fold CV, balanced 30,000 Benign flows = 10,000/dataset) to predict `dataset_id` (`chance = 33.3%`). Full outputs: `outputs/tables/domain_shift_classifier_results.csv`, `outputs/tables/domain_shift_feature_importance.csv`, `outputs/figures/domain_shift_classifier_importance.png`.

| Feature Set | # Features | Logistic Regression Acc | LightGBM Acc |
|---|---:|---:|---:|
| `all_49_raw` | 49 | 93.68% | 99.95% |
| `vetted_behavioral` (14 artifacts dropped + decoded flags/proto) | 42 | 90.03% | 99.91% |
| `vetted_log1p` | 42 | 95.61% | 99.91% |
| `vetted_log1p_minus_top5` | 37 | 92.13% | 99.62% |
| `vetted_log1p_minus_top10` | 32 | 91.91% | 99.56% |
| `vetted_log1p_minus_top15` | 27 | 91.18% | **99.32%** |

- **Top hidden Benign fingerprints (vetted_log1p gain %):** `RETRANSMITTED_OUT_BYTES` (`16.25%`), `OUT_BYTES` (`15.79%`), `DST_TO_SRC_SECOND_BYTES` (`14.05%`), `FLOW_DURATION_MILLISECONDS` (`7.61%`), `DNS_TTL_ANSWER` (`7.57%`), `DST_TO_SRC_IAT_AVG` (`4.69%`), `IN_BYTES` (`4.67%`).
- **Key proof:** Feature pruning alone **cannot** eliminate cross-network domain shift — each lab's multivariate Benign baseline remains **>99% separable**. Cross-dataset alignment and **deploy-time local benign calibration / memory banks** are mathematically necessary.

### Finding 11 — Check #3: `L4_DST_PORT` & Sparse Application Fields Bias (`scripts/09_port_and_app_bias.py`)

Exact full-dataset scan across source datasets. Full outputs: `outputs/tables/dst_port_buckets.csv`, `outputs/tables/dst_port_bias.csv`, `outputs/tables/app_fields_sparsity.csv`, `outputs/figures/dst_port_bias_audit.png`.

- **Extreme port concentration:** `90%` of attacks hit just **4 ports** (`CICIDS2018`), **19 ports** (`UNSW-NB15`), and **1 single port (`80` = 90.12%)** (`BoT-IoT`).
- **Inverted `P(Attack | port)` across networks:**
  - Port `21` (FTP): `0.9944` (`CICIDS2018`) vs. **`0.0267`** (`UNSW-NB15`) vs. `0.9460` (`BoT-IoT`).
  - Port `445` (SMB): **`0.0027`** (`CICIDS2018`) vs. **`1.0000`** (`UNSW-NB15`).
  - Port `80` (HTTP): `0.5367` (`CICIDS2018`) vs. `0.1112` (`UNSW-NB15`) vs. `0.9997` (`BoT-IoT`).
- **3-bucket semantic ports (`<1024`, `1024–49151`, `>=49152`)** are much more consistent for attacks (**86.9%–91.0%** well-known). → **DROP raw `L4_DST_PORT`** (optionally ablate 3-bucket port class).
- **Sparse app fields are dataset-specific → DROP:** `FTP_COMMAND_RET_CODE` is **`0.000%` non-zero** in `CICIDS2018`, **`0.006%`** in `BoT-IoT`, vs. **`19.22%` Benign / `7.88%` Attack** in `UNSW-NB15`. `DNS_QUERY_ID`/`DNS_QUERY_TYPE`/`DNS_TTL_ANSWER` range from **`4.0%`–`41.8%` non-zero** in Benign across datasets.

### Finding 12 — Check #2: Benign Multimodality & `W=1` k-NN Cross-Class Overlap (`scripts/10_knn_overlap_and_benign_clusters.py`)

Full outputs: `outputs/tables/benign_silhouette.csv`, `outputs/tables/knn_overlap_purity.csv`, `outputs/figures/pca_dataset_vs_family.png`, `outputs/figures/knn_overlap_heatmap.png`.

- **Benign traffic is strongly multi-modal (NOT 1 sphere):** Silhouette score rises up to `k = 16–20` in every source dataset:
  - `NF-BoT-IoT-v3`: `0.4847` (`k=2`) → **`0.6623` (`k=20`)**
  - `NF-UNSW-NB15-v3`: `0.4386` (`k=2`) → **`0.5815` (`k=16`)**
  - `NF-CICIDS2018-v3`: `0.3573` (`k=5`) → **`0.4604` (`k=20`)**
  - **Validates multi-prototype Benign memory** (`Common Benign` + `Odd Benign`) over a single centroid boundary.
- **Within-dataset `k=10` NN overlap at `W=1`:**
  - *High Attack ↔ Benign overlap (need temporal context):* `BoT-IoT` `Scanning/Recon` (**`38.86%` Benign neighbors**), `CICIDS2018` `Backdoor/Bot` (**`26.13%` Benign neighbors**).
  - *High Attack ↔ Other-Attack overlap (binary anomaly easier than family naming at `W=1`):* `CICIDS2018` `Web/Injection` (`72.65%` other-attack), `BoT-IoT` `Theft` (`70.01%`), `UNSW-NB15` `Backdoor/Bot` (`66.75%`), `Scanning/Recon` (`65.16%`), `DoS/DDoS` (`58.65%`).
  - *Cleanly separable at `W=1`:* `BoT-IoT` `DoS/DDoS` (`98.77%` same-family), `CICIDS2018` `BruteForce` (`97.36%`), `CICIDS2018` `DoS/DDoS` (`81.64%`).

### Finding 13 — Check #4: `IPV4_DST_ADDR` Cardinality, Singletons & Heavy-Hitters (`scripts/11_dst_ip_cardinality.py`)

Exact full-dataset scan. Full outputs: `outputs/tables/dst_ip_cardinality.csv`, `outputs/figures/dst_ip_concentration.png`.

- **Singleton flow rate is negligible** (`dst_grouped` windows do not collapse):
  - `NF-CICIDS2018-v3`: `0.0244%` of all flows (`0.0064%` of attacks)
  - `NF-UNSW-NB15-v3`: **`0.0000%`** of all flows
  - `NF-BoT-IoT-v3`: `0.0003%` of all flows (`0.0000%` of attacks)
- **Extreme victim-IP concentration (lab topology risk):**
  - `NF-BoT-IoT-v3`: only **8** attack dst IPs total (top 5 = **`99.91%`** of 16.9M attacks).
  - `NF-UNSW-NB15-v3`: only **10** attack dst IPs total (**`100.00%`**).
  - `NF-CICIDS2018-v3`: top 5 of 1,386 attack dst IPs take **`97.51%`** of attacks.
  - Reinforces why `IPV4_DST_ADDR` is never a feature and why locked cross-topology testing (`NF-ToN-IoT-v3`) is essential.

---

## 9. Next Pre-Modeling EDA Checks (Checks #6–#10 — Open / To Run Later)

All checks below run **strictly on the 3 source datasets** (`NF-CICIDS2018-v3`, `NF-UNSW-NB15-v3`, `NF-BoT-IoT-v3`). `NF-ToN-IoT-v3` stays locked.

### Check #6 — Per-Domain vs. Pooled Feature Scaling (`scripts/12_scaling_shift_audit.py`)
- Compare `1-Wasserstein` distance and Benign `dataset_id` classifier accuracy (Check #1) under: (a) pooled `log1p + RobustScaler`, vs. (b) per-dataset `log1p + RobustScaler`.
- *Extra idea to test:* Compare **quantile / rank-Gauss normalization** (per-domain) against `RobustScaler` on heavy-tailed byte/duration/IAT columns, and test what minimum local benign sample size (`100`, `500`, `2,000` flows) stabilizes the target scaler.

### Check #7 — Session-Block Split vs. Interleaved Benign Leakage (`scripts/13_session_block_audit.py`)
- Partition each source dataset into contiguous active sessions separated by `idle_gap > 60s` and check which attack classes appear in each session.
- Test session-level stratified assignment vs. per-session 70/30 time-blocked splits with a `120s` purge buffer (matching the ~120 s NetFlow exporter timeout from Finding 7) so no Benign flow in a Val window ever appeared in Train.

### Check #8 — Exact-Duplicate & Synthetic Burst Audit (`scripts/14_duplicate_burst_audit.py`)
- Measure exact duplicate rate (across vetted features) per `(dataset, Attack)` class — especially `NF-CICIDS2018-v3`'s identical `100 B, 2 pkts, 1 ms` `FTP-BruteForce` (`386,720`) and `SlowHTTPTest` (`105,550`) flows.
- Verify they become separable once `dst_grouped` / `global` window stats are attached **before** deduplication.
- *Extra idea to test:* Compare hard deduplication vs. **multiplicity-weighted loss** (keeping `log1p(dup_count)` or inverse-frequency weights) so repeated burst patterns aren't completely erased.

### Check #9 — Candidate Window-Level Summary Features (`scripts/15_window_feature_audit.py`)
- Compute strictly causal window stats over `[t - Δt, t]` (broken on `idle_gap > 60s`) and measure cross-dataset Wasserstein shift + PR-AUC gain:
  - *Cadence & concurrency:* `log1p(flow_count)`, `flows_per_sec`, `inter_flow_dt_mean`, `inter_flow_dt_std`
  - *Behavioral diversity (normalized):* `unique_dst_port_ratio = unique_dst_ports / flow_count`, `unique_peer_ip_ratio`
  - *Flag & size aggregates:* `syn_flag_ratio`, `ack_flag_ratio`, `in_bytes_std`, `iat_stddev_mean`
- *Extra idea to test:* Include **burst-regularity** features (e.g., `inter_flow_dt_cv = dt_std / (dt_mean + eps)`) to separate robotic floods/beacons from jittery human traffic, and check **stability under spoofed IPs** (high `unique_peer_ip_ratio`).

### Check #10 — Within-Source Zero-Day Validation Protocol (`scripts/16_zero_day_splits.py`)
- **Z1 (Stealthy / Low-Rate Unseen Attacks):** Hold out `Web/Injection` + `Infilteration` (`CICIDS2018`) and `Backdoor` + `Analysis` + `Shellcode` (`UNSW-NB15`) from Train; evaluate binary recall on them in Val.
- **Z2 (Cross-Source Unseen Family):** Train on `CICIDS2018` + `BoT-IoT` with `Scanning/Recon` completely removed; evaluate zero-day recall on `UNSW-NB15` `Scanning/Recon`.
- *Extra idea to test:* **Z3 (Benign-Shift Stress Test):** Hold out one entire source dataset's *Benign* traffic during threshold calibration to measure how well FPR holds up before ever touching `NF-ToN-IoT-v3`.

---

## 10. Candidate Model Architectures (Exploratory Design Space — Nothing Decided Yet)

All options below are **candidates under exploration** (no final architecture chosen yet). Using the same vetted ~32-feature schema and causal dual-view windows (`W=1` + `dst_grouped` + `global`) allows apples-to-apples comparison.

| Option | Core Architecture | Memory Strategy | Adaptive Context | Cross-Network Strategy | Notes |
|---|---|---|---|---|---|
| **A** | Dual-View Multi-Scale **LightGBM** + Decision Calibration | Static reference baseline | Engineered window stats (`W=1`, `5s`, `60s` global + dst-grouped) | Per-domain benign scaling + threshold calibration | Fast CPU baseline; verifies feature & window gains |
| **B** | **Time-Aware Set Attention** + Gated Multi-Scale Fusion | Dual-Bank Prototype Memory (`M_benign` + `M_attack`) | Set Attention over concurrent flows + learnable scale gate $\alpha$ | Cosine margin + benign PCA residual + threshold calibration | Matches 96–100% flow overlap (Finding 3) |
| **C** | **3-Bank / 5-Bank Prototype Network** with Tight-Radius Rejection | `Common`/`Odd Benign` + `Common`/`Rare Attack` + `Quarantine` (see §6D) | Parallel `W=1` + `dst_grouped` + `global` + context gate | Tight-radius boundaries flag novel attacks (`mitm`/`ransomware`) | Supports guarded incremental updates |
| **D** | **Contrastive Domain-Aligned** Multi-Scale Encoder | Reservoir + Boundary Exemplar Memory + T2T Rollback | Causal Dilated 1D-CNN + Multi-Scale Attention | `SupCon` + `CORAL`/`MMD` alignment across source networks | Directly targets Finding 10 (99.3% benign separability) |
| **E** | **Two-Stage Cascaded** Benign Gate + Attack Signature Bank (see §6C) | Stage 1 Benign Gate + Stage 2 Attack Prototype Bank | Separate context models for gating vs. signature ID | Local benign calibration on Stage 1 only | Needs soft/high-recall routing to avoid Stage-1 bottleneck |
| **F** *(Idea)* | **Early-Exit Hybrid (Fast Filter + Deep Analyzer)** | Fast `Common Benign` filter + deeper 5-bank memory only on uncertain/flagged flows | `W=1` early exit; invokes `5s`/`60s` dual-view only when confidence is low | Lightweight local threshold tuning on the fast exit | Built for high live-network throughput & low latency |

### Additional Cross-Cutting Ideas to Keep on the Radar (Undecided)
- **Frozen-Encoder Continual Updates:** Keep encoder weights frozen while updating memory prototypes online (avoids embedding drift & catastrophic forgetting); re-embed banks cleanly only on scheduled offline retraining.
- **Alert-Level Aggregation Separate From Flow Model:** Keep sliding-window detection (`W=1`, `5s`, `60s`) decoupled from stateful incident merging (so multi-million-flow DDoS floods and 5.6-hr `Bot` runs become single incidents without giant input windows).
- **Per-Dataset Gradient / Loss Weighting:** Prevent `NF-BoT-IoT-v3`'s high attack volume from dominating representation learning even inside attack-only stages.
- **Explainable Output Schema:** Emit `{matched_bank, nearest_prototype_sim, dominant_scale_gate, top_contributing_features, confidence_band}` for every non-trivial alert so post-hoc analysis on `NF-ToN-IoT-v3` is transparent.
- **Leave-One-Dataset-Out Ablation on Sources First:** Before unlocking `NF-ToN-IoT-v3`, optionally run a quick source-to-source transfer test (e.g., train on `CICIDS2018` + `BoT-IoT`, evaluate blind on `UNSW-NB15`) to debug calibration/gating bugs honestly.

---

## 11. Results of Checks #6–#10 (Findings 14–18)

All 5 checks ran strictly on the 3 source datasets; `NF-ToN-IoT-v3` remains locked.

### Finding 14 — Check #6: Per-Domain vs. Pooled Feature Scaling (`scripts/12_scaling_shift_audit.py`)
Outputs: `outputs/tables/scaling_shift_audit.csv`, `outputs/figures/scaling_shift_audit.png`.

| Method | Mean Pairwise Benign W1 | LogReg `dataset_id` Acc | LightGBM `dataset_id` Acc |
|---|---:|---:|---:|
| `pooled_log1p_RobustScaler` | 0.6256 | 95.17% | 99.89% |
| `per_domain_log1p_RobustScaler_full` | **0.5498** | **99.96%** | **100.00%** |
| `per_domain_log1p_QuantileNormal_full` | 1.5490 | 96.25% | 99.99% |
| `per_domain_RobustScaler_n100` | 0.5089 | 99.99% | 100.00% |
| `per_domain_RobustScaler_n500` | 0.5378 | 99.98% | 100.00% |
| `per_domain_RobustScaler_n2000` | 0.5760 | 100.00% | 100.00% |

- **Counterintuitive catch:** Per-domain `RobustScaler` lowers 1D Wasserstein shift (`0.6256 → 0.5498`, stabilizing already at `n=500`), **but pushes multivariate `dataset_id` accuracy UP to `99.96%–100.00%`** because each dataset's `-median/IQR` stamps a unique floating-point zero offset onto every zero value. `QuantileNormal` worsens W1 (`1.5490`) due to zero-inflation mapping to extreme Gaussian tails.
- **Takeaway:** Prefer a **single pooled scaler** during multi-source training (paired with learned alignment/regularization), and apply local benign calibration in **embedding / threshold space** rather than raw per-domain `RobustScaler`.

### Finding 15 — Check #7: Session-Block Split With `120s` Purge (`scripts/13_session_block_audit.py`)
Outputs: `outputs/tables/session_block_summary.csv`, `outputs/tables/session_block_per_class.csv`.

- `NF-UNSW-NB15-v3`: **4 sessions** (`>=1k`: 4) → **`10 / 10` classes OK** (`69.39%` Train, `0.59%` Purge, `30.02%` Val).
- `NF-BoT-IoT-v3`: **18 sessions** (`>=1k`: 17) → **`5 / 5` classes OK** (`75.78%` Train, `3.99%` Purge, `20.24%` Val) — completely fixes the global 70/30 failure!
- `NF-CICIDS2018-v3`: **151 sessions** (`>=1k`: 10) → **`5 / 15` OK** — the remaining 10 attack classes each sit in 1–2 sessions inside the first 70% of a day-long session, so they require **per-class chronological 70/30 block splits + `120s` purge buffer**.

### Finding 16 — Check #8: Exact-Duplicate & Synthetic Burst Proof (`scripts/14_duplicate_burst_audit.py`)
Outputs: `outputs/tables/duplicate_burst_audit.csv`, `outputs/tables/ftp_vs_slowhttp_window_proof.csv`.

- **Highest exact-duplicate rates (across vetted features):**
  - `NF-CICIDS2018-v3`: `SlowHTTPTest` **`100.00%`**, `FTP-BruteForce` **`100.00%`**, `Bot` **`93.76%`**, `Brute_Force_-XSS` `90.21%`, `SQL_Injection` `88.41%`, `Slowloris` `70.05%`, `Brute_Force_-Web` `62.67%`.
  - `NF-BoT-IoT-v3`: `Reconnaissance` **`95.71%`** (`343` unique / `8,000`), `Theft` `72.57%`, `Benign` `61.88%`.
  - `NF-UNSW-NB15-v3`: `Generic` `73.44%`, `Reconnaissance` `34.65%`, `Benign` `32.92%`.
- **Headline proof (`FTP-BruteForce` vs `DoS_attacks-SlowHTTPTest`):**
  - Single-flow **`W = 1` Accuracy = `0.5000`** (exact coin flip).
  - **`5s` `dst_grouped` Window Accuracy = `1.0000`** (mean `flow_count`: `FTP = 329.5` vs `SlowHTTP = 165.8`).
  - **Rule:** Always compute window features **before** deduplicating or downweighting duplicates.

### Finding 17 — Check #9: Candidate Window Summary Features (`scripts/15_window_feature_audit.py`)
Outputs: `outputs/tables/window_features_w1_shift.csv`, `outputs/tables/window_features_prauc.csv`, `outputs/figures/window_features_stability.png`.

- **Most stable window features (ALL `dst_grouped`!):** `dst_60s_dt_cv` (**`0.5542`**), `dst_5s_iat_stddev_mean` (`0.6108`), `dst_5s_unique_dst_port_ratio` (`0.6237`), `dst_5s_dt_cv` (`0.6647`), `dst_60s_unique_dst_port_ratio` (`0.7082`).
- **Most shifted window features (ALL `global`!):** `glob_5s_log_flow_count` (**`2.3074`**), `glob_60s_log_flow_count` (`2.2962`), `glob_60s_iat_stddev_mean` (`2.2175`), `glob_5s/60s_unique_peer_ip_ratio` (`2.14–2.15`).
- Within-dataset PR-AUC slightly improves with dual-view windows (`UNSW`: `0.99956 → 0.99995`; `BoT-IoT`: `0.99890 → 1.00000`; `CICIDS`: `1.00000`).

### Finding 18 — Check #10: Zero-Day & Stress-Test Protocols (`scripts/16_zero_day_splits.py`)
Output: `outputs/tables/zero_day_split_protocols.csv`.

- **Z1 (`Z1_stealthy_unseen`):** `7` held-out classes (`198,956` flows: `Infilteration`, `Brute_Force_-Web`, `XSS`, `SQL_Injection`, `Backdoor`, `Shellcode`, `Analysis`) vs `23` train classes.
- **Z2 (`Z2_unseen_recon_family`):** `BoT-IoT` `Reconnaissance` (`1,695,132`) excluded from Train; `UNSW-NB15` `Reconnaissance` (`17,074`) evaluated as unseen zero-day family.
- **Z3 (`Z3_lodo_unsw_stress`):** Full leave-one-dataset-out blind source test on `NF-UNSW-NB15-v3` (`2,365,424` flows) before ever unlocking `NF-ToN-IoT-v3`.

---

## 12. EDA Verification Audit & Phase 2 Implementation Caveats

Automated verification confirmed:
- **22 / 22** Python files (`src/` + `scripts/`) pass AST syntax checks with **0 errors**.
- **30 / 30** CSV tables in `outputs/tables/` and **20 / 20** PNG figures in `outputs/figures/` exist and are non-empty.
- Headline metrics in `README.md` cross-check verbatim against the saved CSVs.
- **Blind firewall preserved:** `NF-ToN-IoT-v3` was never opened for feature values, scaling, domain shift, k-NN, or window tuning (only 5-row header check in `01`, label/protocol counts in `02`, and timestamps in `02b`).

### 4 Caveats / Upgrades to Apply in Phase 2 Modeling Code
1. **Replace bucketed windows with strictly causal sliding windows `[t - Δt, t]`:** EDA scripts `05`, `05b`, and `15` used fixed time buckets (`t_ms // (dt_s * 1000)`) for speed. In Phase 2 training/inference, use strictly causal rolling/ring-buffer windows so a flow at time `t` never sees future flows at `t + 1s`.
2. **Re-verify `FTP-BruteForce` vs. `SlowHTTPTest` inside mixed causal traffic:** Script `14` proved `W=1 Acc = 0.5000 → 5s dst_grouped Acc = 1.0000` (`329.5` vs `165.8` flows/5s) on a 2-class slice (`15k` each); confirm the same separation inside the full mixed traffic stream in Phase 2.
3. **Minor `LogisticRegression` `ConvergenceWarning` in `12_scaling_shift_audit.py`:** Hit `max_iter=500` on one method; does not change the conclusion (`LightGBM` = `0.9991–1.0000`, `LogReg` = `95.2%–99.96%`). Raise `max_iter` if re-running `12` for publication-grade tables.
4. **Full-scan vs. sampled checks:** Structural/metadata checks and the exact 49-feature audit (`02`, `02b`, `04b`, `04c`, `06`, `07`, `09`, `11`, `13`, `16`) scanned **100% of every row** (~39.4M source flows). Distribution/ML audits (`04`, `05A`, `08`, `10`, `12`, `14`) used chunk-balanced full-file progressive-thinning sampling (`6k–20k`/family) for memory and speed.
