# Cross-Dataset NetFlow v3 NIDS

Exploratory data analysis (EDA) and modeling pipeline for a cross-dataset, domain-general Network Intrusion Detection System (NIDS) built on the NetFlow v3 benchmark datasets (~66.9M flows total).

## Datasets

Datasets are stored locally under `datasets/` (ignored by Git via `.gitignore`):

| Dataset | Role | Flows | Benign % |
|---|---|---:|---:|
| `NF-CICIDS2018-v3` | Source | 20,115,529 | 87.07% |
| `NF-UNSW-NB15-v3` | Source | 2,365,424 | 94.60% |
| `NF-BoT-IoT-v3` | Source (balanced/auxiliary) | 16,933,808 | 0.31% |
| `NF-ToN-IoT-v3` | Locked blind target | 27,520,260 | 61.02% |

> `NF-ToN-IoT-v3` is kept strictly locked out of feature selection, scaling, and EDA tuning to preserve an honest blind cross-dataset evaluation (including unseen `mitm` and `ransomware` classes).

## Repository Structure

```text
.
├── .gitignore
├── datasets/                  # Local NetFlow v3 CSVs (not tracked in Git)
└── EDA/
    ├── README.md              # Detailed EDA notes, findings & design log
    ├── src/
    │   ├── config.py          # Dataset paths, column groups & canonical attack map
    │   └── data_loader.py     # Chunked sampling utilities for large CSVs
    ├── scripts/               # Numbered EDA & verification scripts (01–16)
    └── outputs/
        ├── figures/           # Generated plots
        └── tables/            # Summary CSV tables
```

## Key Highlights from EDA

- **Feature hygiene:** Identifies testbed fingerprints (`L4_SRC_PORT`, `L4_DST_PORT`, `MIN/MAX_TTL`, `L7_PROTO`, `TCP_WIN_MAX_*`, `ICMP_*`, sparse app fields), maps raw `PROTOCOL` to binary indicators, and decodes `TCP_FLAGS` into individual bits (`flag_syn`, `flag_ack`).
- **Temporal realism:** Audits out-of-order rows (`NF-UNSW-NB15-v3` has 14.18%), flow overlap (96–100%), and session gaps to support gap-aware windowing.
- **Dual-view multi-scale design:** Combines single-flow (`W=1`), `dst_grouped`, and `global` windows so sparse targeted attacks aren't diluted while loud volumetric attacks remain cleanly separated.
- **Zero-day & validation protocols:** Defines per-class chronological splits with purge buffers and within-source zero-day stress tests (`Z1`, `Z2`, `Z3`).

See [EDA/README.md](EDA/README.md) for the full findings log and tables.

## Getting Started

1. Place the four NetFlow v3 datasets inside `datasets/<DATASET_NAME>/data/`.
2. Create a Python virtual environment and install dependencies (`pandas`, `numpy`, `scikit-learn`, `lightgbm`, `matplotlib`, `scipy`).
3. Run any script from the `EDA/` directory, for example:
   ```bash
   cd EDA
   python scripts/01_dataset_inspection.py
   ```
