import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Allow running from either EDA/ or EDA/scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATASETS, DEFAULT_CHUNK_SIZE, FIGURES_DIR, SOURCE_DATASETS, TABLES_DIR

APP_FIELDS = ["DNS_QUERY_ID", "DNS_QUERY_TYPE", "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE"]
USECOLS = ["L4_DST_PORT", "Label"] + APP_FIELDS


def scan_dataset(name: str) -> tuple[dict, list[dict], list[dict]]:
    """Exact full-dataset scan of L4_DST_PORT and sparse app fields."""
    csv_path = DATASETS[name]["data"]
    print(f"\nScanning ports & app fields: {name} ...")

    port_ben: Counter = Counter()
    port_att: Counter = Counter()
    app_nz_ben = {c: 0 for c in APP_FIELDS}
    app_nz_att = {c: 0 for c in APP_FIELDS}
    total_ben = 0
    total_att = 0

    for chunk in pd.read_csv(csv_path, usecols=USECOLS, chunksize=DEFAULT_CHUNK_SIZE, low_memory=False):
        lbl = chunk["Label"].to_numpy()
        is_att = lbl == 1
        is_ben = lbl == 0
        total_ben += int(is_ben.sum())
        total_att += int(is_att.sum())

        ports = pd.to_numeric(chunk["L4_DST_PORT"], errors="coerce").fillna(-1).astype(np.int64)
        port_ben.update(ports[is_ben].value_counts().to_dict())
        port_att.update(ports[is_att].value_counts().to_dict())

        for c in APP_FIELDS:
            vals = pd.to_numeric(chunk[c], errors="coerce").fillna(0.0).to_numpy()
            nz = vals != 0
            app_nz_ben[c] += int(np.sum(nz & is_ben))
            app_nz_att[c] += int(np.sum(nz & is_att))

    # Port concentration for 90% / 95% / 99% of attacks
    att_sorted = port_att.most_common()
    cum = 0
    ports_90 = ports_95 = ports_99 = 0
    for idx, (_, cnt) in enumerate(att_sorted, start=1):
        cum += cnt
        if ports_90 == 0 and cum >= 0.90 * total_att:
            ports_90 = idx
        if ports_95 == 0 and cum >= 0.95 * total_att:
            ports_95 = idx
        if ports_99 == 0 and cum >= 0.99 * total_att:
            ports_99 = idx

    # Semantic buckets: well-known (<1024), registered (1024-49151), ephemeral (>=49152)
    def bucketize(counter: Counter) -> dict[str, int]:
        out = {"well_known": 0, "registered": 0, "ephemeral": 0}
        for p, cnt in counter.items():
            if 0 <= p < 1024:
                out["well_known"] += cnt
            elif 1024 <= p < 49152:
                out["registered"] += cnt
            else:
                out["ephemeral"] += cnt
        return out

    b_ben = bucketize(port_ben)
    b_att = bucketize(port_att)

    bucket_row = {
        "dataset": name,
        "unique_att_ports": len(port_att),
        "unique_ben_ports": len(port_ben),
        "ports_for_90pct_att": ports_90,
        "ports_for_95pct_att": ports_95,
        "ports_for_99pct_att": ports_99,
        "ben_well_known_pct": round(100.0 * b_ben["well_known"] / max(total_ben, 1), 2),
        "ben_registered_pct": round(100.0 * b_ben["registered"] / max(total_ben, 1), 2),
        "ben_ephemeral_pct": round(100.0 * b_ben["ephemeral"] / max(total_ben, 1), 2),
        "att_well_known_pct": round(100.0 * b_att["well_known"] / max(total_att, 1), 2),
        "att_registered_pct": round(100.0 * b_att["registered"] / max(total_att, 1), 2),
        "att_ephemeral_pct": round(100.0 * b_att["ephemeral"] / max(total_att, 1), 2),
    }

    # Top 10 attack ports with conditional P(Attack | port)
    top_rows = []
    for p, a_cnt in port_att.most_common(10):
        b_cnt = port_ben.get(p, 0)
        tot_p = a_cnt + b_cnt
        top_rows.append(
            {
                "dataset": name,
                "L4_DST_PORT": p,
                "attack_count": a_cnt,
                "benign_count": b_cnt,
                "pct_of_dataset_attacks": round(100.0 * a_cnt / max(total_att, 1), 2),
                "p_attack_given_port": round(a_cnt / max(tot_p, 1), 4),
            }
        )

    app_rows = []
    for c in APP_FIELDS:
        app_rows.append(
            {
                "dataset": name,
                "feature": c,
                "nonzero_benign_pct": round(100.0 * app_nz_ben[c] / max(total_ben, 1), 3),
                "nonzero_attack_pct": round(100.0 * app_nz_att[c] / max(total_att, 1), 3),
            }
        )

    return bucket_row, top_rows, app_rows


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    bucket_rows = []
    top_rows = []
    app_rows = []
    for name in SOURCE_DATASETS:
        b, t, a = scan_dataset(name)
        bucket_rows.append(b)
        top_rows.extend(t)
        app_rows.extend(a)

    df_b = pd.DataFrame(bucket_rows)
    df_t = pd.DataFrame(top_rows)
    df_a = pd.DataFrame(app_rows)

    p_b = TABLES_DIR / "dst_port_buckets.csv"
    p_t = TABLES_DIR / "dst_port_bias.csv"
    p_a = TABLES_DIR / "app_fields_sparsity.csv"
    df_b.to_csv(p_b, index=False)
    df_t.to_csv(p_t, index=False)
    df_a.to_csv(p_a, index=False)

    print("\n" + "=" * 80)
    print("L4_DST_PORT CONCENTRATION & SEMANTIC BUCKETS")
    print(df_b.to_string(index=False))

    print("\n" + "=" * 80)
    print("TOP 10 ATTACK DESTINATION PORTS PER DATASET (with P(Attack | port))")
    print(df_t.to_string(index=False))

    print("\n" + "=" * 80)
    print("SPARSE APPLICATION FIELDS (% NON-ZERO IN BENIGN vs ATTACK)")
    print(df_a.to_string(index=False))

    # Plot semantic buckets side by side
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(SOURCE_DATASETS))
    short = [n.replace("NF-", "").replace("-v3", "") for n in SOURCE_DATASETS]
    cats = ["well_known", "registered", "ephemeral"]
    labels = ["Well-Known (<1024)", "Registered (1024–49151)", "Ephemeral (>=49152)"]
    colors = ["#1b9e77", "#d95f02", "#7570b3"]

    for ax, prefix, title in [
        (axes[0], "ben", "Benign Flows — L4_DST_PORT Buckets"),
        (axes[1], "att", "Attack Flows — L4_DST_PORT Buckets"),
    ]:
        bottom = np.zeros(len(SOURCE_DATASETS))
        for cat, lbl, clr in zip(cats, labels, colors):
            vals = df_b[f"{prefix}_{cat}_pct"].to_numpy()
            ax.bar(x, vals, bottom=bottom, label=lbl, color=clr)
            bottom += vals
        ax.set_xticks(x)
        ax.set_xticklabels(short)
        ax.set_ylabel("% of flows")
        ax.set_title(title)
        ax.legend(fontsize=8)

    plt.suptitle("Check #3: L4_DST_PORT Semantic Bucket Shift Across Source Datasets", fontsize=12)
    plt.tight_layout()
    fig_path = FIGURES_DIR / "dst_port_bias_audit.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)

    print(f"\nSaved: {p_b}")
    print(f"Saved: {p_t}")
    print(f"Saved: {p_a}")
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
