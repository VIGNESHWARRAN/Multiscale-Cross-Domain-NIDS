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


def scan_dst_ips(name: str) -> list[dict]:
    """Exact full-dataset IPV4_DST_ADDR cardinality, singleton rate, and heavy hitters."""
    csv_path = DATASETS[name]["data"]
    print(f"\nScanning IPV4_DST_ADDR cardinality: {name} ...")

    cnt_all: Counter = Counter()
    cnt_ben: Counter = Counter()
    cnt_att: Counter = Counter()

    for chunk in pd.read_csv(
        csv_path,
        usecols=["IPV4_DST_ADDR", "Label"],
        chunksize=DEFAULT_CHUNK_SIZE,
        low_memory=False,
    ):
        ips = chunk["IPV4_DST_ADDR"].astype(str).str.strip()
        lbl = chunk["Label"].to_numpy()
        cnt_all.update(ips.value_counts().to_dict())
        cnt_ben.update(ips[lbl == 0].value_counts().to_dict())
        cnt_att.update(ips[lbl == 1].value_counts().to_dict())

    rows = []
    for split, c in [("All", cnt_all), ("Benign", cnt_ben), ("Attack", cnt_att)]:
        if not c:
            continue
        vals = np.array(list(c.values()), dtype=np.int64)
        total_flows = int(vals.sum())
        n_ips = int(len(vals))
        singleton_ips = int(np.sum(vals == 1))
        vals_sorted = np.sort(vals)[::-1]

        rows.append(
            {
                "dataset": name,
                "split": split,
                "unique_dst_ips": n_ips,
                "total_flows": total_flows,
                "flows_per_ip_median": round(float(np.median(vals)), 1),
                "flows_per_ip_p90": round(float(np.percentile(vals, 90)), 1),
                "flows_per_ip_p99": round(float(np.percentile(vals, 99)), 1),
                "flows_per_ip_max": int(vals_sorted[0]),
                "singleton_ip_pct": round(100.0 * singleton_ips / max(n_ips, 1), 2),
                "singleton_flow_pct": round(100.0 * singleton_ips / max(total_flows, 1), 4),
                "top1_ip_flow_pct": round(100.0 * float(vals_sorted[0]) / max(total_flows, 1), 2),
                "top5_ip_flow_pct": round(100.0 * float(vals_sorted[:5].sum()) / max(total_flows, 1), 2),
                "top10_ip_flow_pct": round(100.0 * float(vals_sorted[:10].sum()) / max(total_flows, 1), 2),
            }
        )
    return rows


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CHECK #4: IPV4_DST_ADDR CARDINALITY, SINGLETON RATE & HEAVY HITTERS")
    print(f"Datasets: {SOURCE_DATASETS}")
    print("=" * 80)

    all_rows = []
    for name in SOURCE_DATASETS:
        all_rows.extend(scan_dst_ips(name))

    df = pd.DataFrame(all_rows)
    out_csv = TABLES_DIR / "dst_ip_cardinality.csv"
    df.to_csv(out_csv, index=False)

    print("\n" + df.to_string(index=False))

    # Plot top-1 / top-5 / top-10 heavy-hitter concentration for Attack vs Benign
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(SOURCE_DATASETS))
    short = [n.replace("NF-", "").replace("-v3", "") for n in SOURCE_DATASETS]
    w = 0.25

    for ax, split, title in [
        (axes[0], "Benign", "Benign Traffic — Top Victim/Dst IP Concentration"),
        (axes[1], "Attack", "Attack Traffic — Top Victim/Dst IP Concentration"),
    ]:
        sub = df[df["split"] == split].set_index("dataset").reindex(SOURCE_DATASETS)
        ax.bar(x - w, sub["top1_ip_flow_pct"], width=w, label="Top 1 IP")
        ax.bar(x, sub["top5_ip_flow_pct"], width=w, label="Top 5 IPs")
        ax.bar(x + w, sub["top10_ip_flow_pct"], width=w, label="Top 10 IPs")
        ax.set_xticks(x)
        ax.set_xticklabels(short)
        ax.set_ylabel("% of flows")
        ax.set_ylim(0, 105)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")

    plt.suptitle("Check #4: Destination IP Concentration (dst_grouped Window Feasibility)", fontsize=12)
    plt.tight_layout()
    fig_path = FIGURES_DIR / "dst_ip_concentration.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)

    print(f"\nSaved: {out_csv}")
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
