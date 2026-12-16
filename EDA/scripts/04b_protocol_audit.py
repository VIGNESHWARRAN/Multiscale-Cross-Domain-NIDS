import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Allow running from either EDA/ or EDA/scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CANONICAL_ATTACK_MAP,
    DATASETS,
    DEFAULT_CHUNK_SIZE,
    FIGURES_DIR,
    SOURCE_DATASETS,
    TABLES_DIR,
)

PROTO_NAMES = {
    1: "ICMP",
    2: "IGMP",
    6: "TCP",
    17: "UDP",
    58: "ICMPv6",
    132: "SCTP",
}


def scan_protocol(name: str) -> tuple[Counter, Counter, Counter, dict[int, Counter]]:
    """Exact full-dataset PROTOCOL counts overall, Benign, Attack, and by family for rare protos."""
    csv_path = DATASETS[name]["data"]
    all_cnt: Counter = Counter()
    ben_cnt: Counter = Counter()
    att_cnt: Counter = Counter()
    rare_by_fam: dict[str, Counter] = {}

    print(f"Scanning PROTOCOL: {name} ...")
    for chunk in pd.read_csv(
        csv_path,
        usecols=["PROTOCOL", "Label", "Attack"],
        chunksize=DEFAULT_CHUNK_SIZE,
        low_memory=False,
    ):
        proto = pd.to_numeric(chunk["PROTOCOL"], errors="coerce").fillna(-1).astype(int)
        lbl = chunk["Label"].to_numpy()
        all_cnt.update(proto.value_counts().to_dict())
        ben_cnt.update(proto[lbl == 0].value_counts().to_dict())
        att_cnt.update(proto[lbl == 1].value_counts().to_dict())

        rare_mask = ~proto.isin([1, 6, 17])
        if rare_mask.any():
            fams = chunk.loc[rare_mask, "Attack"].astype(str).str.strip().map(CANONICAL_ATTACK_MAP)
            for fam, cnt in fams.value_counts().items():
                rare_by_fam.setdefault(str(fam), Counter())["rare_proto_rows"] += int(cnt)

    return all_cnt, ben_cnt, att_cnt, rare_by_fam


def tvd(p_map: dict, q_map: dict) -> float:
    """Total Variation Distance between two probability distributions (0 = identical, 1 = disjoint)."""
    keys = set(p_map) | set(q_map)
    return 0.5 * sum(abs(p_map.get(k, 0.0) - q_map.get(k, 0.0)) for k in keys)


def to_prob(cnt: Counter, group_rare: bool = False) -> dict:
    total = sum(cnt.values())
    if total == 0:
        return {}
    if not group_rare:
        return {k: v / total for k, v in cnt.items()}
    grouped = {
        "TCP(6)": cnt.get(6, 0) / total,
        "UDP(17)": cnt.get(17, 0) / total,
        "ICMP(1)": cnt.get(1, 0) / total,
        "Other": sum(v for k, v in cnt.items() if k not in (1, 6, 17)) / total,
    }
    return grouped


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    counts_all = {}
    counts_ben = {}
    counts_att = {}
    dist_rows = []
    bucket_summary = []

    for name in SOURCE_DATASETS:
        all_c, ben_c, att_c, rare_fam = scan_protocol(name)
        counts_all[name] = all_c
        counts_ben[name] = ben_c
        counts_att[name] = att_c

        total = sum(all_c.values())
        ben_tot = sum(ben_c.values())
        att_tot = sum(att_c.values())
        other_all = sum(v for k, v in all_c.items() if k not in (1, 6, 17))
        other_ben = sum(v for k, v in ben_c.items() if k not in (1, 6, 17))
        other_att = sum(v for k, v in att_c.items() if k not in (1, 6, 17))

        bucket_summary.append(
            {
                "dataset": name,
                "unique_protos": len(all_c),
                "tcp_pct": round(100.0 * all_c.get(6, 0) / max(total, 1), 3),
                "udp_pct": round(100.0 * all_c.get(17, 0) / max(total, 1), 3),
                "icmp_pct": round(100.0 * all_c.get(1, 0) / max(total, 1), 3),
                "other_pct_all": round(100.0 * other_all / max(total, 1), 3),
                "other_pct_benign": round(100.0 * other_ben / max(ben_tot, 1), 3),
                "other_pct_attack": round(100.0 * other_att / max(att_tot, 1), 3),
                "attack_share_of_other_pct": round(100.0 * other_att / max(other_all, 1), 2) if other_all else 0.0,
            }
        )

        print(f"\n--- {name} (unique={len(all_c)}, total={total:,}) ---")
        for proto_id, cnt in all_c.most_common(10):
            pname = PROTO_NAMES.get(proto_id, f"proto_{proto_id}")
            pct = 100.0 * cnt / total
            att_share = 100.0 * att_c.get(proto_id, 0) / max(cnt, 1)
            print(f"  {proto_id:3d} ({pname:<7}): {cnt:10,} ({pct:7.3f}%) | attack share: {att_share:5.1f}%")
            dist_rows.append(
                {
                    "dataset": name,
                    "protocol": proto_id,
                    "name": pname,
                    "count": cnt,
                    "pct": round(pct, 4),
                    "benign_count": ben_c.get(proto_id, 0),
                    "attack_count": att_c.get(proto_id, 0),
                    "attack_share_pct": round(att_share, 2),
                }
            )
        if rare_fam:
            print(f"  Rare (!=1,6,17) by family: { {k: v['rare_proto_rows'] for k, v in rare_fam.items()} }")

    df_buckets = pd.DataFrame(bucket_summary)
    df_top = pd.DataFrame(dist_rows)

    print("\n" + "=" * 80)
    print("TCP / UDP / ICMP / OTHER BREAKDOWN (ALL vs BENIGN vs ATTACK)")
    print(df_buckets.to_string(index=False))

    # Cross-dataset Total Variation Distance (TVD): Raw vs Grouped {TCP, UDP, ICMP, Other}
    shift_rows = []
    for ds_a, ds_b in combinations(SOURCE_DATASETS, 2):
        for split_name, cmap in [("Benign", counts_ben), ("Attack", counts_att), ("All", counts_all)]:
            tvd_raw = tvd(to_prob(cmap[ds_a], group_rare=False), to_prob(cmap[ds_b], group_rare=False))
            tvd_grp = tvd(to_prob(cmap[ds_a], group_rare=True), to_prob(cmap[ds_b], group_rare=True))
            # Check raw numeric mean shift if treated as continuous integer
            mean_a = sum(k * v for k, v in cmap[ds_a].items()) / max(sum(cmap[ds_a].values()), 1)
            mean_b = sum(k * v for k, v in cmap[ds_b].items()) / max(sum(cmap[ds_b].values()), 1)
            shift_rows.append(
                {
                    "pair": f"{ds_a.replace('NF-','').replace('-v3','')} vs {ds_b.replace('NF-','').replace('-v3','')}",
                    "split": split_name,
                    "tvd_raw_discrete": round(tvd_raw, 4),
                    "tvd_grouped_4way": round(tvd_grp, 4),
                    "raw_numeric_mean_diff": round(abs(mean_a - mean_b), 3),
                }
            )

    df_shift = pd.DataFrame(shift_rows)
    print("\n" + "=" * 80)
    print("SHIFT COMPARISON: RAW DISCRETE PROTOCOL vs GROUPED {TCP, UDP, ICMP, Other}")
    print(df_shift.to_string(index=False))

    p_top = TABLES_DIR / "protocol_distribution.csv"
    p_shift = TABLES_DIR / "protocol_shift_comparison.csv"
    df_top.to_csv(p_top, index=False)
    df_shift.to_csv(p_shift, index=False)

    # Plot stacked bar of TCP / UDP / ICMP / Other across source datasets
    cats = ["tcp_pct", "udp_pct", "icmp_pct", "other_pct_all"]
    labels = ["TCP (6)", "UDP (17)", "ICMP (1)", "Other (long tail)"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(SOURCE_DATASETS))
    short_names = [n.replace("NF-", "").replace("-v3", "") for n in SOURCE_DATASETS]

    bottom = np.zeros(len(SOURCE_DATASETS))
    for col, lbl, clr in zip(cats, labels, colors):
        vals = df_buckets[col].to_numpy()
        axes[0].bar(x, vals, bottom=bottom, label=lbl, color=clr)
        bottom += vals
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names)
    axes[0].set_ylabel("% of all flows")
    axes[0].set_title("Protocol Composition (All Flows)")
    axes[0].legend(fontsize=8)

    w = 0.35
    axes[1].bar(x - w / 2, df_buckets["other_pct_benign"], width=w, label="Other % (Benign)", color="#4c72b0")
    axes[1].bar(x + w / 2, df_buckets["other_pct_attack"], width=w, label="Other % (Attack)", color="#c44e52")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names)
    axes[1].set_ylabel("% non-TCP/UDP/ICMP flows")
    axes[1].set_title("Rare Protocols (!=1,6,17): Benign vs Attack")
    axes[1].legend(fontsize=8)

    plt.suptitle("Exact Full-Dataset PROTOCOL Distribution Audit (Source Datasets)", fontsize=12)
    plt.tight_layout()
    fig_path = FIGURES_DIR / "protocol_tcp_udp_icmp_other.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)

    print(f"\nSaved: {p_top}")
    print(f"Saved: {p_shift}")
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
