import sys
from collections import Counter
from pathlib import Path

import pandas as pd

# Allow running from either EDA/ or EDA/scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATASETS, DEFAULT_CHUNK_SIZE, TABLES_DIR

AUDIT_COLS = [
    "Label",
    "Attack",
    "PROTOCOL",
    "L7_PROTO",
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
]


def audit_dataset(name: str, csv_path: Path) -> tuple[dict, list[dict]]:
    """Stream one dataset in chunks and collect label, protocol, and time-span stats."""
    total_rows = 0
    benign_rows = 0
    attack_counter: Counter = Counter()
    proto_set: set = set()
    l7_set: set = set()
    min_start = None
    max_end = None

    print(f"\nScanning {name} ...")
    chunks = pd.read_csv(
        csv_path,
        usecols=AUDIT_COLS,
        chunksize=DEFAULT_CHUNK_SIZE,
        low_memory=False,
    )

    for i, chunk in enumerate(chunks, start=1):
        total_rows += len(chunk)
        benign_rows += int((chunk["Label"] == 0).sum())

        vc = chunk["Attack"].astype(str).str.strip().value_counts()
        attack_counter.update(vc.to_dict())

        proto_set.update(chunk["PROTOCOL"].dropna().unique().tolist())
        l7_set.update(chunk["L7_PROTO"].dropna().unique().tolist())

        s = pd.to_numeric(chunk["FLOW_START_MILLISECONDS"], errors="coerce")
        e = pd.to_numeric(chunk["FLOW_END_MILLISECONDS"], errors="coerce")
        s_min = s.min()
        e_max = e.max()
        if pd.notna(s_min):
            min_start = s_min if min_start is None else min(min_start, s_min)
        if pd.notna(e_max):
            max_end = e_max if max_end is None else max(max_end, e_max)

        if i % 10 == 0:
            print(f"  processed {total_rows:,} rows...")

    attack_rows = total_rows - benign_rows
    span_hours = (
        (max_end - min_start) / (1000.0 * 3600.0)
        if (min_start is not None and max_end is not None)
        else float("nan")
    )

    summary = {
        "dataset": name,
        "total_rows": total_rows,
        "benign_rows": benign_rows,
        "benign_pct": round(100.0 * benign_rows / max(total_rows, 1), 2),
        "attack_rows": attack_rows,
        "attack_pct": round(100.0 * attack_rows / max(total_rows, 1), 2),
        "num_attack_labels": len([k for k in attack_counter if k.lower() != "benign"]),
        "unique_protocols": len(proto_set),
        "unique_l7_protos": len(l7_set),
        "min_start_ms": min_start,
        "max_end_ms": max_end,
        "time_span_hours": round(span_hours, 2) if pd.notna(span_hours) else None,
        "time_span_days": round(span_hours / 24.0, 2) if pd.notna(span_hours) else None,
    }

    dist_rows = [
        {
            "dataset": name,
            "Attack": attack_label,
            "count": count,
            "pct_of_dataset": round(100.0 * count / max(total_rows, 1), 4),
        }
        for attack_label, count in attack_counter.most_common()
    ]

    print(f"  Done: {total_rows:,} rows | Benign: {summary['benign_pct']:.2f}% | "
          f"Attack labels: {summary['num_attack_labels']} | "
          f"Span: {summary['time_span_days']} days")
    return summary, dist_rows


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    summaries = []
    all_dist_rows = []

    for name, paths in DATASETS.items():
        summary, dist_rows = audit_dataset(name, paths["data"])
        summaries.append(summary)
        all_dist_rows.extend(dist_rows)

    df_summary = pd.DataFrame(summaries)
    df_dist = pd.DataFrame(all_dist_rows)

    summary_path = TABLES_DIR / "dataset_summary.csv"
    dist_path = TABLES_DIR / "attack_distribution.csv"
    df_summary.to_csv(summary_path, index=False)
    df_dist.to_csv(dist_path, index=False)

    print("\n" + "=" * 80)
    print("DATASET REALISM SUMMARY")
    print(df_summary.to_string(index=False))

    print("\n" + "=" * 80)
    print("ATTACK LABEL DISTRIBUTIONS")
    for name in DATASETS:
        print(f"\n--- {name} ---")
        sub = df_dist[df_dist["dataset"] == name][["Attack", "count", "pct_of_dataset"]]
        print(sub.to_string(index=False))

    print(f"\nSaved: {summary_path}")
    print(f"Saved: {dist_path}")


if __name__ == "__main__":
    main()
