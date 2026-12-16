import sys
from pathlib import Path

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
    SOURCE_DATASETS,
    TABLES_DIR,
)

MAX_GAP_MS = 60_000  # Break attack episodes on >60s idle gap (consistent with Finding 3)
USECOLS = [
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
    "FLOW_DURATION_MILLISECONDS",
    "IN_BYTES",
    "OUT_BYTES",
    "IN_PKTS",
    "OUT_PKTS",
    "Attack",
]


def load_compact(dataset_name: str) -> pd.DataFrame:
    """Stream a dataset into compact dtypes and sort by FLOW_START_MILLISECONDS."""
    csv_path = DATASETS[dataset_name]["data"]
    print(f"\nLoading compact slice: {dataset_name} ...")
    parts = []

    for i, chunk in enumerate(
        pd.read_csv(csv_path, usecols=USECOLS, chunksize=DEFAULT_CHUNK_SIZE, low_memory=False),
        start=1,
    ):
        attack_clean = chunk["Attack"].astype(str).str.strip()
        s = pd.to_numeric(chunk["FLOW_START_MILLISECONDS"], errors="coerce")
        e = pd.to_numeric(chunk["FLOW_END_MILLISECONDS"], errors="coerce")
        valid = s.notna() & e.notna()

        sub = pd.DataFrame(
            {
                "start_ms": s[valid].to_numpy(dtype=np.int64),
                "end_ms": e[valid].to_numpy(dtype=np.int64),
                "dur_ms": pd.to_numeric(chunk.loc[valid, "FLOW_DURATION_MILLISECONDS"], errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=np.float32),
                "total_bytes": (
                    pd.to_numeric(chunk.loc[valid, "IN_BYTES"], errors="coerce").fillna(0.0)
                    + pd.to_numeric(chunk.loc[valid, "OUT_BYTES"], errors="coerce").fillna(0.0)
                ).to_numpy(dtype=np.float64),
                "total_pkts": (
                    pd.to_numeric(chunk.loc[valid, "IN_PKTS"], errors="coerce").fillna(0.0)
                    + pd.to_numeric(chunk.loc[valid, "OUT_PKTS"], errors="coerce").fillna(0.0)
                ).to_numpy(dtype=np.float64),
                "Attack": attack_clean[valid].to_numpy(),
            }
        )
        parts.append(sub)
        if i % 10 == 0:
            print(f"  read {i * DEFAULT_CHUNK_SIZE:,} rows...")

    df = pd.concat(parts, ignore_index=True)
    df["Attack"] = df["Attack"].astype("category")
    df = df.sort_values("start_ms", kind="mergesort").reset_index(drop=True)
    print(f"  Loaded & sorted {len(df):,} rows.")
    return df


def compute_episode_stats(df: pd.DataFrame, dataset_name: str, group_col: str) -> list[dict]:
    """
    Compute per-group flow size/duration stats AND attack-episode (burst) stats.
    An episode groups flows of the same attack separated by <= MAX_GAP_MS (60s).
    """
    rows = []
    for label, grp in df.groupby(group_col, observed=True, sort=False):
        if str(label) == "Benign":
            continue

        starts = grp["start_ms"].to_numpy()
        ends = grp["end_ms"].to_numpy()
        gaps = np.diff(starts) if len(starts) > 1 else np.array([], dtype=np.int64)
        ep_starts = np.concatenate([[0], np.where(gaps > MAX_GAP_MS)[0] + 1])
        ep_ends = np.concatenate([ep_starts[1:], [len(starts)]])

        ep_flow_counts = ep_ends - ep_starts
        ep_durations_s = np.maximum(
            0.0,
            np.array(
                [ends[a:b].max() - starts[a] for a, b in zip(ep_starts, ep_ends)],
                dtype=np.float64,
            )
            / 1000.0,
        )

        tb = grp["total_bytes"].to_numpy()
        tp = grp["total_pkts"].to_numpy()
        fd = grp["dur_ms"].to_numpy()

        rows.append(
            {
                "dataset": dataset_name,
                group_col: str(label),
                "total_flows": int(len(grp)),
                "num_episodes": int(len(ep_flow_counts)),
                "ep_flows_min": int(ep_flow_counts.min()),
                "ep_flows_mean": round(float(ep_flow_counts.mean()), 1),
                "ep_flows_median": round(float(np.median(ep_flow_counts)), 1),
                "ep_flows_max": int(ep_flow_counts.max()),
                "ep_dur_s_min": round(float(ep_durations_s.min()), 2),
                "ep_dur_s_mean": round(float(ep_durations_s.mean()), 2),
                "ep_dur_s_median": round(float(np.median(ep_durations_s)), 2),
                "ep_dur_s_max": round(float(ep_durations_s.max()), 2),
                "flow_bytes_min": round(float(tb.min()), 1),
                "flow_bytes_mean": round(float(tb.mean()), 1),
                "flow_bytes_median": round(float(np.median(tb)), 1),
                "flow_bytes_max": round(float(tb.max()), 1),
                "flow_pkts_min": round(float(tp.min()), 1),
                "flow_pkts_mean": round(float(tp.mean()), 1),
                "flow_pkts_median": round(float(np.median(tp)), 1),
                "flow_pkts_max": round(float(tp.max()), 1),
                "flow_dur_ms_min": round(float(fd.min()), 1),
                "flow_dur_ms_mean": round(float(fd.mean()), 1),
                "flow_dur_ms_max": round(float(fd.max()), 1),
            }
        )
    return rows


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    attack_rows = []
    family_rows = []

    print("=" * 80)
    print(f"ATTACK FLOW COUNT, SIZE & EPISODE DURATION AUDIT (gap break > {MAX_GAP_MS // 1000}s)")
    print(f"Source datasets only: {SOURCE_DATASETS}  (Blind target remains locked)")
    print("=" * 80)

    for name in SOURCE_DATASETS:
        df = load_compact(name)
        attack_rows.extend(compute_episode_stats(df, name, "Attack"))
        df["family"] = df["Attack"].astype(str).map(CANONICAL_ATTACK_MAP).astype("category")
        family_rows.extend(compute_episode_stats(df, name, "family"))

    df_attack = pd.DataFrame(attack_rows)
    df_family = pd.DataFrame(family_rows)

    p_att = TABLES_DIR / "attack_episode_stats.csv"
    p_fam = TABLES_DIR / "canonical_attack_episode_stats.csv"
    df_attack.to_csv(p_att, index=False)
    df_family.to_csv(p_fam, index=False)

    show_ep = [
        "dataset", "Attack", "total_flows", "num_episodes",
        "ep_flows_min", "ep_flows_mean", "ep_flows_median", "ep_flows_max",
        "ep_dur_s_min", "ep_dur_s_mean", "ep_dur_s_max",
    ]
    print("\n" + "=" * 80)
    print("PER-ATTACK EPISODE FLOW COUNT & DURATION (seconds)")
    print(df_attack[show_ep].to_string(index=False))

    show_sz = [
        "dataset", "Attack",
        "flow_bytes_min", "flow_bytes_mean", "flow_bytes_median", "flow_bytes_max",
        "flow_pkts_min", "flow_pkts_mean", "flow_pkts_max",
    ]
    print("\n" + "=" * 80)
    print("PER-ATTACK SINGLE-FLOW SIZE (TOTAL BYTES & PACKETS)")
    print(df_attack[show_sz].to_string(index=False))

    show_fam = [
        "dataset", "family", "total_flows", "num_episodes",
        "ep_flows_min", "ep_flows_mean", "ep_flows_median", "ep_flows_max",
        "ep_dur_s_mean", "ep_dur_s_max", "flow_bytes_mean", "flow_pkts_mean",
    ]
    print("\n" + "=" * 80)
    print("CROSS-DATASET COMPARISON BY CANONICAL FAMILY")
    print(df_family[show_fam].to_string(index=False))

    print(f"\nSaved: {p_att}")
    print(f"Saved: {p_fam}")


if __name__ == "__main__":
    main()
