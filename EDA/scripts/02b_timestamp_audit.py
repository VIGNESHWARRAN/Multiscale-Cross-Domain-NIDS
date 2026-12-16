import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running from either EDA/ or EDA/scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATASETS, DEFAULT_CHUNK_SIZE, TABLES_DIR, TIMESTAMP_COLS


def audit_timestamps(name: str, csv_path: Path) -> dict:
    """Audit sort order, interval overlaps, gaps, and active days for one dataset."""
    print(f"\nAuditing timestamps: {name} ...")
    starts_list = []
    ends_list = []
    invalid_rows = 0

    for chunk in pd.read_csv(
        csv_path,
        usecols=TIMESTAMP_COLS,
        chunksize=DEFAULT_CHUNK_SIZE,
        low_memory=False,
    ):
        s = pd.to_numeric(chunk["FLOW_START_MILLISECONDS"], errors="coerce")
        e = pd.to_numeric(chunk["FLOW_END_MILLISECONDS"], errors="coerce")
        valid = s.notna() & e.notna()
        invalid_rows += int((~valid).sum())
        starts_list.append(s[valid].to_numpy(dtype=np.int64))
        ends_list.append(e[valid].to_numpy(dtype=np.int64))

    starts = np.concatenate(starts_list)
    ends = np.concatenate(ends_list)
    n = len(starts)

    # 1. Is the CSV already sorted by FLOW_START_MILLISECONDS?
    out_of_order = int(np.sum(starts[1:] < starts[:-1])) if n > 1 else 0
    out_of_order_pct = round(100.0 * out_of_order / max(n - 1, 1), 2)

    # 2. Sort chronologically by start time to inspect true overlaps & gaps
    order = np.argsort(starts, kind="mergesort")
    starts_s = starts[order]
    ends_s = ends[order]

    # Running max end time catches overlapping concurrent flows accurately
    # (even when a short flow sits inside a much longer earlier flow)
    running_max_end = np.maximum.accumulate(ends_s[:-1])
    overlap_prev = int(np.sum(starts_s[1:] < ends_s[:-1])) if n > 1 else 0
    overlap_any_earlier = int(np.sum(starts_s[1:] < running_max_end)) if n > 1 else 0

    # 3. Inter-start gaps (in seconds)
    gaps_sec = (starts_s[1:] - starts_s[:-1]) / 1000.0 if n > 1 else np.array([0.0])
    # Positive idle gaps where no earlier flow is still active
    idle_gaps_sec = (starts_s[1:] - running_max_end) / 1000.0
    idle_gaps_pos = idle_gaps_sec[idle_gaps_sec > 0]

    # 4. Distinct UTC calendar days & hours with traffic
    day_ids = starts_s // (1000 * 86400)
    hour_ids = starts_s // (1000 * 3600)
    active_days = int(len(np.unique(day_ids)))
    active_hours = int(len(np.unique(hour_ids)))
    span_days = (starts_s[-1] - starts_s[0]) / (1000.0 * 86400.0) if n > 1 else 0.0
    span_hours = span_days * 24.0

    result = {
        "dataset": name,
        "valid_rows": n,
        "invalid_ts_rows": invalid_rows,
        "out_of_order_pct": out_of_order_pct,
        "overlap_prev_pct": round(100.0 * overlap_prev / max(n - 1, 1), 2),
        "overlap_any_earlier_pct": round(100.0 * overlap_any_earlier / max(n - 1, 1), 2),
        "start_gap_median_s": round(float(np.median(gaps_sec)), 4),
        "start_gap_p95_s": round(float(np.percentile(gaps_sec, 95)), 4),
        "start_gap_p99_s": round(float(np.percentile(gaps_sec, 99)), 4),
        "start_gap_max_hr": round(float(gaps_sec.max() / 3600.0), 2),
        "idle_gaps_gt_1m": int(np.sum(idle_gaps_pos > 60)),
        "idle_gaps_gt_1h": int(np.sum(idle_gaps_pos > 3600)),
        "idle_gaps_gt_1d": int(np.sum(idle_gaps_pos > 86400)),
        "active_days": active_days,
        "span_days": round(span_days, 2),
        "active_hours": active_hours,
        "span_hours": round(span_hours, 2),
        "active_hour_pct": round(100.0 * active_hours / max(span_hours, 1.0), 2),
    }

    print(
        f"  Done: out-of-order={out_of_order_pct}% | "
        f"overlap(any earlier)={result['overlap_any_earlier_pct']}% | "
        f"active hours={active_hours}/{span_hours:.0f} ({result['active_hour_pct']}%) | "
        f"idle gaps >1h={result['idle_gaps_gt_1h']}"
    )
    return result


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    results = [audit_timestamps(name, paths["data"]) for name, paths in DATASETS.items()]

    df = pd.DataFrame(results)
    out_path = TABLES_DIR / "timestamp_audit.csv"
    df.to_csv(out_path, index=False)

    print("\n" + "=" * 80)
    print("TIMESTAMP CONTINUITY, OVERLAP & GAP AUDIT")
    print(df.to_string(index=False))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
