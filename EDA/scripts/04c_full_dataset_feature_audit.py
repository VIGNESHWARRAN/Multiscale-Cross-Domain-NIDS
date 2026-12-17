import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running from either EDA/ or EDA/scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ALL_NUMERIC_COLS,
    CANONICAL_ATTACK_MAP,
    DATASETS,
    DEFAULT_CHUNK_SIZE,
    SOURCE_DATASETS,
    TABLES_DIR,
)

BATCH_SIZE = 5  # 10 passes over each source CSV for all 49 numeric columns


def ks_and_wasserstein_1d(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Exact two-sample KS statistic and 1-Wasserstein distance in pure NumPy."""
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan
    a_sorted = np.sort(a)
    b_sorted = np.sort(b)
    all_vals = np.concatenate([a_sorted, b_sorted])
    all_vals.sort(kind="mergesort")
    cdf_a = np.searchsorted(a_sorted, all_vals, side="right") / len(a_sorted)
    cdf_b = np.searchsorted(b_sorted, all_vals, side="right") / len(b_sorted)
    diffs = np.abs(cdf_a - cdf_b)
    deltas = np.diff(all_vals)
    w1 = float(np.sum(diffs[:-1] * deltas)) if len(deltas) > 0 else 0.0
    return float(np.max(diffs)), w1


def pooled_standardize(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standardize two arrays using pooled stats after p0.5–p99.5 clipping."""
    pooled = np.concatenate([a, b])
    lo, hi = np.percentile(pooled, [0.5, 99.5])
    if hi > lo:
        pooled_c = np.clip(pooled, lo, hi)
        a_c = np.clip(a, lo, hi)
        b_c = np.clip(b, lo, hi)
    else:
        pooled_c, a_c, b_c = pooled, a, b
    std = float(np.std(pooled_c))
    if std < 1e-12:
        return np.zeros_like(a_c), np.zeros_like(b_c)
    mean = float(np.mean(pooled_c))
    return (a_c - mean) / std, (b_c - mean) / std


def sorted_mode_stats(arr_sorted: np.ndarray) -> tuple[int, float]:
    """Compute nunique and mode % on an already-sorted 1D float64 array in O(N)."""
    n = len(arr_sorted)
    if n == 0:
        return 0, 0.0
    diffs = np.flatnonzero(arr_sorted[1:] != arr_sorted[:-1]) + 1
    starts = np.concatenate(([0], diffs))
    ends = np.concatenate((diffs, [n]))
    counts = ends - starts
    return int(len(counts)), round(100.0 * float(counts.max()) / n, 2)


def load_batch_arrays(
    dataset_name: str,
    batch_cols: list[str],
) -> dict[str, object]:
    """Stream one dataset for a small batch of columns + timestamp, sorted chronologically."""
    csv_path = DATASETS[dataset_name]["data"]
    usecols = ["FLOW_START_MILLISECONDS", "Label", "Attack"] + batch_cols

    ts_parts: list[np.ndarray] = []
    ben_parts: list[np.ndarray] = []
    dos_parts: list[np.ndarray] = []
    col_parts: dict[str, list[np.ndarray]] = {c: [] for c in batch_cols}

    for chunk in pd.read_csv(
        csv_path,
        usecols=usecols,
        chunksize=DEFAULT_CHUNK_SIZE,
        low_memory=False,
    ):
        ts = pd.to_numeric(chunk["FLOW_START_MILLISECONDS"], errors="coerce").to_numpy(dtype=np.int64)
        fam = chunk["Attack"].astype(str).str.strip().map(CANONICAL_ATTACK_MAP)
        is_ben = (chunk["Label"].to_numpy() == 0)
        is_dos = (fam == "DoS/DDoS").to_numpy()

        ts_parts.append(ts)
        ben_parts.append(is_ben)
        dos_parts.append(is_dos)
        for c in batch_cols:
            vals = pd.to_numeric(chunk[c], errors="coerce").to_numpy(dtype=np.float64)
            col_parts[c].append(vals)

    ts_all = np.concatenate(ts_parts)
    order = np.argsort(ts_all, kind="mergesort")
    is_ben_all = np.concatenate(ben_parts)[order]
    is_dos_all = np.concatenate(dos_parts)[order]

    cols_sorted = {c: np.concatenate(col_parts[c])[order] for c in batch_cols}
    return {
        "n_total": len(ts_all),
        "is_ben": is_ben_all,
        "is_dos": is_dos_all,
        "cols": cols_sorted,
    }


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    batches = [
        ALL_NUMERIC_COLS[i : i + BATCH_SIZE]
        for i in range(0, len(ALL_NUMERIC_COLS), BATCH_SIZE)
    ]

    print("=" * 80)
    print(f"FULL-DATASET EXACT FEATURE AUDIT ({len(ALL_NUMERIC_COLS)} cols across {len(batches)} batches)")
    print(f"Source datasets (100% rows): {SOURCE_DATASETS}")
    print("NF-ToN-IoT-v3 remains strictly locked.")
    print("=" * 80)

    summary_rows: list[dict] = []
    per_ds_rows: list[dict] = []

    for b_idx, batch_cols in enumerate(batches, start=1):
        print(f"\n[Batch {b_idx}/{len(batches)}] Loading columns: {batch_cols}")
        ds_data = {ds: load_batch_arrays(ds, batch_cols) for ds in SOURCE_DATASETS}

        for col in batch_cols:
            ben_arrays: dict[str, np.ndarray] = {}
            dos_arrays: dict[str, np.ndarray] = {}
            temporal_w1s: list[float] = []
            max_mode = 0.0
            zero_pcts: list[float] = []

            for ds in SOURCE_DATASETS:
                raw = ds_data[ds]["cols"][col]
                is_ben = ds_data[ds]["is_ben"]
                is_dos = ds_data[ds]["is_dos"]

                finite_mask = np.isfinite(raw)
                bad_pct = 100.0 * float((~finite_mask).sum()) / max(len(raw), 1)
                vals = raw[finite_mask]
                zero_pct = 100.0 * float((vals == 0).sum()) / max(len(vals), 1)
                zero_pcts.append(zero_pct)

                vals_sorted = np.sort(vals)
                nunique, mode_pct = sorted_mode_stats(vals_sorted)
                max_mode = max(max_mode, mode_pct)

                per_ds_rows.append(
                    {
                        "feature": col,
                        "dataset": ds,
                        "total_rows": len(raw),
                        "bad_pct": round(bad_pct, 4),
                        "zero_pct": round(zero_pct, 2),
                        "nunique": nunique,
                        "mode_pct": mode_pct,
                        "min": float(vals_sorted[0]) if len(vals_sorted) else np.nan,
                        "p50": float(vals_sorted[len(vals_sorted) // 2]) if len(vals_sorted) else np.nan,
                        "p95": float(vals_sorted[int(0.95 * (len(vals_sorted) - 1))]) if len(vals_sorted) else np.nan,
                        "max": float(vals_sorted[-1]) if len(vals_sorted) else np.nan,
                        "mean": float(np.mean(vals_sorted)) if len(vals_sorted) else np.nan,
                        "std": float(np.std(vals_sorted)) if len(vals_sorted) else np.nan,
                    }
                )

                ben_vals = raw[finite_mask & is_ben]
                ben_arrays[ds] = ben_vals
                dos_arrays[ds] = raw[finite_mask & is_dos]

                # Within-dataset Benign temporal drift (first 50% vs second 50% chronologically)
                if len(ben_vals) >= 100:
                    mid = len(ben_vals) // 2
                    b1, b2 = pooled_standardize(ben_vals[:mid], ben_vals[mid:])
                    _, tw1 = ks_and_wasserstein_1d(b1, b2)
                    temporal_w1s.append(tw1)

            ben_w1s, ben_kss, dos_w1s = [], [], []
            for ds_a, ds_b in combinations(SOURCE_DATASETS, 2):
                za, zb = pooled_standardize(ben_arrays[ds_a], ben_arrays[ds_b])
                ks, w1 = ks_and_wasserstein_1d(za, zb)
                ben_kss.append(ks)
                ben_w1s.append(w1)

                da, db = pooled_standardize(dos_arrays[ds_a], dos_arrays[ds_b])
                _, dw1 = ks_and_wasserstein_1d(da, db)
                dos_w1s.append(dw1)

            row = {
                "feature": col,
                "benign_w1_full": round(float(np.nanmean(ben_w1s)), 4),
                "benign_ks_full": round(float(np.nanmean(ben_kss)), 4),
                "dos_w1_full": round(float(np.nanmean(dos_w1s)), 4),
                "within_benign_temporal_w1": round(float(np.nanmean(temporal_w1s)), 4) if temporal_w1s else np.nan,
                "zero_gap_pct_full": round(float(max(zero_pcts) - min(zero_pcts)), 2),
                "max_mode_pct_full": round(max_mode, 2),
            }
            summary_rows.append(row)
            print(
                f"  {col:<28} | benign_w1={row['benign_w1_full']:.4f} | "
                f"dos_w1={row['dos_w1_full']:.4f} | temporal_w1={row['within_benign_temporal_w1']:.4f} | "
                f"max_mode={row['max_mode_pct_full']:.2f}%"
            )

    df_sum = pd.DataFrame(summary_rows).sort_values("benign_w1_full", ascending=False)
    df_per_ds = pd.DataFrame(per_ds_rows)

    sum_path = TABLES_DIR / "full_dataset_feature_audit.csv"
    ds_path = TABLES_DIR / "full_dataset_feature_stats_per_dataset.csv"
    df_sum.to_csv(sum_path, index=False)
    df_per_ds.to_csv(ds_path, index=False)

    print("\n" + "=" * 80)
    print("TOP 12 MOST SHIFTED (100% FULL-DATASET EXACT)")
    print(df_sum.head(12).to_string(index=False))
    print(f"\nSaved: {sum_path}")
    print(f"Saved: {ds_path}")


if __name__ == "__main__":
    main()
