from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ALL_NUMERIC_COLS,
    CANONICAL_ATTACK_MAP,
    DATASETS,
    DEFAULT_CHUNK_SIZE,
    LABEL_COLS,
)


def _allocate_family_budget(
    atk_map: dict[str, pd.DataFrame],
    max_per_family: int,
    random_state: int,
) -> pd.DataFrame:
    """Distribute `max_per_family` evenly across Attack sub-classes, redistributing slack."""
    remaining_budget = max_per_family
    remaining_atks = sorted(atk_map.keys())
    selected: list[pd.DataFrame] = []

    while remaining_atks and remaining_budget > 0:
        share = max(1, remaining_budget // len(remaining_atks))
        small = [a for a in remaining_atks if len(atk_map[a]) <= share]
        if not small:
            base = remaining_budget // len(remaining_atks)
            rem = remaining_budget % len(remaining_atks)
            for idx, a in enumerate(remaining_atks):
                n_take = base + (1 if idx < rem else 0)
                if n_take > 0:
                    selected.append(
                        atk_map[a].sample(n=n_take, random_state=random_state + idx)
                    )
            break
        small_set = set(small)
        for a in small:
            df_a = atk_map[a]
            selected.append(df_a)
            remaining_budget -= len(df_a)
        remaining_atks = [a for a in remaining_atks if a not in small_set]

    return pd.concat(selected, ignore_index=True)


def sample_dataset_by_family(
    dataset_name: str,
    max_per_family: int = 20_000,
    per_chunk_cap: int = 2_000,
    usecols: list[str] | None = None,
    chunksize: int = DEFAULT_CHUNK_SIZE,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Stream a NetFlow v3 CSV in chunks using progressive thinning per (family, Attack)
    so RAM stays bounded at O(max_per_family) while covering the full file evenly.
    """
    csv_path: Path = DATASETS[dataset_name]["data"]
    cols = usecols if usecols is not None else (LABEL_COLS + ALL_NUMERIC_COLS)
    thin_threshold = max(2, 2 * max_per_family)

    buckets: dict[tuple[str, str], list[pd.DataFrame]] = {}
    buf_sizes: dict[tuple[str, str], int] = {}
    caps: dict[tuple[str, str], int] = {}
    print(f"Sampling {dataset_name} (target <= {max_per_family:,}/family, progressive thinning) ...")

    chunks = pd.read_csv(
        csv_path,
        usecols=cols,
        chunksize=chunksize,
        low_memory=False,
    )

    for i, chunk in enumerate(chunks, start=1):
        attack_clean = chunk["Attack"].astype(str).str.strip()
        chunk = chunk.assign(
            Attack=attack_clean,
            family=attack_clean.map(CANONICAL_ATTACK_MAP),
        )

        for (fam, atk), group in chunk.groupby(["family", "Attack"], sort=False):
            key = (str(fam), str(atk))
            cap = caps.get(key, per_chunk_cap)
            take = min(cap, len(group))
            sampled = group.sample(n=take, random_state=random_state + i)

            buckets.setdefault(key, []).append(sampled)
            buf_sizes[key] = buf_sizes.get(key, 0) + take

            while buf_sizes[key] >= thin_threshold:
                combined = pd.concat(buckets[key], ignore_index=True)
                halved = combined.sample(
                    n=len(combined) // 2,
                    random_state=random_state + i,
                )
                buckets[key] = [halved]
                buf_sizes[key] = len(halved)
                cap = max(1, cap // 2)
                caps[key] = cap

        if i % 10 == 0:
            print(f"  scanned {i * chunksize:,} rows...")

    fam_groups: dict[str, dict[str, pd.DataFrame]] = {}
    for (fam, atk), frames in buckets.items():
        fam_groups.setdefault(fam, {})[atk] = pd.concat(frames, ignore_index=True)

    parts = [
        _allocate_family_budget(atk_map, max_per_family, random_state)
        for atk_map in fam_groups.values()
    ]

    df_out = pd.concat(parts, ignore_index=True)
    df_out.insert(0, "dataset", dataset_name)

    counts = df_out["family"].value_counts().to_dict()
    print(f"  Sampled {len(df_out):,} rows: {counts}")
    return df_out


def clean_numeric_series(s: pd.Series) -> tuple[np.ndarray, float]:
    """
    Convert a pandas Series to float64, replacing +/-inf with NaN.
    Returns (finite_values, bad_pct_of_total).
    """
    arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
    total = len(arr)
    bad_mask = ~np.isfinite(arr)
    bad_pct = 100.0 * float(bad_mask.sum()) / max(total, 1)
    return arr[~bad_mask], bad_pct
