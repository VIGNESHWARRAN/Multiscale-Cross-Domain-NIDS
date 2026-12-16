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


def sample_dataset_by_family(
    dataset_name: str,
    max_per_family: int = 20_000,
    per_chunk_cap: int = 2_000,
    usecols: list[str] | None = None,
    chunksize: int = DEFAULT_CHUNK_SIZE,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Stream a NetFlow v3 CSV in chunks and return a stratified sample capped at
    `max_per_family` rows per canonical attack family, sampled across the full file.
    """
    csv_path: Path = DATASETS[dataset_name]["data"]
    cols = usecols if usecols is not None else (LABEL_COLS + ALL_NUMERIC_COLS)

    buckets: dict[str, list[pd.DataFrame]] = {}
    print(f"Sampling {dataset_name} (target <= {max_per_family:,}/family) ...")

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

        for fam, group in chunk.groupby("family", sort=False):
            take = min(per_chunk_cap, len(group))
            sampled = group.sample(n=take, random_state=random_state + i)
            buckets.setdefault(fam, []).append(sampled)

        if i % 10 == 0:
            print(f"  scanned {i * chunksize:,} rows...")

    parts = []
    for fam, frames in buckets.items():
        combined = pd.concat(frames, ignore_index=True)
        if len(combined) > max_per_family:
            combined = combined.sample(n=max_per_family, random_state=random_state)
        parts.append(combined)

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
