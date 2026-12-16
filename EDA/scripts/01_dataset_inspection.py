import sys
from pathlib import Path

import pandas as pd

# Allow running from either EDA/ or EDA/scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import COLUMN_GROUPS, DATASETS, LABEL_COLS, TIMESTAMP_COLS, V3_IAT_COLS


def verify_column_groups(dataset_cols: list[str]) -> None:
    """Verify config.COLUMN_GROUPS partitions the CSV columns with no gaps or overlaps."""
    seen: dict[str, str] = {}
    duplicates: list[str] = []

    for group_name, cols in COLUMN_GROUPS.items():
        for col in cols:
            if col in seen:
                duplicates.append(f"{col} (in {seen[col]} and {group_name})")
            seen[col] = group_name

    configured_set = set(seen.keys())
    dataset_set = set(dataset_cols)

    uncategorized = sorted(dataset_set - configured_set)
    extra_in_config = sorted(configured_set - dataset_set)

    print("\n" + "=" * 80)
    print("CONFIG COLUMN_GROUPS VERIFICATION")
    total_cfg = sum(len(cols) for cols in COLUMN_GROUPS.values())
    for group_name, cols in COLUMN_GROUPS.items():
        print(f"  {group_name:<28} : {len(cols):2d} cols")
    print(f"  {'TOTAL':<28} : {total_cfg:2d} cols (CSV has {len(dataset_cols)})")

    if duplicates:
        print(f"FAIL - duplicate columns in config: {duplicates}")
    if uncategorized:
        print(f"FAIL - CSV columns missing from config: {uncategorized}")
    if extra_in_config:
        print(f"FAIL - config columns not found in CSV: {extra_in_config}")
    if not (duplicates or uncategorized or extra_in_config):
        print("PASS - all 55 columns are categorized cleanly with zero overlaps or gaps.")


def main() -> None:
    schemas: dict[str, list[str]] = {}

    for name, paths in DATASETS.items():
        size_mb = paths["data"].stat().st_size / (1024 * 1024)
        print("=" * 80)
        print(f"Dataset: {name}  ({size_mb:,.1f} MB)")
        print(f"Path:    {paths['data']}")

        df_head = pd.read_csv(paths["data"], nrows=5)
        raw_cols = list(df_head.columns)
        stripped_cols = [c.strip() for c in raw_cols]
        whitespace_cols = [c for c in raw_cols if c != c.strip()]

        schemas[name] = stripped_cols

        print(f"Columns ({len(raw_cols)}): {stripped_cols}")
        if whitespace_cols:
            print(f"WARNING - columns with leading/trailing whitespace: {whitespace_cols}")
        else:
            print("Whitespace check: OK")

        missing_required = [
            c for c in (LABEL_COLS + TIMESTAMP_COLS + V3_IAT_COLS) if c not in stripped_cols
        ]
        if missing_required:
            print(f"WARNING - missing expected v3 columns: {missing_required}")
        else:
            print("Required v3 columns (labels, timestamps, IAT): OK")

        print("\nFirst 3 rows:")
        print(df_head.head(3).to_string())
        print()

    # Cross-dataset schema comparison
    print("=" * 80)
    print("SCHEMA CONSISTENCY CHECK")
    ref_name = next(iter(schemas))
    ref_set = set(schemas[ref_name])
    all_match = True

    for name, cols in schemas.items():
        col_set = set(cols)
        if col_set != ref_set:
            all_match = False
            only_in_ref = sorted(ref_set - col_set)
            only_in_cur = sorted(col_set - ref_set)
            print(f"DIFF vs {ref_name} -> {name}:")
            if only_in_ref:
                print(f"  Only in {ref_name}: {only_in_ref}")
            if only_in_cur:
                print(f"  Only in {name}: {only_in_cur}")

    if all_match:
        print(f"ALL {len(schemas)} datasets share the exact same {len(ref_set)} columns.")

    verify_column_groups(schemas[ref_name])

    # Print feature dictionary once (trimmed)
    feat_path = DATASETS[ref_name]["features"]
    df_features = pd.read_csv(feat_path)
    df_features["Feature"] = df_features["Feature"].astype(str).str.strip()
    print(f"\nFeature dictionary ({feat_path.name}): {len(df_features)} rows")
    print(df_features.to_string(index=False))


if __name__ == "__main__":
    main()
