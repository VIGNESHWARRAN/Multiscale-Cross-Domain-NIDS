import sys
from pathlib import Path

import pandas as pd

# Allow running from either EDA/ or EDA/scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CANONICAL_ATTACK_MAP, SOURCE_DATASETS, TABLES_DIR


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TABLES_DIR / "attack_distribution.csv")
    df = df[df["dataset"].isin(SOURCE_DATASETS)].copy()
    df["family"] = df["Attack"].map(CANONICAL_ATTACK_MAP)

    rows = []

    # Protocol Z1: Stealthy / Low-Rate Unseen Attacks held out from Train
    z1_holdout = {
        ("NF-CICIDS2018-v3", "Brute_Force_-Web"),
        ("NF-CICIDS2018-v3", "Brute_Force_-XSS"),
        ("NF-CICIDS2018-v3", "SQL_Injection"),
        ("NF-CICIDS2018-v3", "Infilteration"),
        ("NF-UNSW-NB15-v3", "Backdoor"),
        ("NF-UNSW-NB15-v3", "Analysis"),
        ("NF-UNSW-NB15-v3", "Shellcode"),
    }
    for _, r in df.iterrows():
        key = (r["dataset"], r["Attack"])
        role = "HOLDOUT_ZERODAY" if key in z1_holdout else "TRAIN_SEEN"
        rows.append({"protocol": "Z1_stealthy_unseen", "dataset": r["dataset"], "Attack": r["Attack"], "family": r["family"], "count": int(r["count"]), "role": role})

    # Protocol Z2: Cross-Source Unseen Family (Scanning/Recon removed completely from Train)
    for _, r in df.iterrows():
        if r["family"] == "Scanning/Recon":
            role = "HOLDOUT_ZERODAY_TARGET" if r["dataset"] == "NF-UNSW-NB15-v3" else "EXCLUDED_FROM_TRAIN"
        else:
            role = "TRAIN_SEEN"
        rows.append({"protocol": "Z2_unseen_recon_family", "dataset": r["dataset"], "Attack": r["Attack"], "family": r["family"], "count": int(r["count"]), "role": role})

    # Protocol Z3: Leave-One-Dataset-Out Benign Calibration Stress Test (hold out UNSW-NB15 completely)
    for _, r in df.iterrows():
        role = "BLIND_SOURCE_TEST" if r["dataset"] == "NF-UNSW-NB15-v3" else "TRAIN_SOURCES"
        rows.append({"protocol": "Z3_lodo_unsw_stress", "dataset": r["dataset"], "Attack": r["Attack"], "family": r["family"], "count": int(r["count"]), "role": role})

    df_out = pd.DataFrame(rows)
    out_csv = TABLES_DIR / "zero_day_split_protocols.csv"
    df_out.to_csv(out_csv, index=False)

    print("=" * 80)
    print("CHECK #10: WITHIN-SOURCE ZERO-DAY & STRESS-TEST PROTOCOL SUMMARY")
    print("=" * 80)
    summary = df_out.groupby(["protocol", "role"])["count"].agg(["count", "sum"]).rename(columns={"count": "n_classes", "sum": "total_flows"})
    print(summary.to_string())

    print("\nZ1 HELD-OUT ZERO-DAY CLASSES:")
    print(df_out[(df_out["protocol"] == "Z1_stealthy_unseen") & (df_out["role"] == "HOLDOUT_ZERODAY")][["dataset", "Attack", "family", "count"]].to_string(index=False))

    print("\nZ2 HELD-OUT RECON CLASSES:")
    print(df_out[(df_out["protocol"] == "Z2_unseen_recon_family") & (df_out["role"] != "TRAIN_SEEN")][["dataset", "Attack", "count", "role"]].to_string(index=False))

    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
