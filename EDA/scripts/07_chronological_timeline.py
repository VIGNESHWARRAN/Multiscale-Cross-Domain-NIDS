import sys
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


def audit_dataset_timeline(name: str) -> tuple[list[dict], pd.DataFrame]:
    """Stream timestamps + labels, sort chronologically, and audit a 70/30 split."""
    csv_path = DATASETS[name]["data"]
    print(f"\nScanning timeline: {name} ...")

    ts_list = []
    att_list = []
    for chunk in pd.read_csv(
        csv_path,
        usecols=["FLOW_START_MILLISECONDS", "Attack"],
        chunksize=DEFAULT_CHUNK_SIZE,
        low_memory=False,
    ):
        s = pd.to_numeric(chunk["FLOW_START_MILLISECONDS"], errors="coerce")
        valid = s.notna()
        ts_list.append(s[valid].to_numpy(dtype=np.int64))
        att_list.append(chunk.loc[valid, "Attack"].astype(str).str.strip().to_numpy())

    ts = np.concatenate(ts_list)
    att = np.concatenate(att_list)
    order = np.argsort(ts, kind="mergesort")
    ts = ts[order]
    att = att[order]

    n = len(ts)
    split_idx = int(n * 0.70)
    is_val = np.arange(n) >= split_idx

    df = pd.DataFrame({"ts": ts, "Attack": att, "is_val": is_val})
    df["Attack"] = df["Attack"].astype("category")
    df["family"] = df["Attack"].astype(str).map(CANONICAL_ATTACK_MAP).astype("category")

    rows = []
    for label, grp in df.groupby("Attack", observed=True):
        tot = len(grp)
        n_val = int(grp["is_val"].sum())
        n_train = tot - n_val
        train_pct = 100.0 * n_train / tot
        val_pct = 100.0 * n_val / tot
        if n_val == 0:
            flag = "TRAIN_ONLY"
        elif n_train == 0:
            flag = "VAL_ONLY"
        elif val_pct < 5.0 or train_pct < 5.0:
            flag = "SKEWED"
        else:
            flag = "OK"

        t_min_pct = round(100.0 * (grp.index[0] / max(n - 1, 1)), 2)
        t_max_pct = round(100.0 * (grp.index[-1] / max(n - 1, 1)), 2)

        rows.append(
            {
                "dataset": name,
                "Attack": str(label),
                "family": CANONICAL_ATTACK_MAP[str(label)],
                "total": tot,
                "train_70": n_train,
                "val_30": n_val,
                "train_pct": round(train_pct, 1),
                "val_pct": round(val_pct, 1),
                "first_seen_row_pct": t_min_pct,
                "last_seen_row_pct": t_max_pct,
                "split_flag": flag,
            }
        )

    # Compact binned timeline (100 bins over sorted row index) for plotting
    df["bin"] = (np.arange(n) * 100) // n
    bin_counts = df.groupby(["bin", "family"], observed=True).size().unstack(fill_value=0)
    return rows, bin_counts


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []
    fig, axes = plt.subplots(1, len(SOURCE_DATASETS), figsize=(18, 5), sharey=False)

    for ax, name in zip(axes, SOURCE_DATASETS):
        rows, bin_counts = audit_dataset_timeline(name)
        all_rows.extend(rows)

        for col in bin_counts.columns:
            lw = 2.0 if col == "Benign" else 1.5
            ls = "--" if col == "Benign" else "-"
            ax.plot(bin_counts.index, bin_counts[col], label=col, linewidth=lw, linestyle=ls)
        ax.axvline(70, color="red", linestyle=":", linewidth=1.5, label="70/30 Split")
        ax.set_yscale("symlog", linthresh=10)
        ax.set_xlabel("Chronological Row Progress (%)")
        ax.set_ylabel("Flow Count per 1% Bin (symlog)")
        ax.set_title(name)
        ax.legend(fontsize=6, loc="upper right")
        ax.grid(True, alpha=0.3)

    df_out = pd.DataFrame(all_rows)
    out_csv = TABLES_DIR / "chronological_split_audit.csv"
    df_out.to_csv(out_csv, index=False)

    plt.suptitle("Check #5: Chronological Class Timeline & Naive 70/30 Split Audit (Source Datasets)", fontsize=12)
    plt.tight_layout()
    fig_path = FIGURES_DIR / "chronological_class_timeline.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)

    print("\n" + "=" * 80)
    print("CHRONOLOGICAL 70/30 SPLIT AUDIT (ALL SOURCE ATTACK CLASSES)")
    print(df_out.to_string(index=False))

    problem_classes = df_out[df_out["split_flag"] != "OK"]
    print("\n" + "=" * 80)
    print(f"CLASSES WITH SPLIT ISSUES ({len(problem_classes)} / {len(df_out)}):")
    print(problem_classes[["dataset", "Attack", "family", "train_pct", "val_pct", "split_flag"]].to_string(index=False))

    print(f"\nSaved: {out_csv}")
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
