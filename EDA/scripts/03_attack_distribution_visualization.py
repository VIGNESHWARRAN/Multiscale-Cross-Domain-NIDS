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
    CANONICAL_FAMILIES,
    DATASETS,
    FIGURES_DIR,
    TABLES_DIR,
)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    dist_path = TABLES_DIR / "attack_distribution.csv"
    df = pd.read_csv(dist_path)

    # Verify every Attack label in CSV is mapped
    unmapped = sorted(set(df["Attack"].astype(str).str.strip()) - set(CANONICAL_ATTACK_MAP))
    if unmapped:
        raise ValueError(f"Unmapped Attack labels found: {unmapped}")

    df["family"] = df["Attack"].astype(str).str.strip().map(CANONICAL_ATTACK_MAP)

    # 1. Build Dataset x Canonical Family matrix
    dataset_order = list(DATASETS.keys())
    pivot = (
        df.pivot_table(
            index="dataset",
            columns="family",
            values="count",
            aggfunc="sum",
            fill_value=0,
        )
        .reindex(index=dataset_order, columns=CANONICAL_FAMILIES, fill_value=0)
    )

    # Compute general vs dataset-specific attack share (among attack flows only)
    general_cols = [
        c for c in CANONICAL_FAMILIES if c not in ("Benign", "Dataset-Specific/Other")
    ]
    total_rows = pivot.sum(axis=1)
    total_attacks = total_rows - pivot["Benign"]
    general_attacks = pivot[general_cols].sum(axis=1)
    specific_attacks = pivot["Dataset-Specific/Other"]

    summary = pivot.copy()
    summary["total_rows"] = total_rows
    summary["benign_pct"] = (100.0 * pivot["Benign"] / total_rows).round(2)
    summary["general_attack_pct_of_attacks"] = (
        100.0 * general_attacks / total_attacks.replace(0, np.nan)
    ).round(2)
    summary["specific_attack_pct_of_attacks"] = (
        100.0 * specific_attacks / total_attacks.replace(0, np.nan)
    ).round(2)
    summary["num_general_families_present"] = (pivot[general_cols] > 0).sum(axis=1)

    matrix_path = TABLES_DIR / "canonical_family_matrix.csv"
    summary.to_csv(matrix_path)

    print("=" * 80)
    print("DATASET x CANONICAL FAMILY MATRIX (flow counts + realism/generality metrics)")
    print(summary.to_string())
    print(f"\nSaved: {matrix_path}")

    # 2. Plot Canonical Family Overlap Heatmap (log10 counts)
    heat_data = np.log10(pivot.values + 1.0)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    im = ax.imshow(heat_data, aspect="auto", cmap="YlGnBu")

    ax.set_xticks(np.arange(len(CANONICAL_FAMILIES)))
    ax.set_xticklabels(CANONICAL_FAMILIES, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(dataset_order)))
    ax.set_yticklabels(dataset_order)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = int(pivot.iloc[i, j])
            txt = f"{val:,}" if val > 0 else "0"
            color = "white" if heat_data[i, j] > heat_data.max() * 0.6 else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("log10(flow count + 1)")
    ax.set_title("Canonical Attack Family Overlap Across NetFlow v3 Datasets")
    plt.tight_layout()
    heat_path = FIGURES_DIR / "canonical_family_overlap_heatmap.png"
    plt.savefig(heat_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {heat_path}")

    # 3. Plot 2x2 raw attack distributions (log scale)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()

    for ax, name in zip(axes, dataset_order):
        sub = df[df["dataset"] == name].sort_values("count", ascending=False)
        bars = ax.bar(sub["Attack"], sub["count"], color="steelblue")
        ax.set_yscale("log")
        ax.set_ylim(bottom=1, top=sub["count"].max() * 10)
        ax.set_title(f"{name} (Attack Label Distribution, log scale)")
        ax.set_ylabel("Flow Count (log)")
        ax.tick_params(axis="x", rotation=45)
        for label in ax.get_xticklabels():
            label.set_ha("right")
            label.set_fontsize(8)
        ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=6, rotation=90)

    plt.tight_layout()
    dist_fig_path = FIGURES_DIR / "attack_distributions_4datasets_log.png"
    plt.savefig(dist_fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {dist_fig_path}")


if __name__ == "__main__":
    main()
