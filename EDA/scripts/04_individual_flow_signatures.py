import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Allow running from either EDA/ or EDA/scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ALL_NUMERIC_COLS, FIGURES_DIR, SOURCE_DATASETS, TABLES_DIR
from src.data_loader import clean_numeric_series, sample_dataset_by_family


def ks_and_wasserstein_1d(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """
    Compute exact two-sample KS statistic and 1-Wasserstein distance in pure NumPy.
    Inputs should already be finite and on a comparable standardized scale.
    """
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan

    a_sorted = np.sort(a)
    b_sorted = np.sort(b)
    all_vals = np.concatenate([a_sorted, b_sorted])
    all_vals.sort(kind="mergesort")

    cdf_a = np.searchsorted(a_sorted, all_vals, side="right") / len(a_sorted)
    cdf_b = np.searchsorted(b_sorted, all_vals, side="right") / len(b_sorted)
    diffs = np.abs(cdf_a - cdf_b)

    ks = float(np.max(diffs))
    deltas = np.diff(all_vals)
    w1 = float(np.sum(diffs[:-1] * deltas)) if len(deltas) > 0 else 0.0
    return ks, w1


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


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"EMPIRICAL FEATURE AUDIT (ALL {len(ALL_NUMERIC_COLS)} NUMERIC FEATURES TREATED EQUALLY)")
    print(f"Datasets included: {SOURCE_DATASETS}")
    print("=" * 80)

    # 1. Load balanced stratified samples from source datasets only
    frames = [
        sample_dataset_by_family(name, max_per_family=20_000, per_chunk_cap=2_000)
        for name in SOURCE_DATASETS
    ]
    df = pd.concat(frames, ignore_index=True)

    # 2. Test 1 (Mode/Unique Fingerprint) & Test 2 (Sparsity / Zero-Inflation)
    zero_matrix = pd.DataFrame(index=ALL_NUMERIC_COLS, columns=SOURCE_DATASETS, dtype=float)
    bad_matrix = pd.DataFrame(index=ALL_NUMERIC_COLS, columns=SOURCE_DATASETS, dtype=float)
    mode_pct_matrix = pd.DataFrame(index=ALL_NUMERIC_COLS, columns=SOURCE_DATASETS, dtype=float)
    nunique_matrix = pd.DataFrame(index=ALL_NUMERIC_COLS, columns=SOURCE_DATASETS, dtype=int)
    top_val_info: dict[str, dict[str, str]] = {f: {} for f in ALL_NUMERIC_COLS}

    for name in SOURCE_DATASETS:
        sub = df[df["dataset"] == name]
        for col in ALL_NUMERIC_COLS:
            vals, bad_pct = clean_numeric_series(sub[col])
            bad_matrix.loc[col, name] = bad_pct
            if len(vals) == 0:
                zero_matrix.loc[col, name] = np.nan
                mode_pct_matrix.loc[col, name] = np.nan
                nunique_matrix.loc[col, name] = 0
                top_val_info[col][name] = "EMPTY"
                continue

            zero_matrix.loc[col, name] = 100.0 * float(np.sum(vals == 0)) / len(vals)
            uniques, counts = np.unique(vals, return_counts=True)
            top_idx = int(np.argmax(counts))
            top_pct = 100.0 * float(counts[top_idx]) / len(vals)
            mode_pct_matrix.loc[col, name] = top_pct
            nunique_matrix.loc[col, name] = int(len(uniques))
            top_val_info[col][name] = f"{uniques[top_idx]:g} ({top_pct:.1f}%)"

    # 3. Test 3 (Cross-Dataset Wasserstein & KS within shared families)
    shared_families = ["Benign", "DoS/DDoS", "Scanning/Recon", "Backdoor/Bot"]
    pairwise_rows = []
    min_n = 200  # minimum samples per dataset-family pair

    for fam in shared_families:
        present = [
            name
            for name in SOURCE_DATASETS
            if len(df[(df["dataset"] == name) & (df["family"] == fam)]) >= min_n
        ]
        if len(present) < 2:
            continue

        for ds_a, ds_b in combinations(present, 2):
            sub_a = df[(df["dataset"] == ds_a) & (df["family"] == fam)]
            sub_b = df[(df["dataset"] == ds_b) & (df["family"] == fam)]

            for col in ALL_NUMERIC_COLS:
                va, _ = clean_numeric_series(sub_a[col])
                vb, _ = clean_numeric_series(sub_b[col])
                if len(va) < min_n or len(vb) < min_n:
                    continue
                sa, sb = pooled_standardize(va, vb)
                ks, w1 = ks_and_wasserstein_1d(sa, sb)
                pairwise_rows.append(
                    {
                        "feature": col,
                        "family": fam,
                        "dataset_a": ds_a,
                        "dataset_b": ds_b,
                        "ks": round(ks, 4),
                        "wasserstein": round(w1, 4),
                    }
                )

    df_pair = pd.DataFrame(pairwise_rows)
    pair_path = TABLES_DIR / "feature_pairwise_shift.csv"
    df_pair.to_csv(pair_path, index=False)

    # Aggregate summary per feature (49 rows)
    w1_pivot = df_pair.pivot_table(index="feature", columns="family", values="wasserstein", aggfunc="mean")
    ks_pivot = df_pair.pivot_table(index="feature", columns="family", values="ks", aggfunc="mean")

    summary_rows = []
    for col in ALL_NUMERIC_COLS:
        row = {
            "feature": col,
            "mean_zero_pct": round(float(zero_matrix.loc[col].mean()), 2),
            "max_zero_pct": round(float(zero_matrix.loc[col].max()), 2),
            "zero_gap_pct": round(float(zero_matrix.loc[col].max() - zero_matrix.loc[col].min()), 2),
            "max_bad_pct": round(float(bad_matrix.loc[col].max()), 2),
            "max_mode_pct": round(float(mode_pct_matrix.loc[col].max()), 2),
            "min_nunique": int(nunique_matrix.loc[col].min()),
            "max_nunique": int(nunique_matrix.loc[col].max()),
            "benign_w1": round(float(w1_pivot.loc[col, "Benign"]), 4) if "Benign" in w1_pivot.columns and col in w1_pivot.index else np.nan,
            "benign_ks": round(float(ks_pivot.loc[col, "Benign"]), 4) if "Benign" in ks_pivot.columns and col in ks_pivot.index else np.nan,
            "dos_w1": round(float(w1_pivot.loc[col, "DoS/DDoS"]), 4) if "DoS/DDoS" in w1_pivot.columns and col in w1_pivot.index else np.nan,
            "recon_w1": round(float(w1_pivot.loc[col, "Scanning/Recon"]), 4) if "Scanning/Recon" in w1_pivot.columns and col in w1_pivot.index else np.nan,
            "bot_w1": round(float(w1_pivot.loc[col, "Backdoor/Bot"]), 4) if "Backdoor/Bot" in w1_pivot.columns and col in w1_pivot.index else np.nan,
        }
        attack_w1s = [v for v in [row["dos_w1"], row["recon_w1"], row["bot_w1"]] if pd.notna(v)]
        row["attack_mean_w1"] = round(float(np.mean(attack_w1s)), 4) if attack_w1s else np.nan

        for name in SOURCE_DATASETS:
            short = name.replace("NF-", "").replace("-v3", "")
            row[f"top_{short}"] = top_val_info[col][name]

        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows).sort_values("benign_w1", ascending=False)
    summary_path = TABLES_DIR / "feature_audit_summary.csv"
    df_summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 80)
    print("TOP 12 MOST SHIFTED FEATURES (by Benign 1-Wasserstein distance)")
    cols_show = ["feature", "benign_w1", "benign_ks", "dos_w1", "zero_gap_pct", "max_mode_pct"]
    print(df_summary[cols_show].head(12).to_string(index=False))

    print("\n" + "=" * 80)
    print("TOP 12 MOST STABLE FEATURES (lowest non-constant Benign 1-Wasserstein)")
    non_const = df_summary[df_summary["mean_zero_pct"] < 99.0].sort_values("benign_w1", ascending=True)
    print(non_const[cols_show].head(12).to_string(index=False))

    # 4. Plot 1: Sparsity / Zero-Inflation Heatmap
    fig, ax = plt.subplots(figsize=(9, 13))
    im = ax.imshow(zero_matrix.values, aspect="auto", cmap="magma", vmin=0, vmax=100)
    ax.set_yticks(np.arange(len(ALL_NUMERIC_COLS)))
    ax.set_yticklabels(ALL_NUMERIC_COLS, fontsize=8)
    ax.set_xticks(np.arange(len(SOURCE_DATASETS)))
    ax.set_xticklabels(SOURCE_DATASETS, rotation=15, ha="right")
    for i in range(zero_matrix.shape[0]):
        for j in range(zero_matrix.shape[1]):
            v = zero_matrix.iloc[i, j]
            txt = f"{v:.0f}%" if pd.notna(v) else "NA"
            ax.text(j, i, txt, ha="center", va="center", color="white" if (pd.notna(v) and v < 60) else "black", fontsize=6)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("% zero values")
    ax.set_title("Feature Sparsity (% Zeros) Across Source Datasets")
    plt.tight_layout()
    p_sparsity = FIGURES_DIR / "feature_sparsity_heatmap.png"
    plt.savefig(p_sparsity, dpi=150)
    plt.close(fig)

    # 5. Plot 2: 1-Wasserstein Shift Heatmap
    fam_cols = [c for c in shared_families if c in w1_pivot.columns]
    w1_ordered = w1_pivot.reindex(index=df_summary["feature"], columns=fam_cols)
    fig, ax = plt.subplots(figsize=(8, 13))
    im = ax.imshow(w1_ordered.values, aspect="auto", cmap="YlOrRd", vmin=0)
    ax.set_yticks(np.arange(len(w1_ordered.index)))
    ax.set_yticklabels(w1_ordered.index, fontsize=8)
    ax.set_xticks(np.arange(len(fam_cols)))
    ax.set_xticklabels(fam_cols, rotation=15, ha="right")
    for i in range(w1_ordered.shape[0]):
        for j in range(w1_ordered.shape[1]):
            v = w1_ordered.iloc[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="black" if v < w1_ordered.max().max() * 0.6 else "white", fontsize=6)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean 1-Wasserstein Distance (standardized)")
    ax.set_title("Cross-Dataset Feature Shift (Sorted by Benign Shift)")
    plt.tight_layout()
    p_w1 = FIGURES_DIR / "feature_wasserstein_heatmap.png"
    plt.savefig(p_w1, dpi=150)
    plt.close(fig)

    # 6. Plot 3: Proof Plots — Top 5 Most Shifted vs Top 5 Most Stable (non-constant) ECDFs in Benign
    top_shifted = df_summary["feature"].head(5).tolist()
    top_stable = non_const["feature"].head(5).tolist()

    fig, axes = plt.subplots(2, 5, figsize=(20, 7.5))
    for row_idx, (title_prefix, feat_list) in enumerate([("SHIFTED", top_shifted), ("STABLE", top_stable)]):
        for col_idx, feat in enumerate(feat_list):
            ax = axes[row_idx, col_idx]
            pooled_all = []
            series_map = {}
            for name in SOURCE_DATASETS:
                sub = df[(df["dataset"] == name) & (df["family"] == "Benign")]
                vals, _ = clean_numeric_series(sub[feat])
                if len(vals) > 0:
                    series_map[name] = vals
                    pooled_all.append(vals)
            if pooled_all:
                lo, hi = np.percentile(np.concatenate(pooled_all), [0.5, 99.5])
                for name, vals in series_map.items():
                    vc = np.clip(vals, lo, hi) if hi > lo else vals
                    xs = np.sort(vc)
                    ys = np.arange(1, len(xs) + 1) / len(xs)
                    step = max(1, len(xs) // 500)
                    short = name.replace("NF-", "").replace("-v3", "")
                    ax.plot(xs[::step], ys[::step], label=short, linewidth=1.4)
            ax.set_title(f"{title_prefix}: {feat}", fontsize=9)
            ax.set_ylabel("ECDF" if col_idx == 0 else "")
            if row_idx == 0 and col_idx == 4:
                ax.legend(fontsize=7)
    plt.suptitle("Benign Traffic Proof Plots: Most Shifted (Top) vs Most Stable Non-Constant (Bottom)", fontsize=12)
    plt.tight_layout()
    p_proof = FIGURES_DIR / "feature_proof_stable_vs_shifted.png"
    plt.savefig(p_proof, dpi=150)
    plt.close(fig)

    # 7. Plot 4: Testbed Fingerprint Bars (MIN_TTL, MAX_TTL, PROTOCOL, L7_PROTO)
    fp_features = ["MIN_TTL", "MAX_TTL", "PROTOCOL", "L7_PROTO"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, feat in zip(axes.flatten(), fp_features):
        sub_all = df[df["family"] == "Benign"]
        top_keys = []
        pct_by_ds: dict[str, dict[str, float]] = {}
        for name in SOURCE_DATASETS:
            vals, _ = clean_numeric_series(sub_all[sub_all["dataset"] == name][feat])
            if len(vals) == 0:
                continue
            vc = pd.Series(vals).value_counts(normalize=True).head(5) * 100.0
            d = {f"{k:g}": float(v) for k, v in vc.items()}
            pct_by_ds[name] = d
            for k in d:
                if k not in top_keys:
                    top_keys.append(k)
        top_keys = top_keys[:8]
        x = np.arange(len(top_keys))
        width = 0.26
        for idx, name in enumerate(SOURCE_DATASETS):
            vals_y = [pct_by_ds.get(name, {}).get(k, 0.0) for k in top_keys]
            short = name.replace("NF-", "").replace("-v3", "")
            ax.bar(x + (idx - 1) * width, vals_y, width=width, label=short)
        ax.set_xticks(x)
        ax.set_xticklabels(top_keys, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("% of Benign flows")
        ax.set_title(f"{feat} — Top Values Across Source Datasets")
        ax.legend(fontsize=8)
    plt.tight_layout()
    p_fp = FIGURES_DIR / "testbed_fingerprint_bars.png"
    plt.savefig(p_fp, dpi=150)
    plt.close(fig)

    print(f"\nSaved: {summary_path}")
    print(f"Saved: {pair_path}")
    print(f"Saved: {p_sparsity}")
    print(f"Saved: {p_w1}")
    print(f"Saved: {p_proof}")
    print(f"Saved: {p_fp}")


if __name__ == "__main__":
    main()
