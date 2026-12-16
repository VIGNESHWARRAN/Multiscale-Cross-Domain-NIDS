import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# Allow running from either EDA/ or EDA/scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ALL_NUMERIC_COLS, FIGURES_DIR, SOURCE_DATASETS, TABLES_DIR
from src.data_loader import sample_dataset_by_family

DROP_FOR_VETTED = {
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "MIN_TTL",
    "MAX_TTL",
    "L7_PROTO",
    "ICMP_TYPE",
    "ICMP_IPV4_TYPE",
    "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT",
    "PROTOCOL",
    "TCP_FLAGS",
    "CLIENT_TCP_FLAGS",
    "SERVER_TCP_FLAGS",
    "DNS_QUERY_ID",
}


def build_vetted_log(df: pd.DataFrame) -> np.ndarray:
    base_cols = [c for c in ALL_NUMERIC_COLS if c not in DROP_FOR_VETTED]
    X = df[base_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()
    for col in X.columns:
        vals = X[col].to_numpy(dtype=np.float64)
        X[col] = np.sign(vals) * np.log1p(np.abs(vals))
    proto = pd.to_numeric(df["PROTOCOL"], errors="coerce").fillna(-1).astype(np.int64)
    tcp = pd.to_numeric(df["TCP_FLAGS"], errors="coerce").fillna(0).astype(np.int64)
    X["is_tcp"] = (proto == 6).astype(np.float64)
    X["is_udp"] = (proto == 17).astype(np.float64)
    X["flag_syn"] = ((tcp & 2) > 0).astype(np.float64)
    X["flag_ack"] = ((tcp & 16) > 0).astype(np.float64)
    X["flag_fin"] = ((tcp & 1) > 0).astype(np.float64)
    X["flag_rst"] = ((tcp & 4) > 0).astype(np.float64)
    X["flag_psh"] = ((tcp & 8) > 0).astype(np.float64)
    return X.to_numpy(dtype=np.float64)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CHECK #2: BENIGN MULTIMODALITY & k-NN CROSS-CLASS OVERLAP AUDIT (W=1)")
    print(f"Datasets: {SOURCE_DATASETS}")
    print("=" * 80)

    # Sample up to 6,000 per family per dataset for fast, balanced k-NN + clustering
    frames = [
        sample_dataset_by_family(name, max_per_family=6_000, per_chunk_cap=1_000)
        for name in SOURCE_DATASETS
    ]
    df = pd.concat(frames, ignore_index=True)
    X = build_vetted_log(df)
    X_s = StandardScaler().fit_transform(X)

    # 1. PCA 2D projection: Dataset vs Attack Family
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(X_s)
    var_exp = pca.explained_variance_ratio_ * 100.0
    print(f"\nPCA 2D explained variance: PC1={var_exp[0]:.1f}%, PC2={var_exp[1]:.1f}% (total={var_exp.sum():.1f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for name in SOURCE_DATASETS:
        m = (df["dataset"] == name).to_numpy()
        short = name.replace("NF-", "").replace("-v3", "")
        axes[0].scatter(Z[m, 0], Z[m, 1], s=4, alpha=0.35, label=short)
    axes[0].set_title(f"PCA 2D Colored by DATASET ({var_exp.sum():.1f}% var)")
    axes[0].set_xlabel(f"PC1 ({var_exp[0]:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({var_exp[1]:.1f}%)")
    axes[0].legend(markerscale=4, fontsize=8)

    for fam in sorted(df["family"].unique()):
        m = (df["family"] == fam).to_numpy()
        axes[1].scatter(Z[m, 0], Z[m, 1], s=4, alpha=0.35, label=fam)
    axes[1].set_title(f"PCA 2D Colored by ATTACK FAMILY ({var_exp.sum():.1f}% var)")
    axes[1].set_xlabel(f"PC1 ({var_exp[0]:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({var_exp[1]:.1f}%)")
    axes[1].legend(markerscale=4, fontsize=7)

    plt.suptitle("Check #2: Joint Vetted Feature Space (Benign + All Source Attack Families)", fontsize=12)
    plt.tight_layout()
    p_pca = FIGURES_DIR / "pca_dataset_vs_family.png"
    plt.savefig(p_pca, dpi=150)
    plt.close(fig)

    # 2. Benign Multimodality (Silhouette score vs k) per dataset
    ks = [2, 3, 5, 8, 12, 16, 20]
    sil_rows = []
    for name in SOURCE_DATASETS:
        m_ben = ((df["dataset"] == name) & (df["family"] == "Benign")).to_numpy()
        Xb = X_s[m_ben]
        if len(Xb) > 4_000:
            rng = np.random.RandomState(42)
            idx = rng.choice(len(Xb), size=4_000, replace=False)
            Xb = Xb[idx]
        for k in ks:
            km = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=512, n_init=5)
            labels = km.fit_predict(Xb)
            sil = silhouette_score(Xb, labels, sample_size=min(2_500, len(Xb)), random_state=42)
            sil_rows.append({"dataset": name, "k_clusters": k, "benign_silhouette": round(float(sil), 4)})

    df_sil = pd.DataFrame(sil_rows)
    p_sil = TABLES_DIR / "benign_silhouette.csv"
    df_sil.to_csv(p_sil, index=False)

    print("\n" + "=" * 80)
    print("BENIGN MULTIMODALITY (Silhouette score vs k; high score = distinct sub-clusters)")
    print(df_sil.pivot(index="k_clusters", columns="dataset", values="benign_silhouette").to_string())

    # 3. Within-dataset k-NN (k=10) cross-class purity at W=1
    k_nn = 10
    purity_rows = []
    for name in SOURCE_DATASETS:
        m = (df["dataset"] == name).to_numpy()
        Xd = X_s[m]
        fams = df.loc[m, "family"].to_numpy()

        nn = NearestNeighbors(n_neighbors=k_nn + 1, metric="euclidean", n_jobs=-1)
        nn.fit(Xd)
        _, nbrs = nn.kneighbors(Xd)
        nbr_idx = nbrs[:, 1:]  # exclude self
        nbr_fams = fams[nbr_idx]

        for fam in sorted(np.unique(fams)):
            fm = fams == fam
            sub_nbrs = nbr_fams[fm]
            same_pct = 100.0 * float(np.mean(sub_nbrs == fam))
            ben_pct = 100.0 * float(np.mean(sub_nbrs == "Benign"))
            other_att_pct = 100.0 - same_pct - ben_pct if fam != "Benign" else 100.0 - ben_pct
            purity_rows.append(
                {
                    "dataset": name,
                    "family": fam,
                    "n_samples": int(fm.sum()),
                    "same_family_pct": round(same_pct, 2),
                    "benign_nbr_pct": round(ben_pct, 2),
                    "other_attack_nbr_pct": round(max(0.0, other_att_pct), 2),
                }
            )

    df_pur = pd.DataFrame(purity_rows)
    p_pur = TABLES_DIR / "knn_overlap_purity.csv"
    df_pur.to_csv(p_pur, index=False)

    print("\n" + "=" * 80)
    print("WITHIN-DATASET k-NN (k=10) NEIGHBOR PURITY AT W=1")
    print("(High benign_nbr_pct for an attack = overlaps Benign at W=1, needs temporal context!)")
    print(df_pur.to_string(index=False))

    # Plot heatmap of Attack -> Benign neighbor overlap %
    att_pur = df_pur[df_pur["family"] != "Benign"]
    piv = att_pur.pivot(index="family", columns="dataset", values="benign_nbr_pct")
    fig, ax = plt.subplots(figsize=(8.5, 5))
    im = ax.imshow(piv.values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=50)
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels(piv.index)
    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_xticklabels([c.replace("NF-", "").replace("-v3", "") for c in piv.columns])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iloc[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.1f}%", ha="center", va="center", color="black" if v < 30 else "white", fontsize=9)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("% of 10-NN Neighbors That Are Benign")
    ax.set_title("Check #2: Single-Flow (W=1) Attack Overlap With Benign Traffic")
    plt.tight_layout()
    p_heat = FIGURES_DIR / "knn_overlap_heatmap.png"
    plt.savefig(p_heat, dpi=150)
    plt.close(fig)

    print(f"\nSaved: {p_pca}")
    print(f"Saved: {p_sil}")
    print(f"Saved: {p_pur}")
    print(f"Saved: {p_heat}")


if __name__ == "__main__":
    main()
