import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans


def _l2_normalize_np(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-8)


class DualBankMemory:
    """
    Dual-Bank Multi-Prototype Memory:
      - M_benign: K_B=20 prototypes via MiniBatchKMeans on training Benign embeddings
      - M_attack: K_A=16 prototypes distributed per canonical attack family
    """

    def __init__(
        self,
        k_benign: int = 20,
        k_attack: int = 16,
        lambdas: tuple[float, float, float] = (0.50, 0.35, 0.15),
        score_gamma: float = 5.0,
        random_state: int = 42,
    ) -> None:
        self.k_benign = k_benign
        self.k_attack = k_attack
        self.lambdas = lambdas
        self.score_gamma = score_gamma
        self.random_state = random_state

        self.m_benign: np.ndarray | None = None      # [K_B, D]
        self.benign_intra_dist: np.ndarray | None = None  # [K_B]
        self.tau_b: float = 0.70

        self.m_attack: np.ndarray | None = None      # [K_A, D]
        self.attack_families: list[str] = []

    def fit_benign(self, z_benign: np.ndarray) -> None:
        z = _l2_normalize_np(z_benign.astype(np.float32))
        k = min(self.k_benign, len(z))
        km = MiniBatchKMeans(
            n_clusters=k,
            random_state=self.random_state,
            batch_size=2048,
            n_init=3,
        )
        labels = km.fit_predict(z)
        centroids = _l2_normalize_np(km.cluster_centers_.astype(np.float32))

        intra_dists = np.zeros(k, dtype=np.float32)
        sims_all = z @ centroids.T
        for c_idx in range(k):
            mask = labels == c_idx
            if mask.any():
                intra_dists[c_idx] = float(1.0 - sims_all[mask, c_idx].mean())

        self.m_benign = centroids
        self.benign_intra_dist = intra_dists
        # Default tau_b = 5th percentile of max cosine similarity on training Benign
        max_sim_b = sims_all.max(axis=1)
        self.tau_b = float(np.percentile(max_sim_b, 5.0))

    def fit_attack(self, z_attack: np.ndarray, attack_families: np.ndarray) -> None:
        z = _l2_normalize_np(z_attack.astype(np.float32))
        unique_fams = sorted(set(str(f) for f in attack_families))
        if not unique_fams:
            return

        base_k = max(1, self.k_attack // len(unique_fams))
        rem = self.k_attack - base_k * len(unique_fams)

        proto_list = []
        fam_list = []
        for idx, fam in enumerate(unique_fams):
            mask = attack_families == fam
            sub = z[mask]
            if len(sub) == 0:
                continue
            k_fam = min(base_k + (1 if idx < rem else 0), len(sub))
            if k_fam == 1:
                centroids = _l2_normalize_np(sub.mean(axis=0, keepdims=True))
            else:
                km = MiniBatchKMeans(
                    n_clusters=k_fam,
                    random_state=self.random_state + idx,
                    batch_size=1024,
                    n_init=3,
                )
                km.fit(sub)
                centroids = _l2_normalize_np(km.cluster_centers_.astype(np.float32))
            proto_list.append(centroids)
            fam_list.extend([fam] * len(centroids))

        if proto_list:
            self.m_attack = np.vstack(proto_list).astype(np.float32)
            self.attack_families = fam_list

    def score(
        self,
        z: np.ndarray,
        p_sup: np.ndarray,
        benign_only: bool = False,
    ) -> np.ndarray:
        """
        Binary intrusion score:
          S(x_t) = lam1 * p_sup + lam2 * sigmoid(gamma * (s_A - s_B)) + lam3 * max(0, tau_B - s_B)
        """
        if self.m_benign is None:
            return p_sup

        z_n = _l2_normalize_np(z.astype(np.float32))
        s_b = (z_n @ self.m_benign.T).max(axis=1)
        novelty_term = np.maximum(0.0, self.tau_b - s_b)
        lam1, lam2, lam3 = self.lambdas

        if benign_only or self.m_attack is None:
            w1 = lam1 / max(lam1 + lam3, 1e-8)
            w3 = lam3 / max(lam1 + lam3, 1e-8)
            return w1 * p_sup + w3 * novelty_term

        s_a = (z_n @ self.m_attack.T).max(axis=1)
        margin = self.score_gamma * (s_a - s_b)
        sig_margin = 1.0 / (1.0 + np.exp(-np.clip(margin, -30.0, 30.0)))
        return lam1 * p_sup + lam2 * sig_margin + lam3 * novelty_term

    def state_dict(self) -> dict:
        return {
            "k_benign": self.k_benign,
            "k_attack": self.k_attack,
            "lambdas": self.lambdas,
            "score_gamma": self.score_gamma,
            "random_state": self.random_state,
            "m_benign": self.m_benign,
            "benign_intra_dist": self.benign_intra_dist,
            "tau_b": self.tau_b,
            "m_attack": self.m_attack,
            "attack_families": self.attack_families,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "DualBankMemory":
        obj = cls(
            k_benign=state["k_benign"],
            k_attack=state["k_attack"],
            lambdas=tuple(state["lambdas"]),
            score_gamma=state["score_gamma"],
            random_state=state["random_state"],
        )
        obj.m_benign = state["m_benign"]
        obj.benign_intra_dist = state["benign_intra_dist"]
        obj.tau_b = float(state["tau_b"])
        obj.m_attack = state["m_attack"]
        obj.attack_families = list(state["attack_families"])
        return obj
