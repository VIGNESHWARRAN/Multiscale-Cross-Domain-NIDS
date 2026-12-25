import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary Focal Loss operating on raw logits."""

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        pt = targets * p + (1.0 - targets) * (1.0 - p)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        loss = alpha_t * ((1.0 - pt) ** self.gamma) * bce
        return loss.mean()


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss on L2-normalized embeddings and family IDs."""

    def __init__(self, temperature: float = 0.10) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        device = z.device
        n = z.shape[0]
        if n < 2:
            return z.new_tensor(0.0)

        labels = labels.view(-1, 1)
        pos_mask = torch.eq(labels, labels.T).float().to(device)
        self_mask = torch.eye(n, device=device)
        pos_mask = pos_mask * (1.0 - self_mask)

        # Numerical stability
        sim = torch.matmul(z, z.T) / self.temperature
        sim = sim - sim.max(dim=1, keepdim=True)[0].detach()

        exp_sim = torch.exp(sim) * (1.0 - self_mask)
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)

        pos_count = pos_mask.sum(dim=1)
        valid = pos_count > 0
        if not valid.any():
            return z.new_tensor(0.0)

        mean_log_prob_pos = (pos_mask[valid] * log_prob[valid]).sum(dim=1) / pos_count[valid]
        return -mean_log_prob_pos.mean()


class CORALLoss(nn.Module):
    """Deep CORAL loss aligning mean and covariance of Benign embeddings across source domains."""

    def forward(self, z_benign: torch.Tensor, domain_ids: torch.Tensor) -> torch.Tensor:
        unique_domains = torch.unique(domain_ids)
        if len(unique_domains) < 2:
            return z_benign.new_tensor(0.0)

        d = z_benign.shape[1]
        covs = []
        means = []
        for dom in unique_domains:
            sub = z_benign[domain_ids == dom]
            if sub.shape[0] < 4:
                continue
            m = sub.mean(dim=0, keepdim=True)
            centered = sub - m
            cov = (centered.T @ centered) / max(sub.shape[0] - 1, 1)
            means.append(m.squeeze(0))
            covs.append(cov)

        if len(covs) < 2:
            return z_benign.new_tensor(0.0)

        loss = z_benign.new_tensor(0.0)
        pairs = 0
        for i in range(len(covs)):
            for j in range(i + 1, len(covs)):
                diff_cov = covs[i] - covs[j]
                diff_mean = means[i] - means[j]
                loss = loss + (diff_cov.pow(2).sum() / (4.0 * d * d)) + diff_mean.pow(2).mean()
                pairs += 1
        return loss / max(pairs, 1)


def gate_diversity_loss(alpha: torch.Tensor) -> torch.Tensor:
    """L2 diversity regularization sum(alpha^2) encouraging non-collapsed gating."""
    return alpha.pow(2).sum(dim=-1).mean()
