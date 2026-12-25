import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualFlowMLP(nn.Module):
    """2-layer Residual MLP: 32 -> 64 with LayerNorm, SiLU, Dropout(0.15)."""

    def __init__(self, in_dim: int = 32, out_dim: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
        self.norm1 = nn.LayerNorm(out_dim)
        self.fc1 = nn.Linear(out_dim, out_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.proj(x)))
        res = h
        h = self.drop(self.act(self.norm2(self.fc1(h))))
        h = self.drop(self.fc2(h))
        return h + res


class TimeAwareSetAttention(nn.Module):
    """
    Set encoder over up to K=16 concurrent neighbor flows [B, K, 33]
    with 2 layers of Multi-Head Self-Attention and h_flow-queried cross-attention pooling.
    """

    def __init__(
        self,
        in_dim: int = 33,
        dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, dim)
        self.in_norm = nn.LayerNorm(dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.out_norm = nn.LayerNorm(dim)

    def forward(
        self,
        s_t: torch.Tensor,
        pad_mask: torch.Tensor,
        h_flow: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            s_t: [B, K, 33] neighbor features + log1p(dt)
            pad_mask: [B, K] bool, True where padded (ignored by attention)
            h_flow: [B, 64] query vector from single-flow branch
        Returns:
            h_set: [B, 64]
        """
        has_valid = (~pad_mask).any(dim=1)  # [B]
        # Avoid all-True mask NaNs in MultiheadAttention by temporarily unmasking index 0
        safe_mask = pad_mask.clone()
        if not has_valid.all():
            safe_mask[~has_valid, 0] = False

        tokens = self.in_norm(self.in_proj(s_t))
        tokens = self.encoder(tokens, src_key_padding_mask=safe_mask)

        q = h_flow.unsqueeze(1)  # [B, 1, 64]
        pooled, _ = self.cross_attn(
            query=q,
            key=tokens,
            value=tokens,
            key_padding_mask=safe_mask,
            need_weights=False,
        )
        h_set = self.out_norm(pooled.squeeze(1))
        # Zero out rows that had zero valid causal neighbors
        h_set = h_set * has_valid.unsqueeze(-1).to(h_set.dtype)
        return h_set


class AMCLSetProto(nn.Module):
    """
    Adaptive Memory & Context-Aware Continual Learning with Time-Aware Set Attention.
    ~210K parameters.
    """

    def __init__(
        self,
        flow_in_dim: int = 32,
        set_in_dim: int = 33,
        ctx_in_dim: int = 10,
        flow_dim: int = 64,
        set_dim: int = 64,
        ctx_dim: int = 32,
        embed_dim: int = 64,
        num_heads: int = 4,
        set_layers: int = 2,
        dropout: float = 0.15,
        gate_tau: float = 1.0,
    ) -> None:
        super().__init__()
        self.gate_tau = gate_tau

        self.f_flow = ResidualFlowMLP(flow_in_dim, flow_dim, dropout=dropout)
        self.f_set = TimeAwareSetAttention(
            in_dim=set_in_dim,
            dim=set_dim,
            num_heads=num_heads,
            num_layers=set_layers,
            dropout=dropout,
        )
        self.f_ctx = nn.Sequential(
            nn.Linear(ctx_in_dim, ctx_dim),
            nn.LayerNorm(ctx_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        fused_dim = flow_dim + set_dim + ctx_dim  # 160
        self.gate = nn.Linear(fused_dim, 3)
        self.out_proj = nn.Linear(fused_dim, embed_dim)
        self.cls_head = nn.Linear(embed_dim, 1)

    def forward(
        self,
        x_t: torch.Tensor,
        c_t: torch.Tensor,
        s_t: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        h_flow = self.f_flow(x_t)
        h_set = self.f_set(s_t, pad_mask, h_flow)
        h_ctx = self.f_ctx(c_t)

        concat_h = torch.cat([h_flow, h_set, h_ctx], dim=-1)
        alpha = F.softmax(self.gate(concat_h) / self.gate_tau, dim=-1)  # [B, 3]

        gated_h = torch.cat(
            [
                alpha[:, 0:1] * h_flow,
                alpha[:, 1:2] * h_set,
                alpha[:, 2:3] * h_ctx,
            ],
            dim=-1,
        )
        z = F.normalize(self.out_proj(gated_h), p=2, dim=-1)
        logits = self.cls_head(z).squeeze(-1)
        p_sup = torch.sigmoid(logits)
        return {
            "z": z,
            "logits": logits,
            "p_sup": p_sup,
            "alpha": alpha,
        }
