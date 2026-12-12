"""Contrastive Weld-Strip Fingerprint Encoder (ConvNeXt-Small + Multi-Scale GeM & Sequence Head)."""

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class GeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(min=1.0, max=6.0)
        return F.adaptive_avg_pool2d(x.clamp(min=self.eps).pow(p), (1, 1)).pow(1.0 / p).flatten(1)


class WeldEmbedder(nn.Module):
    """
    Outputs:
      - global_emb: [B, emb_dim] L2-normalized global weld fingerprint
      - seq_emb:    [B, seq_len, seq_dim] L2-normalized horizontal strip token sequence
    """

    def __init__(
        self,
        backbone_name: str = "convnext_small.fb_in22k_ft_in1k_384",
        pretrained: bool = True,
        emb_dim: int = 512,
        seq_len: int = 32,
        seq_dim: int = 256,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.encoder = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3),
        )
        c1, c2, c3 = self.encoder.feature_info.channels()  # [192, 384, 768]

        self.gem1 = GeM(p=3.0)
        self.gem2 = GeM(p=3.0)
        self.gem3 = GeM(p=3.0)
        self.global_proj = nn.Sequential(
            nn.Linear(c1 + c2 + c3, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim, bias=False),
        )

        # Horizontal sequence projection for shift-invariant diagonal alignment
        self.seq_proj = nn.Sequential(
            nn.Conv1d(c2 + c3, seq_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(seq_dim),
            nn.GELU(),
            nn.Conv1d(seq_dim, seq_dim, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor):
        f1, f2, f3 = self.encoder(x)
        g = torch.cat([self.gem1(f1), self.gem2(f2), self.gem3(f3)], dim=1)
        global_emb = F.normalize(self.global_proj(g), dim=-1)

        # Pool vertically to [B, C, seq_len]
        s2 = F.adaptive_avg_pool2d(f2, (1, self.seq_len)).squeeze(2)
        s3 = F.adaptive_avg_pool2d(f3, (1, self.seq_len)).squeeze(2)
        seq = self.seq_proj(torch.cat([s2, s3], dim=1))  # [B, seq_dim, seq_len]
        seq_emb = F.normalize(seq.transpose(1, 2), dim=-1)  # [B, seq_len, seq_dim]
        return global_emb, seq_emb
