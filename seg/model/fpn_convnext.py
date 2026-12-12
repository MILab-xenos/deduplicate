"""ConvNeXt-Small (IN22k) + Multi-scale FPN Fusion Decoder with Deep Supervision."""

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, p: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )


class ConvNeXtFPN(nn.Module):
    def __init__(
        self,
        backbone_name: str = "convnext_small.fb_in22k_ft_in1k_384",
        pretrained: bool = True,
        fpn_dim: int = 256,
        num_classes: int = 1,
    ):
        super().__init__()
        self.encoder = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        chs = self.encoder.feature_info.channels()  # [96, 192, 384, 768]

        self.laterals = nn.ModuleList([nn.Conv2d(c, fpn_dim, kernel_size=1, bias=False) for c in chs])
        self.smooths = nn.ModuleList([ConvBNAct(fpn_dim, fpn_dim, k=3, p=1) for _ in chs])

        # High-resolution stem skip (stride 2) for crisp thin-weld boundaries (e.g. small pipes)
        self.stem_s2 = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            ConvBNAct(48, 48, k=3, p=1),
        )

        self.fuse_s4 = nn.Sequential(
            ConvBNAct(fpn_dim * 4, fpn_dim, k=3, p=1),
            nn.Dropout2d(0.1),
            ConvBNAct(fpn_dim, 96, k=3, p=1),
        )
        self.refine_s2 = nn.Sequential(
            ConvBNAct(96 + 48, 64, k=3, p=1),
            ConvBNAct(64, 32, k=3, p=1),
            nn.Conv2d(32, num_classes, kernel_size=1),
        )
        self.aux_head = nn.Sequential(
            ConvBNAct(fpn_dim, fpn_dim // 2, k=3, p=1),
            nn.Conv2d(fpn_dim // 2, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor):
        h, w = x.shape[-2:]
        s2 = self.stem_s2(x)  # [B, 48, H/2, W/2]
        feats = self.encoder(x)  # strides 4, 8, 16, 32

        # Top-down FPN
        p = [lat(f) for lat, f in zip(self.laterals, feats)]
        for i in range(len(p) - 2, -1, -1):
            p[i] = p[i] + F.interpolate(p[i + 1], size=p[i].shape[-2:], mode="bilinear", align_corners=False)
        p = [s(pi) for s, pi in zip(self.smooths, p)]

        # Fuse all 4 pyramid scales at stride 4, then refine with stride-2 stem skip
        target_size = p[0].shape[-2:]
        up = [p[0]] + [
            F.interpolate(pi, size=target_size, mode="bilinear", align_corners=False)
            for pi in p[1:]
        ]
        f4 = self.fuse_s4(torch.cat(up, dim=1))
        f2 = F.interpolate(f4, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.refine_s2(torch.cat([f2, s2], dim=1))
        logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)

        if self.training:
            aux = self.aux_head(p[1])
            aux = F.interpolate(aux, size=(h, w), mode="bilinear", align_corners=False)
            return logits, aux
        return logits
