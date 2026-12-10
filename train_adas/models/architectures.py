"""Edge AI Multi-Task Architectures tailored for Raspberry Pi 4 (ARM Cortex-A72).

Eliminates all TriLiteNet bottlenecks identified in Stage 0:
- Zero `PRelu`, zero `ConvTranspose`, zero full-resolution `Softmax`, zero `ScatterND`.
- Uses pure `Conv2d + BN + ReLU` / `ReLU6` and `DepthwiseSeparable` blocks that fuse cleanly
  in ONNX Runtime MLAS (ARMv8 NEON) and quantize cleanly to INT8.
- Provides TWO distinct architectural families for scientific comparison (Stage 8):
  1. `PiRepADAS` (Custom structural re-parameterizable CNN: multi-branch during training for rich
     gradient flow on thin lane lines, fused into a single-path ultra-fast plain CNN at inference).
  2. `MobileV3ADAS` (Pretrained `MobileNetV3-Small` backbone with lightweight Bi-PAN neck).

Both share a unified multi-task interface:
- Input: `[B, 3, H, W]` (default `320x240`, native 4:3 matching 640x480 OV5647 without letterbox waste).
- Outputs:
  - `road_logits`: `[B, num_road_classes, H, W]` (default 3: offroad/blocked, drivable, shoulder)
  - `lane_logits`: `[B, num_lane_classes, H, W]` (default 5: bg, div_dashed, div_solid, edge_solid, edge_dashed)
  - `det_hm`:      `[B, num_det_classes, H/8, W/8]` (center heatmap logits; sigmoid applied in loss/export)
  - `det_reg`:     `[B, 4, H/8, W/8]` (`dx, dy` sub-cell offset + `log_w, log_h` in stride-8 units)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Algebraically fold BatchNorm2d parameters into Conv2d weight & bias."""
    kernel = conv.weight
    running_mean = bn.running_mean
    running_var = bn.running_var
    gamma = bn.weight
    beta = bn.bias
    eps = bn.eps
    std = (running_var + eps).sqrt()
    t = (gamma / std).reshape(-1, 1, 1, 1)
    bias = conv.bias if conv.bias is not None else torch.zeros_like(running_mean)
    fused_weight = kernel * t
    fused_bias = beta + (bias - running_mean) * gamma / std
    return fused_weight, fused_bias


class ConvBNReLU(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int = 3, s: int = 1, g: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, stride=s, padding=k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DWConvBlock(nn.Module):
    """Fast Depthwise Separable Convolution with ReLU (ARM NEON friendly)."""
    def __init__(self, in_c: int, out_c: int, k: int = 3, s: int = 1):
        super().__init__()
        self.dw = ConvBNReLU(in_c, in_c, k=k, s=s, g=in_c)
        self.pw = ConvBNReLU(in_c, out_c, k=1, s=1, g=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class RepConvBlock(nn.Module):
    """Structural Re-parameterizable Block (3x3 + 1x1 + Identity -> single 3x3 Conv at deploy)."""
    def __init__(self, in_c: int, out_c: int, stride: int = 1, deploy: bool = False):
        super().__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.stride = stride
        self.deploy = deploy
        self.act = nn.ReLU(inplace=True)

        if deploy:
            self.reparam_conv = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=True)
        else:
            self.rbr_3x3 = nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
            )
            self.rbr_1x1 = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_c),
            )
            self.rbr_id = nn.BatchNorm2d(in_c) if (out_c == in_c and stride == 1) else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.reparam_conv(x))
        out = self.rbr_3x3(x) + self.rbr_1x1(x)
        if self.rbr_id is not None:
            out = out + self.rbr_id(x)
        return self.act(out)

    def switch_to_deploy(self):
        if self.deploy:
            return
        w3, b3 = fuse_conv_bn(self.rbr_3x3[0], self.rbr_3x3[1])
        w1, b1 = fuse_conv_bn(self.rbr_1x1[0], self.rbr_1x1[1])
        w1_pad = F.pad(w1, [1, 1, 1, 1])

        if self.rbr_id is not None:
            id_conv = nn.Conv2d(self.in_c, self.out_c, 3, stride=1, padding=1, bias=False).to(w3.device)
            nn.init.zeros_(id_conv.weight)
            for i in range(self.in_c):
                id_conv.weight.data[i, i, 1, 1] = 1.0
            wid, bid = fuse_conv_bn(id_conv, self.rbr_id)
        else:
            wid, bid = 0.0, 0.0

        self.reparam_conv = nn.Conv2d(self.in_c, self.out_c, 3, stride=self.stride, padding=1, bias=True).to(w3.device)
        self.reparam_conv.weight.data = w3 + w1_pad + wid
        self.reparam_conv.bias.data = b3 + b1 + bid

        del self.rbr_3x3
        del self.rbr_1x1
        if hasattr(self, "rbr_id"):
            del self.rbr_id
        self.deploy = True


class SharedMultiTaskHeads(nn.Module):
    """Lightweight multi-scale neck + Road, Lane, and Anchor-Free Center Detection heads.

    Takes backbone features `(c2, c3, c4, c5)` at strides `(2, 4, 8, 16)`:
    - Lane Head uses `c2` (stride 2) + `c3` (stride 4) skip connections so distant thin lane markings
      preserve crisp geometry.
    - Road Head decodes at stride 4 -> stride 2 -> full resolution.
    - Center Detection Head operates at stride 8 (`f3_fused`, enriched by top-down `c5 -> c4 -> c3` context)
      with zero `ScatterND` ops.
    """
    def __init__(
        self,
        in_channels: tuple[int, int, int, int],
        neck_c: int = 64,
        seg_c: int = 32,
        num_road_classes: int = 3,
        num_lane_classes: int = 5,
        num_det_classes: int = 4,
    ):
        super().__init__()
        c2, c3, c4, c5 = in_channels

        # Top-down FPN projections
        self.lat5 = ConvBNReLU(c5, neck_c, k=1)
        self.lat4 = ConvBNReLU(c4, neck_c, k=1)
        self.lat3 = ConvBNReLU(c3, seg_c, k=1)
        self.lat2 = ConvBNReLU(c2, seg_c // 2, k=1)

        self.fuse4 = DWConvBlock(neck_c, neck_c, k=3)      # Stride 8 enriched feature
        self.fuse3 = DWConvBlock(neck_c + seg_c, seg_c, k=3)  # Stride 4 shared seg feature

        # Road segmentation branch (Stride 4 -> Stride 2 -> Stride 1)
        self.road_dec = nn.Sequential(
            DWConvBlock(seg_c, seg_c, k=3),
            nn.Conv2d(seg_c, num_road_classes, kernel_size=1),
        )

        # Lane segmentation branch (fuses Stride 4 with Stride 2 detail for thin lines!)
        self.lane_up4_to_2 = ConvBNReLU(seg_c, seg_c // 2, k=1)
        self.lane_dec2 = nn.Sequential(
            DWConvBlock(seg_c, seg_c, k=3),
            nn.Conv2d(seg_c, num_lane_classes, kernel_size=1),
        )

        # Anchor-Free CenterNet-lite Detection Head at Stride 8
        # Also aggregates context from Stride 16 via `fuse4`
        self.det_stem = nn.Sequential(
            DWConvBlock(neck_c, neck_c, k=3),
            DWConvBlock(neck_c, neck_c, k=3),
        )
        self.det_hm = nn.Conv2d(neck_c, num_det_classes, kernel_size=1)
        self.det_reg = nn.Conv2d(neck_c, 4, kernel_size=1)

        # Prior bias init for focal heatmap stability (-2.19 -> initial prob ~0.10)
        nn.init.constant_(self.det_hm.bias, -2.19)

    def forward(self, feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]):
        f2, f3, f4, f5 = feats
        in_h, in_w = f2.shape[2] * 2, f2.shape[3] * 2

        p5 = self.lat5(f5)  # stride 16
        p4 = self.fuse4(self.lat4(f4) + F.interpolate(p5, size=f4.shape[2:], mode="nearest"))  # stride 8

        # Detection at stride 8
        det_feat = self.det_stem(p4)
        hm_logits = self.det_hm(det_feat)
        reg_out = self.det_reg(det_feat)

        # Segmentation top-down to stride 4 & stride 2
        p4_up = F.interpolate(p4, size=f3.shape[2:], mode="nearest")
        p3 = self.fuse3(torch.cat([self.lat3(f3), p4_up], dim=1))  # stride 4

        road_s4 = self.road_dec(p3)
        road_logits = F.interpolate(road_s4, size=(in_h, in_w), mode="bilinear", align_corners=False)

        l2 = torch.cat(
            [self.lat2(f2), F.interpolate(self.lane_up4_to_2(p3), size=f2.shape[2:], mode="bilinear", align_corners=False)],
            dim=1,
        )  # stride 2
        lane_s2 = self.lane_dec2(l2)
        lane_logits = F.interpolate(lane_s2, size=(in_h, in_w), mode="bilinear", align_corners=False)

        return {
            "road_logits": road_logits,
            "lane_logits": lane_logits,
            "det_hm": hm_logits,
            "det_reg": reg_out,
        }


class PiRepADAS(nn.Module):
    """Option 1: Custom Structural Re-parameterizable Multi-Task Network (`PiRepADAS`).

    Width multiplier `width_mult` scales channels:
    - `nano` (`width_mult=0.75`): ~240K params (ultra-fast >25-35 FPS target on Pi 4)
    - `small` (`width_mult=1.0`): ~410K params (balanced high accuracy & speed)
    """
    def __init__(
        self,
        width_mult: float = 1.0,
        num_road_classes: int = 3,
        num_lane_classes: int = 5,
        num_det_classes: int = 4,
        deploy: bool = False,
    ):
        super().__init__()
        c = [max(16, int(round(ch * width_mult / 8) * 8)) for ch in (24, 40, 80, 128)]
        # Stage 1: Stride 2
        self.stage1 = nn.Sequential(
            RepConvBlock(3, c[0], stride=2, deploy=deploy),
            RepConvBlock(c[0], c[0], stride=1, deploy=deploy),
        )
        # Stage 2: Stride 4
        self.stage2 = nn.Sequential(
            RepConvBlock(c[0], c[1], stride=2, deploy=deploy),
            RepConvBlock(c[1], c[1], stride=1, deploy=deploy),
        )
        # Stage 3: Stride 8
        self.stage3 = nn.Sequential(
            RepConvBlock(c[1], c[2], stride=2, deploy=deploy),
            DWConvBlock(c[2], c[2], k=3, s=1),
            RepConvBlock(c[2], c[2], stride=1, deploy=deploy),
        )
        # Stage 4: Stride 16
        self.stage4 = nn.Sequential(
            RepConvBlock(c[2], c[3], stride=2, deploy=deploy),
            DWConvBlock(c[3], c[3], k=5, s=1),
            RepConvBlock(c[3], c[3], stride=1, deploy=deploy),
        )

        neck_c = max(48, int(round(64 * width_mult / 8) * 8))
        seg_c = max(24, int(round(32 * width_mult / 8) * 8))
        self.heads = SharedMultiTaskHeads(
            in_channels=(c[0], c[1], c[2], c[3]),
            neck_c=neck_c,
            seg_c=seg_c,
            num_road_classes=num_road_classes,
            num_lane_classes=num_lane_classes,
            num_det_classes=num_det_classes,
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f2 = self.stage1(x)
        f3 = self.stage2(f2)
        f4 = self.stage3(f3)
        f5 = self.stage4(f4)
        return self.heads((f2, f3, f4, f5))

    def switch_to_deploy(self):
        for m in self.modules():
            if isinstance(m, RepConvBlock):
                m.switch_to_deploy()


class MobileV3ADAS(nn.Module):
    """Option 2: Pretrained MobileNetV3-Small Backbone + SharedMultiTaskHeads (`MobileV3ADAS`)."""
    def __init__(
        self,
        pretrained: bool = True,
        num_road_classes: int = 3,
        num_lane_classes: int = 5,
        num_det_classes: int = 4,
    ):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v3_small(weights=weights).features
        # MobileNetV3-Small feature tap indices:
        # [0]: stride 2 (16 ch)
        # [1]: stride 4 (16 ch)
        # [2..3]: stride 8 (24 ch)
        # [4..8]: stride 16 (48 ch)
        self.s1 = backbone[:1]     # stride 2, 16 ch
        self.s2 = backbone[1:2]    # stride 4, 16 ch
        self.s3 = backbone[2:4]    # stride 8, 24 ch
        self.s4 = backbone[4:9]    # stride 16, 48 ch

        self.heads = SharedMultiTaskHeads(
            in_channels=(16, 16, 24, 48),
            neck_c=64,
            seg_c=32,
            num_road_classes=num_road_classes,
            num_lane_classes=num_lane_classes,
            num_det_classes=num_det_classes,
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f2 = self.s1(x)
        f3 = self.s2(f2)
        f4 = self.s3(f3)
        f5 = self.s4(f4)
        return self.heads((f2, f3, f4, f5))

    def switch_to_deploy(self):
        pass


def build_model(arch: str, **kwargs) -> nn.Module:
    arch = arch.lower()
    if arch == "pirep_nano":
        return PiRepADAS(width_mult=0.75, **kwargs)
    if arch == "pirep_small":
        return PiRepADAS(width_mult=1.0, **kwargs)
    if arch == "mobilev3_small":
        return MobileV3ADAS(**kwargs)
    raise ValueError(f"Unknown architecture: {arch}")
