"""Multi-Task Masked Loss Functions for Road Seg, Thin-Lane Seg & Center Detection (Stage 10)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def multiclass_soft_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = 255,
    include_bg: bool = False,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Differentiable Soft Dice Loss across foreground classes while respecting `ignore_index`."""
    num_classes = logits.shape[1]
    valid = (targets != ignore_index)
    if not valid.any():
        return logits.sum() * 0.0

    safe_t = torch.where(valid, targets, torch.zeros_like(targets))
    probs = F.softmax(logits, dim=1)
    one_hot = F.one_hot(safe_t, num_classes=num_classes).permute(0, 3, 1, 2).float()

    valid_f = valid.unsqueeze(1).float()
    probs = probs * valid_f
    one_hot = one_hot * valid_f

    start_c = 0 if include_bg else 1
    probs = probs[:, start_c:]
    one_hot = one_hot[:, start_c:]

    inter = (probs * one_hot).sum(dim=(0, 2, 3))
    card = (probs + one_hot).sum(dim=(0, 2, 3))
    dice = (2.0 * inter + eps) / (card + eps)
    return 1.0 - dice.mean()


def center_focal_loss(pred_logits: torch.Tensor, gt_hm: torch.Tensor) -> torch.Tensor:
    """Penalty-reduced focal loss for CenterNet heatmap logits (numerically stable under FP16 AMP)."""
    pred = torch.clamp(torch.sigmoid(pred_logits.float()), 1e-4, 1.0 - 1e-4)
    gt = gt_hm.float()
    pos_inds = gt.eq(1.0).float()
    neg_inds = gt.lt(1.0).float()
    neg_weights = torch.pow(1.0 - gt, 4.0)

    pos_loss = torch.log(pred) * torch.pow(1.0 - pred, 2.0) * pos_inds
    neg_loss = torch.log(1.0 - pred) * torch.pow(pred, 2.0) * neg_weights * neg_inds

    num_pos = pos_inds.sum()
    loss_sum = (pos_loss + neg_loss).sum()
    if num_pos > 0:
        return -loss_sum / num_pos
    return -neg_loss.sum() / max(1.0, float(pred.shape[0]))


class MultiTaskADASLoss(nn.Module):
    """Balanced Multi-Task Loss with per-sample `task_valid` masking.

    Never treats missing annotations as background!
    """
    def __init__(
        self,
        w_road: float = 1.0,
        w_lane: float = 2.2,
        w_det_hm: float = 1.2,
        w_det_reg: float = 1.5,
        num_lane_classes: int = 5,
    ):
        super().__init__()
        self.w_road = w_road
        self.w_lane = w_lane
        self.w_det_hm = w_det_hm
        self.w_det_reg = w_det_reg

        # Upweight thin lane foreground classes (1..4) vs abundant background (0)
        lane_weights = torch.tensor([1.0] + [8.0] * (num_lane_classes - 1), dtype=torch.float32)
        self.register_buffer("lane_ce_weights", lane_weights)
        road_weights = torch.tensor([1.0, 1.25, 1.4], dtype=torch.float32)
        self.register_buffer("road_ce_weights", road_weights)

    def forward(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        tv = batch["task_valid"]  # [B, 3] -> (road_ok, lane_ok, det_ok)
        zero = preds["road_logits"].sum() * 0.0

        # 1. Road Segmentation Loss (CE + Soft Dice)
        road_ok = tv[:, 0]
        if road_ok.any():
            rl = preds["road_logits"][road_ok]
            rt = batch["road_mask"][road_ok]
            ce_r = F.cross_entropy(rl, rt, weight=self.road_ce_weights, ignore_index=255)
            dice_r = multiclass_soft_dice_loss(rl, rt, ignore_index=255, include_bg=False)
            loss_road = 0.5 * ce_r + 0.5 * dice_r
        else:
            loss_road = zero

        # 2. Thin-Lane Segmentation Loss (Class-weighted CE + Foreground Soft Dice)
        lane_ok = tv[:, 1]
        if lane_ok.any():
            ll = preds["lane_logits"][lane_ok]
            lt = batch["lane_mask"][lane_ok]
            ce_l = F.cross_entropy(ll, lt, weight=self.lane_ce_weights, ignore_index=255)
            dice_l = multiclass_soft_dice_loss(ll, lt, ignore_index=255, include_bg=False)
            loss_lane = 0.45 * ce_l + 0.55 * dice_l
        else:
            loss_lane = zero

        # 3. Anchor-Free Detection Loss (Focal Heatmap + IoU-aware Offset/LogSize Regression)
        det_ok = tv[:, 2]
        if det_ok.any():
            hm_p = preds["det_hm"][det_ok]
            hm_t = batch["det_hm"][det_ok]
            loss_hm = center_focal_loss(hm_p, hm_t)

            reg_p = preds["det_reg"][det_ok].float()
            reg_t = batch["det_reg"][det_ok].float()
            reg_m = batch["det_reg_mask"][det_ok].float()  # [B_ok, H8, W8]
            num_obj = reg_m.sum()
            if num_obj > 0:
                mask_4 = reg_m.unsqueeze(1).expand_as(reg_p)
                loss_l1 = F.smooth_l1_loss(reg_p * mask_4, reg_t * mask_4, reduction="sum", beta=0.5) / (num_obj * 4.0)
                # Direct box IoU loss at center cells
                pw = torch.exp(torch.clamp(reg_p[:, 2], -3.0, 5.0))
                ph = torch.exp(torch.clamp(reg_p[:, 3], -3.0, 5.0))
                tw = torch.exp(torch.clamp(reg_t[:, 2], -3.0, 5.0))
                th = torch.exp(torch.clamp(reg_t[:, 3], -3.0, 5.0))
                dx_err = (reg_p[:, 0] - reg_t[:, 0]).abs()
                dy_err = (reg_p[:, 1] - reg_t[:, 1]).abs()
                iw = torch.clamp(torch.min(pw, tw) * 0.5 + torch.max(pw, tw) * 0.5 - dx_err - (pw - tw).abs() * 0.5, min=0.0)
                ih = torch.clamp(torch.min(ph, th) * 0.5 + torch.max(ph, th) * 0.5 - dy_err - (ph - th).abs() * 0.5, min=0.0)
                inter = iw * ih
                union = pw * ph + tw * th - inter + 1e-6
                iou_loss = ((1.0 - inter / union) * reg_m).sum() / num_obj
                loss_reg = loss_l1 + iou_loss
            else:
                loss_reg = reg_p.sum() * 0.0
        else:
            loss_hm = zero
            loss_reg = zero

        total = (
            self.w_road * loss_road
            + self.w_lane * loss_lane
            + self.w_det_hm * loss_hm
            + self.w_det_reg * loss_reg
        )
        return {
            "total": total,
            "road": loss_road,
            "lane": loss_lane,
            "det_hm": loss_hm,
            "det_reg": loss_reg,
        }
