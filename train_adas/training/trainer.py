"""PyTorch AMP Multi-Task Training Pipeline with Resume, Early Stopping, Plots & ONNX Export."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import MultiTaskEvaluator  # noqa: E402
from export.onnx_exporter import export_to_onnx  # noqa: E402
from losses.multitask_loss import MultiTaskADASLoss  # noqa: E402
from models.architectures import build_model  # noqa: E402
from training.dataset import ADASMultiTaskDataset  # noqa: E402


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def plot_training_curves(history: list[dict], out_png: Path, title: str):
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    axes[0].plot(epochs, [h["train_loss"]["total"] for h in history], label="Total Loss", lw=2)
    axes[0].plot(epochs, [h["train_loss"]["road"] for h in history], label="Road Loss")
    axes[0].plot(epochs, [h["train_loss"]["lane"] for h in history], label="Lane Loss")
    axes[0].plot(epochs, [h["train_loss"]["det_hm"] + h["train_loss"]["det_reg"] for h in history], label="Det Loss")
    axes[0].set_title(f"{title} - Training Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["val"]["road"]["drivable_iou"] for h in history], label="Road Drivable IoU", lw=2)
    axes[1].plot(epochs, [h["val"]["lane"]["binary_dice_f1"] for h in history], label="Lane Binary F1", lw=2)
    axes[1].plot(epochs, [h["val"]["detection"]["map50"] for h in history], label="Det mAP@50", lw=2)
    axes[1].set_title("Validation Accuracy Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(epochs, [h["val"]["composite_score"] for h in history], label="Composite Score", color="darkgreen", lw=2)
    axes[2].plot(epochs, [h["val"]["adas_lane_keeping"]["matched_ego_rate"] for h in history], label="Ego-Lane Match Rate", ls="--")
    axes[2].set_title("ADAS Composite & Lane-Keeping Stability")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0, 1.02)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def run_training(cfg_path: Path, resume: bool = False):
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    exp_name = cfg["experiment_name"]
    seed_everything(int(cfg.get("seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("use_cuda", True) else "cpu")
    use_amp = bool(cfg.get("amp", True) and device.type == "cuda")

    exp_ckpt_dir = PROJECT_ROOT / "checkpoints" / exp_name
    exp_rep_dir = PROJECT_ROOT / "reports" / exp_name
    exp_ckpt_dir.mkdir(parents=True, exist_ok=True)
    exp_rep_dir.mkdir(parents=True, exist_ok=True)
    # Persist exact experiment config for reproducibility
    (exp_rep_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    in_hw = tuple(cfg["model"]["input_hw"])
    ds_dirs = [PROJECT_ROOT / p for p in cfg["data"]["dataset_dirs"]]

    train_ds = ADASMultiTaskDataset(
        ds_dirs,
        split=cfg["data"].get("train_split", "train"),
        input_hw=in_hw,
        augment=bool(cfg["data"].get("augment", True)),
        max_samples=cfg["data"].get("max_train_samples"),
    )
    val_ds = ADASMultiTaskDataset(
        ds_dirs,
        split=cfg["data"].get("val_split", "val"),
        input_hw=in_hw,
        augment=False,
        max_samples=cfg["data"].get("max_val_samples"),
    )

    nw = int(cfg["train"].get("num_workers", 2))
    bs = int(cfg["train"]["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=(device.type == "cuda"), drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=(device.type == "cuda"))

    arch = cfg["model"]["arch"]
    m_kwargs = cfg["model"].get("kwargs", {})
    model = build_model(arch, **m_kwargs).to(device)

    loss_cfg = cfg.get("loss", {})
    criterion = MultiTaskADASLoss(
        w_road=float(loss_cfg.get("w_road", 1.0)),
        w_lane=float(loss_cfg.get("w_lane", 2.2)),
        w_det_hm=float(loss_cfg.get("w_det_hm", 1.2)),
        w_det_reg=float(loss_cfg.get("w_det_reg", 1.5)),
    ).to(device)

    epochs = int(cfg["train"]["epochs"])
    lr = float(cfg["train"]["lr"])
    wd = float(cfg["train"].get("weight_decay", 1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_score = -1.0
    patience = int(cfg["train"].get("early_stopping_patience", 15))
    no_improve = 0
    history: list[dict] = []

    last_ckpt = exp_ckpt_dir / "last.pt"
    best_ckpt = exp_ckpt_dir / "best.pt"
    init_weights = cfg["train"].get("init_weights")
    if resume and last_ckpt.exists():
        state = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        best_score = float(state.get("best_score", -1.0))
        history = state.get("history", [])
        print(f"Resumed {exp_name} from epoch {start_epoch} (best_score={best_score:.4f})")
    elif init_weights:
        iw_path = PROJECT_ROOT / init_weights
        state = torch.load(iw_path, map_location=device, weights_only=False)
        sd = state["model"] if isinstance(state, dict) and "model" in state else state
        model.load_state_dict(sd, strict=True)
        print(f"Loaded initial weights for fine-tuning from: {iw_path}")

    print(f"=== Training {exp_name} | arch={arch} | hw={in_hw} | device={device} (AMP={use_amp}) | train={len(train_ds)} val={len(val_ds)} ===")
    evaluator = MultiTaskEvaluator()
    log_jsonl = exp_rep_dir / "train_log.jsonl"

    t_start = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        loss_sums = {"total": 0.0, "road": 0.0, "lane": 0.0, "det_hm": 0.0, "det_reg": 0.0}
        n_batches = 0

        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            batch_gpu = {
                k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(imgs)
                losses = criterion(preds, batch_gpu)

            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            for k in loss_sums:
                loss_sums[k] += float(losses[k].detach().item())
            n_batches += 1

        if getattr(optimizer, "_step_count", 1) > 0:
            scheduler.step()
        avg_loss = {k: round(v / max(1, n_batches), 5) for k, v in loss_sums.items()}

        # Validation
        model.eval()
        evaluator.reset()
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["image"].to(device, non_blocking=True)
                preds = model(imgs)
                evaluator.update(preds, batch)
        val_metrics = evaluator.compute()
        ep_sec = round(time.perf_counter() - ep_t0, 2)

        rec = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
            "epoch_time_s": ep_sec,
            "train_loss": avg_loss,
            "val": val_metrics,
        }
        history.append(rec)
        with log_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        score = val_metrics["composite_score"]
        improved = score > best_score
        if improved:
            best_score = score
            no_improve = 0
            torch.save({"epoch": epoch, "arch": arch, "input_hw": in_hw, "model": model.state_dict(), "val": val_metrics}, best_ckpt)
        else:
            no_improve += 1

        # Save only `last.pt` and `best.pt` to conserve Drive D disk space!
        torch.save(
            {
                "epoch": epoch,
                "arch": arch,
                "input_hw": in_hw,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_score": best_score,
                "history": history,
            },
            last_ckpt,
        )

        print(
            f"Ep {epoch:03d}/{epochs:03d} ({ep_sec:.1f}s) | Loss={avg_loss['total']:.4f} "
            f"(R:{avg_loss['road']:.3f} L:{avg_loss['lane']:.3f} Hm:{avg_loss['det_hm']:.3f} Reg:{avg_loss['det_reg']:.3f}) | "
            f"RoadIoU={val_metrics['road']['drivable_iou']:.3f} LaneF1={val_metrics['lane']['binary_dice_f1']:.3f} "
            f"mAP50={val_metrics['detection']['map50']:.3f} EgoMatch={val_metrics['adas_lane_keeping']['matched_ego_rate']:.2f} "
            f"{'[*BEST*]' if improved else ''}",
            flush=True,
        )

        if no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
            break

    plot_training_curves(history, exp_rep_dir / "loss_and_metrics_curves.png", title=exp_name)

    # Load best checkpoint and export deploy-ready ONNX
    best_state = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model_cpu = build_model(arch, **m_kwargs).cpu()
    model_cpu.load_state_dict(best_state["model"])
    onnx_out = exp_ckpt_dir / f"{exp_name}_best.onnx"
    onnx_info = export_to_onnx(model_cpu, onnx_out, input_hw=in_hw)

    summary = {
        "experiment_name": exp_name,
        "arch": arch,
        "input_hw": list(in_hw),
        "total_training_time_s": round(time.perf_counter() - t_start, 2),
        "best_epoch": int(best_state["epoch"]),
        "best_val_metrics": best_state["val"],
        "onnx_export": onnx_info,
    }
    (exp_rep_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== Finished {exp_name} | Best Composite={best_score:.4f} (Ep {best_state['epoch']}) | ONNX -> {onnx_out} ===")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Train Multi-Task Edge AI ADAS Model.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    run_training(args.config, resume=args.resume)


if __name__ == "__main__":
    main()
