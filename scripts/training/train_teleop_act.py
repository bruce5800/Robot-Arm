#!/usr/bin/env python3
"""Fast, well-regularized LeRobot ACT training on 50 real leader-follower teleop episodes (Apple Silicon MPS)."""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CAMERAS = ("workspace", "wrist")
TICKS_TO_DEG = 360.0 / 4096.0


def setup_offline_cache():
    cache = ROOT / ".cache-act"
    os.environ["HF_HOME"] = str(cache / "huggingface")
    os.environ["HF_DATASETS_CACHE"] = str(cache / "datasets")
    os.environ["TORCH_HOME"] = str(cache / "torch")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def atomic_json(path: Path, value: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


class InMemoryTeleopACTDataset:
    """Zero-disk-IO dataset serving (state, workspace_rgb, wrist_rgb, action_chunk, action_is_pad)."""

    def __init__(self, episodes: list[dict], stats: dict, chunk_size: int, stride: int = 1, offset: int = 0):
        import torch
        self.episodes = episodes
        self.chunk_size = chunk_size
        self.stride = max(1, int(stride))
        self.state_mean = np.asarray(stats["state"]["mean"], dtype=np.float32)
        self.state_std = np.asarray(stats["state"]["std"], dtype=np.float32)
        self.action_mean = np.asarray(stats["action"]["mean"], dtype=np.float32)
        self.action_std = np.asarray(stats["action"]["std"], dtype=np.float32)
        self._torch = torch
        self.index_map: list[tuple[int, int]] = []
        self.set_offset(offset)

    def set_offset(self, offset: int):
        self.index_map = []
        off = int(offset) % self.stride
        for ep_i, ep in enumerate(self.episodes):
            n = len(ep["states_ticks"])
            for t in range(off, n, self.stride):
                self.index_map.append((ep_i, t))

    def __len__(self) -> int:
        return len(self.index_map)

    @staticmethod
    def _decode_rgb_chw_uint8(jpg_bytes: bytes) -> np.ndarray:
        arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb.transpose(2, 0, 1))  # (3, H, W) uint8

    def __getitem__(self, idx: int) -> dict:
        torch = self._torch
        ep_i, t = self.index_map[idx]
        ep = self.episodes[ep_i]
        states = ep["states_ticks"]
        actions = ep["actions_ticks"]
        n = len(actions)

        state_raw = states[t]
        state_norm = (state_raw - self.state_mean) / self.state_std

        end_t = min(t + self.chunk_size, n)
        valid_len = end_t - t
        chunk_raw = np.empty((self.chunk_size, 6), dtype=np.float32)
        chunk_raw[:valid_len] = actions[t:end_t]
        if valid_len < self.chunk_size:
            chunk_raw[valid_len:] = actions[-1]
        is_pad = np.zeros((self.chunk_size,), dtype=bool)
        if valid_len < self.chunk_size:
            is_pad[valid_len:] = True
        chunk_norm = (chunk_raw - self.action_mean) / self.action_std

        ws_u8 = self._decode_rgb_chw_uint8(ep["workspace_jpegs"][t])
        wr_u8 = self._decode_rgb_chw_uint8(ep["wrist_jpegs"][t])

        return {
            "observation.state": torch.from_numpy(state_norm),
            "state_raw_ticks": torch.from_numpy(state_raw.copy()),
            "action": torch.from_numpy(chunk_norm),
            "action_raw_ticks": torch.from_numpy(chunk_raw),
            "action_is_pad": torch.from_numpy(is_pad),
            "ws_u8": torch.from_numpy(ws_u8),
            "wr_u8": torch.from_numpy(wr_u8),
        }


def prepare_gpu_batch(batch: dict, device: str, augment: bool, spatial_jitter: bool, imagenet_mean, imagenet_std) -> dict:
    import torch
    import torch.nn.functional as F

    out = {
        "observation.state": batch["observation.state"].to(device, non_blocking=True),
        "action": batch["action"].to(device, non_blocking=True),
        "action_is_pad": batch["action_is_pad"].to(device, non_blocking=True),
    }
    for src_key, dst_key in (("ws_u8", "observation.images.workspace"), ("wr_u8", "observation.images.wrist")):
        imgs = batch[src_key].to(device, dtype=torch.float32) / 255.0  # (B, 3, H, W)
        if augment:
            if spatial_jitter:
                b, c, h, w = imgs.shape
                pad = 6
                padded = F.pad(imgs, (pad, pad, pad, pad), mode="replicate")
                dy = random.randint(0, 2 * pad)
                dx = random.randint(0, 2 * pad)
                imgs = padded[:, :, dy : dy + h, dx : dx + w]
            # Mild brightness & contrast jitter only (preserves exact 1-pixel 3D geometry & red/turquoise hue)
            bright = 1.0 + random.uniform(-0.08, 0.08)
            contrast = 1.0 + random.uniform(-0.08, 0.08)
            mean_spatial = imgs.mean(dim=(2, 3), keepdim=True)
            imgs = ((imgs - mean_spatial) * contrast + mean_spatial) * bright
            imgs = imgs.clamp(0.0, 1.0)
        out[dst_key] = (imgs - imagenet_mean) / imagenet_std
    return out


def build_act_policy(chunk_size: int, image_hw: tuple[int, int], lr: float, lr_backbone: float, device: str):
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    h, w = image_hw
    cfg = ACTConfig(
        device=device,
        chunk_size=chunk_size,
        n_action_steps=1,
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
            "observation.images.workspace": PolicyFeature(type=FeatureType.VISUAL, shape=(3, h, w)),
            "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, h, w)),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(6,)),
        },
        optimizer_lr=lr,
        optimizer_lr_backbone=lr_backbone,
        dropout=0.1,
        kl_weight=10.0,
    )
    return ACTPolicy(cfg).to(device)


def evaluate_validation(policy, val_loader, stats: dict, device: str, imagenet_mean, imagenet_std) -> dict:
    import torch

    policy.eval()
    action_mean = np.asarray(stats["action"]["mean"], dtype=np.float32)
    action_std = np.asarray(stats["action"]["std"], dtype=np.float32)

    pred_norms, target_norms, pred_ticks_all, target_ticks_all, state_ticks_all = [], [], [], [], []
    with torch.no_grad():
        for batch in val_loader:
            gpu_obs = prepare_gpu_batch(batch, device, augment=False, spatial_jitter=False, imagenet_mean=imagenet_mean, imagenet_std=imagenet_std)
            # Only pass observation inputs to inference!
            infer_in = {
                "observation.state": gpu_obs["observation.state"],
                "observation.images.workspace": gpu_obs["observation.images.workspace"],
                "observation.images.wrist": gpu_obs["observation.images.wrist"],
            }
            p_norm = policy.predict_action_chunk(infer_in).cpu().numpy()
            y_norm = batch["action"].numpy()
            y_ticks = batch["action_raw_ticks"].numpy()
            s_ticks = batch["state_raw_ticks"].numpy()
            p_ticks = p_norm * action_std + action_mean

            pred_norms.append(p_norm)
            target_norms.append(y_norm)
            pred_ticks_all.append(p_ticks)
            target_ticks_all.append(y_ticks)
            state_ticks_all.append(s_ticks)

    pn = np.concatenate(pred_norms, axis=0)
    yn = np.concatenate(target_norms, axis=0)
    pt = np.concatenate(pred_ticks_all, axis=0)
    yt = np.concatenate(target_ticks_all, axis=0)
    st = np.concatenate(state_ticks_all, axis=0)

    err_deg = np.abs(pt - yt) * TICKS_TO_DEG
    hold_deg = np.abs(st[:, None, :] - yt) * TICKS_TO_DEG

    return {
        "windows": int(len(pt)),
        "val_norm_l1": round(float(np.abs(pn - yn).mean()), 5),
        "mae_deg": round(float(err_deg.mean()), 3),
        "hold_mae_deg": round(float(hold_deg.mean()), 3),
        "first_step_mae_deg": round(float(err_deg[:, 0].mean()), 3),
        "hold_first_step_mae_deg": round(float(hold_deg[:, 0].mean()), 3),
        "step5_mae_deg": round(float(err_deg[:, 4].mean()), 3),
        "hold_step5_mae_deg": round(float(hold_deg[:, 4].mean()), 3),
        "gripper_mae_deg": round(float(err_deg[:, :, 5].mean()), 3),
        "per_joint_mae_deg": [round(float(x), 3) for x in err_deg.mean(axis=(0, 1))],
    }


def save_checkpoint(policy, ckpt_dir: Path, deploy_meta: dict):
    if ckpt_dir.exists():
        import shutil
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(ckpt_dir)
    atomic_json(ckpt_dir / "deploy_bundle.json", deploy_meta)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/teleop_act_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/teleop_act_50ep_v1")
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-backbone", type=float, default=1e-5)
    parser.add_argument("--no-spatial-jitter", action="store_true", help="Disable random spatial crop to preserve exact camera-to-base pixel geometry")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    setup_offline_cache()
    import torch
    from torch.utils.data import DataLoader

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available!")
    device = "mps"
    torch.set_num_threads(6)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    manifest = json.loads((args.dataset / "manifest.json").read_text())
    with open(args.dataset / "train_episodes.pkl", "rb") as fp:
        train_eps = pickle.load(fp)
    with open(args.dataset / "val_episodes.pkl", "rb") as fp:
        val_eps = pickle.load(fp)

    stats = manifest["normalization"]
    image_hw = tuple(manifest["image_size_hw"])

    train_ds = InMemoryTeleopACTDataset(train_eps, stats, args.chunk_size, stride=args.stride, offset=0)
    val_ds = InMemoryTeleopACTDataset(val_eps, stats, args.chunk_size, stride=1, offset=0)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)

    if args.resume_from is not None:
        from lerobot.policies.act.modeling_act import ACTPolicy
        policy = ACTPolicy.from_pretrained(str(args.resume_from)).to(device)
        policy.config.optimizer_lr = args.lr
        policy.config.optimizer_lr_backbone = args.lr_backbone
        print(f"Resumed weights from {args.resume_from}", flush=True)
    else:
        policy = build_act_policy(args.chunk_size, image_hw, args.lr, args.lr_backbone, device)

    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    imagenet_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    args.output.mkdir(parents=True, exist_ok=True)
    print(
        f"Starting ACT Training on {device}: train={len(train_ds)} frames/ep (stride={args.stride}, {len(train_eps)} eps), "
        f"val={len(val_ds)} frames ({len(val_eps)} eps), chunk={args.chunk_size}, batch={args.batch_size}, epochs={args.epochs}",
        flush=True,
    )

    history = []
    best = None
    global_step = 0
    t_start = time.monotonic()

    base_deploy_meta = {
        "schema_version": 1,
        "fps": manifest["fps"],
        "chunk_size": args.chunk_size,
        "image_size_hw": list(image_hw),
        "cameras": list(CAMERAS),
        "normalization": stats,
        "configured_home_ticks": manifest["configured_home_ticks"],
        "median_start_home_ticks": manifest["median_start_home_ticks"],
        "robot_config": manifest["robot_config"],
    }

    if args.resume_from is not None:
        init_val = evaluate_validation(policy, val_loader, stats, device, imagenet_mean, imagenet_std)
        init_meta = dict(base_deploy_meta, epoch=0, global_step=0, validation=init_val, resumed_from=str(args.resume_from))
        save_checkpoint(policy, args.output / "checkpoints" / "best", init_meta)
        best = {
            "epoch": 0,
            "global_step": 0,
            "val_norm_l1": init_val["val_norm_l1"],
            "validation": init_val,
            "checkpoint": str(args.output / "checkpoints" / "best"),
        }
        atomic_json(args.output / "best.json", best)
        print(f"Baseline resumed checkpoint: val_l1={init_val['val_norm_l1']:.4f}, MAE={init_val['mae_deg']:.2f}°", flush=True)

    for epoch in range(1, args.epochs + 1):
        if args.stride > 1:
            train_ds.set_offset(epoch - 1)
            train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
        ep_t0 = time.monotonic()
        policy.train()
        loss_sum = 0.0
        l1_sum = 0.0
        kld_sum = 0.0
        seen = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            gpu_batch = prepare_gpu_batch(
                batch,
                device,
                augment=True,
                spatial_jitter=not args.no_spatial_jitter,
                imagenet_mean=imagenet_mean,
                imagenet_std=imagenet_std,
            )
            optimizer.zero_grad(set_to_none=True)
            loss, loss_dict = policy(gpu_batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} step {step_idx}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            optimizer.step()
            scheduler.step()

            bsz = len(batch["observation.state"])
            loss_sum += float(loss.detach().cpu()) * bsz
            l1_sum += float(loss_dict["l1_loss"]) * bsz
            kld_sum += float(loss_dict.get("kld_loss", 0.0)) * bsz
            seen += bsz
            global_step += 1

            if step_idx % 300 == 0:
                print(
                    f"  [Epoch {epoch:02d}/{args.epochs}] step {step_idx}/{len(train_loader)} "
                    f"loss={loss_sum/seen:.4f} l1={l1_sum/seen:.4f} lr={scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )

        val_metrics = evaluate_validation(policy, val_loader, stats, device, imagenet_mean, imagenet_std)
        ep_sec = time.monotonic() - ep_t0
        elapsed_min = (time.monotonic() - t_start) / 60.0
        eta_min = ((time.monotonic() - t_start) / epoch) * (args.epochs - epoch) / 60.0

        deploy_meta = dict(base_deploy_meta, epoch=epoch, global_step=global_step, validation=val_metrics)
        save_checkpoint(policy, args.output / "checkpoints" / "latest", deploy_meta)
        if epoch in (15, 30, args.epochs):
            save_checkpoint(policy, args.output / "checkpoints" / f"epoch_{epoch:03d}", deploy_meta)

        if best is None or val_metrics["val_norm_l1"] < best["val_norm_l1"]:
            best = {
                "epoch": epoch,
                "global_step": global_step,
                "val_norm_l1": val_metrics["val_norm_l1"],
                "validation": val_metrics,
                "checkpoint": str(args.output / "checkpoints" / "best"),
            }
            save_checkpoint(policy, args.output / "checkpoints" / "best", deploy_meta)
            atomic_json(args.output / "best.json", best)

        rec = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": round(loss_sum / seen, 5),
            "train_l1": round(l1_sum / seen, 5),
            "train_kld": round(kld_sum / seen, 5),
            "lr": scheduler.get_last_lr()[0],
            "epoch_seconds": round(ep_sec, 1),
            "validation": val_metrics,
        }
        history.append(rec)
        atomic_json(args.output / "history.json", history)
        atomic_json(
            args.output / "progress.json",
            {
                "status": "complete" if epoch == args.epochs else "training",
                "updated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                "epoch": epoch,
                "total_epochs": args.epochs,
                "elapsed_min": round(elapsed_min, 2),
                "eta_min": round(eta_min, 2),
                "latest": rec,
                "best": best,
            },
        )
        print(
            f"EPOCH {epoch:02d}/{args.epochs} ({ep_sec:.1f}s, ETA {eta_min:.1f}m) | "
            f"train_l1={rec['train_l1']:.4f} | val_l1={val_metrics['val_norm_l1']:.4f} | "
            f"MAE={val_metrics['mae_deg']:.2f}° (hold {val_metrics['hold_mae_deg']:.2f}°) | "
            f"step1={val_metrics['first_step_mae_deg']:.2f}° (hold {val_metrics['hold_first_step_mae_deg']:.2f}°) | "
            f"grip={val_metrics['gripper_mae_deg']:.2f}° | best=ep{best['epoch']}",
            flush=True,
        )

    print(f"Training Complete! Best checkpoint: Epoch {best['epoch']} (val_l1={best['val_norm_l1']}, MAE={best['validation']['mae_deg']}°)", flush=True)


if __name__ == "__main__":
    main()
