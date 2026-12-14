#!/usr/bin/env python3
"""ACT v4 Visual-Prompted Multi-Object Trainer (110 episodes: 50 red + 60 multi-object cluttered)."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from multi_object_tracker import ENV_STATE_V4_DIM, draw_visual_prompt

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


def atomic_json(path: Path, value: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


class MultiObjectACTDataset:
    """Balanced in-RAM dataset: uses stride_multi=2 on 60 cluttered eps and stride_red=3 on 50 single-red eps."""

    def __init__(self, episodes: list[dict], stats: dict, chunk_size: int, stride_multi: int = 2, stride_red: int = 3, is_val: bool = False):
        import torch
        self.episodes = episodes
        self.chunk_size = chunk_size
        self.stride_multi = 1 if is_val else max(1, int(stride_multi))
        self.stride_red = 1 if is_val else max(1, int(stride_red))
        self.state_mean = np.asarray(stats["state"]["mean"], dtype=np.float32)
        self.state_std = np.asarray(stats["state"]["std"], dtype=np.float32)
        self.action_mean = np.asarray(stats["action"]["mean"], dtype=np.float32)
        self.action_std = np.asarray(stats["action"]["std"], dtype=np.float32)
        self.env_mean = np.asarray(stats["env_state"]["mean"], dtype=np.float32)
        self.env_std = np.asarray(stats["env_state"]["std"], dtype=np.float32)
        self._torch = torch
        self.index_map: list[tuple[int, int]] = []
        self.set_offset(0)

    def set_offset(self, epoch_idx: int):
        self.index_map = []
        for ep_i, ep in enumerate(self.episodes):
            n = len(ep["states_ticks"])
            st = self.stride_multi if ep.get("source_group") == "multi_object" else self.stride_red
            off = epoch_idx % st
            for t in range(off, n, st):
                self.index_map.append((ep_i, t))

    def __len__(self) -> int:
        return len(self.index_map)

    @staticmethod
    def _augment_color_agnostic_bgr(bgr: np.ndarray) -> np.ndarray:
        """Break color shortcuts (e.g. red-cube bias) BEFORE drawing the bright-green Visual Prompt."""
        p = random.random()
        if p < 0.50:
            # Full-spectrum Hue rotation (+-180 deg) + mild S/V jitter
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int16)
            hsv[:, :, 0] = (hsv[:, :, 0] + random.randint(0, 179)) % 180
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.75, 1.25), 0, 255)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.85, 1.15), 0, 255)
            return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        if p < 0.70:
            # Grayscale/strongly desaturated so ResNet18 relies purely on geometry + green Visual Prompt
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return bgr

    @staticmethod
    def _decode_prompted_rgb_chw_uint8(jpg_bytes: bytes, env_row: np.ndarray, is_workspace: bool, color_aug: bool) -> np.ndarray:
        bgr = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if color_aug:
            bgr = MultiObjectACTDataset._augment_color_agnostic_bgr(bgr)
        # Draw identical bright-green Visual Prompt AFTER color augmentation on BOTH workspace and wrist!
        if is_workspace:
            ws_xy = (float(env_row[0]), float(env_row[1]))
            ws_bwbh = (float(env_row[2]), float(env_row[3])) if env_row[5] > 0.5 else None
            bgr = draw_visual_prompt(bgr, ws_xy, ws_bwbh)
        else:
            if env_row[11] > 0.5:
                wr_xy = (float(env_row[6]), float(env_row[7]))
                wr_bwbh = (float(env_row[8]), float(env_row[9]))
                bgr = draw_visual_prompt(bgr, wr_xy, wr_bwbh)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb.transpose(2, 0, 1))

    def __getitem__(self, idx: int) -> dict:
        torch = self._torch
        ep_i, t = self.index_map[idx]
        ep = self.episodes[ep_i]
        states = ep["states_ticks"]
        actions = ep["actions_ticks"]
        envs = ep["env_features_raw"]
        n = len(actions)

        state_raw = states[t]
        state_norm = (state_raw - self.state_mean) / self.state_std
        env_norm = (envs[t] - self.env_mean) / self.env_std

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

        do_color_aug = not (self.stride_multi == 1 and self.stride_red == 1)
        ws_u8 = self._decode_prompted_rgb_chw_uint8(ep["workspace_jpegs"][t], envs[t], is_workspace=True, color_aug=do_color_aug)
        wr_u8 = self._decode_prompted_rgb_chw_uint8(ep["wrist_jpegs"][t], envs[t], is_workspace=False, color_aug=do_color_aug)

        return {
            "observation.state": torch.from_numpy(state_norm),
            "observation.environment_state": torch.from_numpy(env_norm),
            "state_raw_ticks": torch.from_numpy(state_raw.copy()),
            "action": torch.from_numpy(chunk_norm),
            "action_raw_ticks": torch.from_numpy(chunk_raw),
            "action_is_pad": torch.from_numpy(is_pad),
            "ws_u8": torch.from_numpy(ws_u8),
            "wr_u8": torch.from_numpy(wr_u8),
            "is_multi": 1 if ep.get("source_group") == "multi_object" else 0,
        }


def prepare_gpu_batch(batch: dict, device: str, augment: bool, imagenet_mean, imagenet_std) -> dict:
    import torch

    env_t = batch["observation.environment_state"].to(device, non_blocking=True)
    if augment:
        env_t = env_t + 0.015 * torch.randn_like(env_t)

    out = {
        "observation.state": batch["observation.state"].to(device, non_blocking=True),
        "observation.environment_state": env_t,
        "action": batch["action"].to(device, non_blocking=True),
        "action_is_pad": batch["action_is_pad"].to(device, non_blocking=True),
    }
    for src_key, dst_key in (("ws_u8", "observation.images.workspace"), ("wr_u8", "observation.images.wrist")):
        imgs = batch[src_key].to(device, dtype=torch.float32) / 255.0
        if augment:
            bright = 1.0 + random.uniform(-0.10, 0.10)
            contrast = 1.0 + random.uniform(-0.10, 0.10)
            mean_spatial = imgs.mean(dim=(2, 3), keepdim=True)
            imgs = ((imgs - mean_spatial) * contrast + mean_spatial) * bright
            imgs = imgs.clamp(0.0, 1.0)
        out[dst_key] = (imgs - imagenet_mean) / imagenet_std
    return out


def build_v4_policy(
    chunk_size: int, image_hw: tuple[int, int], lr: float, lr_backbone: float, device: str, warm_ckpt: Path | None
):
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
            "observation.environment_state": PolicyFeature(type=FeatureType.ENV, shape=(ENV_STATE_V4_DIM,)),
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
    policy = ACTPolicy(cfg)

    if warm_ckpt is not None and warm_ckpt.exists():
        old_policy = ACTPolicy.from_pretrained(str(warm_ckpt))
        old_sd = old_policy.state_dict()
        new_sd = policy.state_dict()
        copied = 0
        for k, v in old_sd.items():
            if k in new_sd and new_sd[k].shape == v.shape:
                new_sd[k] = v.clone()
                copied += 1
        policy.load_state_dict(new_sd)
        del old_policy
        print(f"Warm-started {copied}/{len(new_sd)} matching tensors from {warm_ckpt}", flush=True)

    # Freeze early ResNet18 stages (conv1..layer2) for 2x speedup and spatial feature stability
    for name, param in policy.named_parameters():
        if any(name.startswith(p) for p in ("model.backbone.conv1", "model.backbone.bn1", "model.backbone.layer1", "model.backbone.layer2")):
            param.requires_grad = False
    return policy.to(device)


def evaluate_validation(policy, val_loader, stats: dict, device: str, imagenet_mean, imagenet_std) -> dict:
    import torch

    policy.eval()
    action_mean = np.asarray(stats["action"]["mean"], dtype=np.float32)
    action_std = np.asarray(stats["action"]["std"], dtype=np.float32)

    pred_norms, target_norms, pred_ticks_all, target_ticks_all, state_ticks_all, multi_flags = [], [], [], [], [], []
    with torch.no_grad():
        for batch in val_loader:
            gpu_obs = prepare_gpu_batch(batch, device, augment=False, imagenet_mean=imagenet_mean, imagenet_std=imagenet_std)
            infer_in = {
                "observation.state": gpu_obs["observation.state"],
                "observation.environment_state": gpu_obs["observation.environment_state"],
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
            multi_flags.append(batch["is_multi"].numpy())

    pn = np.concatenate(pred_norms, axis=0)
    yn = np.concatenate(target_norms, axis=0)
    pt = np.concatenate(pred_ticks_all, axis=0)
    yt = np.concatenate(target_ticks_all, axis=0)
    st = np.concatenate(state_ticks_all, axis=0)
    mf = np.concatenate(multi_flags, axis=0).astype(bool)

    err_deg = np.abs(pt - yt) * TICKS_TO_DEG
    hold_deg = np.abs(st[:, None, :] - yt) * TICKS_TO_DEG
    multi_mae = float(err_deg[mf].mean()) if mf.any() else float(err_deg.mean())
    multi_step1 = float(err_deg[mf, 0].mean()) if mf.any() else float(err_deg[:, 0].mean())

    return {
        "windows": int(len(pt)),
        "val_norm_l1": round(float(np.abs(pn - yn).mean()), 5),
        "mae_deg": round(float(err_deg.mean()), 3),
        "hold_mae_deg": round(float(hold_deg.mean()), 3),
        "first_step_mae_deg": round(float(err_deg[:, 0].mean()), 3),
        "multi_obj_mae_deg": round(multi_mae, 3),
        "multi_obj_step1_deg": round(multi_step1, 3),
        "gripper_mae_deg": round(float(err_deg[:, :, 5].mean()), 3),
        "per_joint_mae_deg": [round(float(x), 3) for x in err_deg.mean(axis=(0, 1))],
    }


def save_checkpoint(policy, ckpt_dir: Path, deploy_meta: dict):
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(ckpt_dir)
    atomic_json(ckpt_dir / "deploy_bundle.json", deploy_meta)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/teleop_act_v4_raw")
    parser.add_argument("--warm-start", type=Path, default=ROOT / "runs/teleop_act_v4_multi/checkpoints/best")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/teleop_act_v4_color_agnostic")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--lr-backbone", type=float, default=1.5e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    setup_offline_cache()
    import torch
    from torch.utils.data import DataLoader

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

    train_ds = MultiObjectACTDataset(train_eps, stats, args.chunk_size, stride_multi=2, stride_red=3, is_val=False)
    val_ds = MultiObjectACTDataset(val_eps, stats, args.chunk_size, is_val=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)

    policy = build_v4_policy(args.chunk_size, image_hw, args.lr, args.lr_backbone, device, args.warm_start)
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=2e-6)

    imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    imagenet_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    args.output.mkdir(parents=True, exist_ok=True)
    print(
        f"Starting ACT v4 Multi-Object Training on {device}: train={len(train_ds)} frames/ep ({len(train_eps)} eps), "
        f"val={len(val_ds)} frames ({len(val_eps)} eps), batch={args.batch_size}, epochs={args.epochs}",
        flush=True,
    )

    history = []
    best = None
    global_step = 0
    t_start = time.monotonic()

    base_deploy_meta = {
        "schema_version": 4,
        "use_visual_env_state": True,
        "use_visual_prompt": True,
        "use_wrist_visual_prompt": True,
        "env_state_dim": ENV_STATE_V4_DIM,
        "fps": manifest["fps"],
        "chunk_size": args.chunk_size,
        "image_size_hw": list(image_hw),
        "cameras": list(CAMERAS),
        "normalization": stats,
        "configured_home_ticks": manifest["configured_home_ticks"],
        "median_start_home_ticks": manifest["median_start_home_ticks"],
        "robot_config": manifest["robot_config"],
    }

    for epoch in range(1, args.epochs + 1):
        train_ds.set_offset(epoch - 1)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
        ep_t0 = time.monotonic()
        policy.train()
        l1_sum, seen = 0.0, 0

        for batch in train_loader:
            gpu_batch = prepare_gpu_batch(batch, device, augment=True, imagenet_mean=imagenet_mean, imagenet_std=imagenet_std)
            optimizer.zero_grad(set_to_none=True)
            loss, loss_dict = policy(gpu_batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            optimizer.step()
            scheduler.step()

            bsz = len(batch["observation.state"])
            l1_sum += float(loss_dict["l1_loss"]) * bsz
            seen += bsz
            global_step += 1

        val_metrics = evaluate_validation(policy, val_loader, stats, device, imagenet_mean, imagenet_std)
        ep_sec = time.monotonic() - ep_t0
        eta_min = ((time.monotonic() - t_start) / epoch) * (args.epochs - epoch) / 60.0

        deploy_meta = dict(base_deploy_meta, epoch=epoch, global_step=global_step, validation=val_metrics)
        save_checkpoint(policy, args.output / "checkpoints" / "latest", deploy_meta)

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
            "train_l1": round(l1_sum / seen, 5),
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
                "eta_min": round(eta_min, 2),
                "latest": rec,
                "best": best,
            },
        )
        print(
            f"EPOCH {epoch:02d}/{args.epochs} ({ep_sec:.1f}s, ETA {eta_min:.1f}m) | "
            f"train_l1={rec['train_l1']:.4f} | val_l1={val_metrics['val_norm_l1']:.4f} | "
            f"MAE={val_metrics['mae_deg']:.2f}° (multi={val_metrics['multi_obj_mae_deg']:.2f}°, hold={val_metrics['hold_mae_deg']:.2f}°) | "
            f"step1={val_metrics['first_step_mae_deg']:.2f}° (multi={val_metrics['multi_obj_step1_deg']:.2f}°) | "
            f"grip={val_metrics['gripper_mae_deg']:.2f}° | best=ep{best['epoch']}",
            flush=True,
        )

    print(
        f"v4 Multi-Object Training Complete! Best: Epoch {best['epoch']} "
        f"(val_l1={best['val_norm_l1']}, MAE={best['validation']['mae_deg']}°, multi_MAE={best['validation']['multi_obj_mae_deg']}°)",
        flush=True,
    )


if __name__ == "__main__":
    main()
