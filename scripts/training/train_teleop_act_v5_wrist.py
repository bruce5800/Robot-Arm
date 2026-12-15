#!/usr/bin/env python3
"""ACT v5 Wrist-Only Visual-Prompted Trainer (Eye-in-Hand, zero workspace camera dependency).

Reuses the 110 raw episodes in datasets/teleop_act_v4_raw, slicing each episode from
the first frame where the wrist camera sees the target (skipping the blind upward-looking
home dive) so the policy seamlessly takes over from an active-search scan pose.
"""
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
from multi_object_tracker import draw_visual_prompt

ENV_STATE_V5_WRIST_DIM = 20  # wr_feat(6) + shape_hint(2) + dq_short(6) + dq_med(6)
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


def find_wrist_start_idx(ep: dict, pre_pad: int = 2) -> int:
    env = ep["env_features_raw"]
    vis = np.where(env[:, 11] > 0.5)[0]
    if len(vis) == 0:
        return 0
    return max(0, int(vis[0]) - int(pre_pad))


def compute_wrist_stats(
    train_episodes: list[dict], pre_pad: int = 2, chunk_size: int = 30, action_mode: str = "absolute"
) -> tuple[dict, list[float]]:
    all_states, all_actions, all_envs, first_seen_poses = [], [], [], []
    for ep in train_episodes:
        env = ep["env_features_raw"]
        vis = np.where(env[:, 11] > 0.5)[0]
        if len(vis) > 0:
            first_seen_poses.append(ep["states_ticks"][int(vis[0])])
        s0 = find_wrist_start_idx(ep, pre_pad=pre_pad)
        st_ep = ep["states_ticks"]
        ac_ep = ep["actions_ticks"]
        all_states.append(st_ep[s0:])
        all_envs.append(env[s0:, 6:26])
        if action_mode == "delta":
            n = len(ac_ep)
            deltas = []
            for t in range(s0, n, 2):
                end_t = min(t + chunk_size, n)
                deltas.append(ac_ep[t:end_t] - st_ep[t][None, :])
            if deltas:
                all_actions.append(np.concatenate(deltas, axis=0))
        else:
            all_actions.append(ac_ep[s0:])

    st = np.concatenate(all_states, axis=0)
    ac = np.concatenate(all_actions, axis=0)
    ev = np.concatenate(all_envs, axis=0)

    def _ms(arr: np.ndarray, floor: float) -> dict:
        return {
            "mean": arr.mean(axis=0).astype(np.float32).tolist(),
            "std": np.maximum(arr.std(axis=0), floor).astype(np.float32).tolist(),
        }

    stats = {
        "state": _ms(st, 15.0),
        "action": _ms(ac, 15.0),
        "env_state": _ms(ev, 0.05),
    }
    med_pose = np.median(np.asarray(first_seen_poses, dtype=np.float32), axis=0).tolist()
    return stats, med_pose


class WristOnlyACTDataset:
    """In-RAM wrist-only dataset sliced from first wrist-visible frame to episode end."""

    def __init__(
        self,
        episodes: list[dict],
        stats: dict,
        chunk_size: int,
        pre_pad: int = 2,
        stride_multi: int = 2,
        stride_red: int = 3,
        is_val: bool = False,
        action_mode: str = "absolute",
    ):
        import torch

        self.episodes = episodes
        self.chunk_size = chunk_size
        self.pre_pad = pre_pad
        self.stride_multi = 1 if is_val else max(1, int(stride_multi))
        self.stride_red = 1 if is_val else max(1, int(stride_red))
        self.is_val = is_val
        self.action_mode = action_mode
        self.state_mean = np.asarray(stats["state"]["mean"], dtype=np.float32)
        self.state_std = np.asarray(stats["state"]["std"], dtype=np.float32)
        self.action_mean = np.asarray(stats["action"]["mean"], dtype=np.float32)
        self.action_std = np.asarray(stats["action"]["std"], dtype=np.float32)
        self.env_mean = np.asarray(stats["env_state"]["mean"], dtype=np.float32)
        self.env_std = np.asarray(stats["env_state"]["std"], dtype=np.float32)
        self.start_indices = [find_wrist_start_idx(ep, pre_pad=pre_pad) for ep in episodes]
        self._torch = torch
        self.index_map: list[tuple[int, int]] = []
        self.set_offset(0)

    def set_offset(self, epoch_idx: int):
        self.index_map = []
        for ep_i, ep in enumerate(self.episodes):
            s0 = self.start_indices[ep_i]
            n = len(ep["states_ticks"])
            st = self.stride_multi if ep.get("source_group") == "multi_object" else self.stride_red
            off = epoch_idx % st
            for t in range(s0 + off, n, st):
                self.index_map.append((ep_i, t))

    def __len__(self) -> int:
        return len(self.index_map)

    @staticmethod
    def _augment_color_agnostic_bgr(bgr: np.ndarray) -> np.ndarray:
        p = random.random()
        if p < 0.50:
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int16)
            hsv[:, :, 0] = (hsv[:, :, 0] + random.randint(0, 179)) % 180
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.75, 1.25), 0, 255)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.85, 1.15), 0, 255)
            return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        if p < 0.70:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return bgr

    @staticmethod
    def _decode_wrist_rgb_chw_uint8(jpg_bytes: bytes, env_row26: np.ndarray, color_aug: bool) -> np.ndarray:
        bgr = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if color_aug:
            bgr = WristOnlyACTDataset._augment_color_agnostic_bgr(bgr)
        if env_row26[11] > 0.5:
            wr_xy = (float(env_row26[6]), float(env_row26[7]))
            wr_bwbh = (float(env_row26[8]), float(env_row26[9]))
            bgr = draw_visual_prompt(bgr, wr_xy, wr_bwbh)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb.transpose(2, 0, 1))

    def __getitem__(self, idx: int) -> dict:
        torch = self._torch
        ep_i, t = self.index_map[idx]
        ep = self.episodes[ep_i]
        states = ep["states_ticks"]
        actions = ep["actions_ticks"]
        env_row26 = ep["env_features_raw"][t]
        env_wrist20 = env_row26[6:26]
        n = len(actions)

        state_raw = states[t]
        state_norm = (state_raw - self.state_mean) / self.state_std
        env_norm = (env_wrist20 - self.env_mean) / self.env_std

        end_t = min(t + self.chunk_size, n)
        valid_len = end_t - t
        chunk_raw = np.empty((self.chunk_size, 6), dtype=np.float32)
        chunk_raw[:valid_len] = actions[t:end_t]
        if valid_len < self.chunk_size:
            chunk_raw[valid_len:] = actions[-1]
        is_pad = np.zeros((self.chunk_size,), dtype=bool)
        if valid_len < self.chunk_size:
            is_pad[valid_len:] = True
        target_raw = (chunk_raw - state_raw[None, :]) if self.action_mode == "delta" else chunk_raw
        chunk_norm = (target_raw - self.action_mean) / self.action_std

        wr_u8 = self._decode_wrist_rgb_chw_uint8(ep["wrist_jpegs"][t], env_row26, color_aug=not self.is_val)
        is_approach = 1.0 if (env_row26[11] > 0.5 and float(state_raw[5]) > 2120.0) else 0.0

        return {
            "observation.state": torch.from_numpy(state_norm),
            "observation.environment_state": torch.from_numpy(env_norm),
            "state_raw_ticks": torch.from_numpy(state_raw.copy()),
            "action": torch.from_numpy(chunk_norm),
            "action_raw_ticks": torch.from_numpy(chunk_raw),
            "action_is_pad": torch.from_numpy(is_pad),
            "wr_u8": torch.from_numpy(wr_u8),
            "is_multi": 1 if ep.get("source_group") == "multi_object" else 0,
            "is_approach": torch.tensor(is_approach, dtype=torch.float32),
        }


def prepare_gpu_batch(
    batch: dict,
    device: str,
    augment: bool,
    imagenet_mean,
    imagenet_std,
    approach_state_noise: float = 0.0,
    approach_state_dropout: float = 0.0,
) -> dict:
    import torch

    state_t = batch["observation.state"].to(device, non_blocking=True)
    if augment and (approach_state_noise > 0.0 or approach_state_dropout > 0.0):
        # Break absolute joint-angle memorization shortcut ONLY during wrist-visible approach phase;
        # keep gripper (joint 5) and carry/place phase clean so tray placement stays accurate.
        app_mask = (batch["is_approach"].to(device, non_blocking=True) > 0.5).unsqueeze(1)  # (B, 1)
        if approach_state_noise > 0.0:
            noise = torch.randn_like(state_t) * approach_state_noise
            noise[:, 5] = 0.0
            state_t = torch.where(app_mask, state_t + noise, state_t)
        if approach_state_dropout > 0.0:
            drop_mask = (torch.rand((state_t.shape[0], 1), device=device) < approach_state_dropout) & app_mask
            arm_zero = state_t.clone()
            arm_zero[:, :5] = 0.0
            state_t = torch.where(drop_mask, arm_zero, state_t)

    env_t = batch["observation.environment_state"].to(device, non_blocking=True)
    if augment:
        env_t = env_t + 0.015 * torch.randn_like(env_t)

    imgs = batch["wr_u8"].to(device, dtype=torch.float32) / 255.0
    if augment:
        bright = 1.0 + random.uniform(-0.10, 0.10)
        contrast = 1.0 + random.uniform(-0.10, 0.10)
        mean_spatial = imgs.mean(dim=(2, 3), keepdim=True)
        imgs = ((imgs - mean_spatial) * contrast + mean_spatial) * bright
        imgs = imgs.clamp(0.0, 1.0)
    imgs = (imgs - imagenet_mean) / imagenet_std

    return {
        "observation.state": state_t,
        "observation.environment_state": env_t,
        "observation.images.wrist": imgs,
        "action": batch["action"].to(device, non_blocking=True),
        "action_is_pad": batch["action_is_pad"].to(device, non_blocking=True),
    }


def build_v5_wrist_policy(chunk_size: int, image_hw: tuple[int, int], lr: float, lr_backbone: float, device: str):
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
            "observation.environment_state": PolicyFeature(type=FeatureType.ENV, shape=(ENV_STATE_V5_WRIST_DIM,)),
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

    for name, param in policy.named_parameters():
        if any(
            name.startswith(p)
            for p in ("model.backbone.conv1", "model.backbone.bn1", "model.backbone.layer1", "model.backbone.layer2")
        ):
            param.requires_grad = False
    return policy.to(device)


def evaluate_validation(
    policy, val_loader, stats: dict, device: str, imagenet_mean, imagenet_std, action_mode: str = "absolute"
) -> dict:
    import torch

    policy.eval()
    action_mean = np.asarray(stats["action"]["mean"], dtype=np.float32)
    action_std = np.asarray(stats["action"]["std"], dtype=np.float32)

    pred_norms, target_norms, pred_ticks_all, target_ticks_all, multi_flags = [], [], [], [], []
    with torch.no_grad():
        for batch in val_loader:
            gpu_obs = prepare_gpu_batch(batch, device, augment=False, imagenet_mean=imagenet_mean, imagenet_std=imagenet_std)
            infer_in = {
                "observation.state": gpu_obs["observation.state"],
                "observation.environment_state": gpu_obs["observation.environment_state"],
                "observation.images.wrist": gpu_obs["observation.images.wrist"],
            }
            pred_chunk_norm = policy.predict_action_chunk(infer_in).detach().cpu().numpy()
            pred_norms.append(pred_chunk_norm)
            target_norms.append(batch["action"].numpy())
            pred_raw = pred_chunk_norm * action_std + action_mean
            if action_mode == "delta":
                pred_raw = batch["state_raw_ticks"].numpy()[:, None, :] + pred_raw
            pred_ticks_all.append(pred_raw)
            target_ticks_all.append(batch["action_raw_ticks"].numpy())
            multi_flags.append(batch["is_multi"].numpy())

    pred_n = np.concatenate(pred_norms, axis=0)
    targ_n = np.concatenate(target_norms, axis=0)
    pred_t = np.concatenate(pred_ticks_all, axis=0)
    targ_t = np.concatenate(target_ticks_all, axis=0)
    is_multi = np.concatenate(multi_flags, axis=0).astype(bool)

    val_l1 = float(np.mean(np.abs(pred_n - targ_n)))
    err_deg = np.abs(pred_t - targ_t) * TICKS_TO_DEG
    step1_deg = float(np.mean(err_deg[:, 0, :]))
    overall_deg = float(np.mean(err_deg))
    multi_deg = float(np.mean(err_deg[is_multi])) if np.any(is_multi) else overall_deg
    multi_step1_deg = float(np.mean(err_deg[is_multi, 0, :])) if np.any(is_multi) else step1_deg
    return {
        "val_l1": val_l1,
        "val_overall_mae_deg": overall_deg,
        "val_multi_mae_deg": multi_deg,
        "val_step1_mae_deg": step1_deg,
        "val_multi_step1_mae_deg": multi_step1_deg,
    }


def save_checkpoint(policy, ckpt_dir: Path, stats: dict, meta: dict):
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(str(ckpt_dir))
    atomic_json(ckpt_dir / "normalization_stats.json", stats)
    atomic_json(ckpt_dir / "v5_wrist_meta.json", meta)


def main():
    parser = argparse.ArgumentParser(description="Train ACT v5 Wrist-Only Visual-Prompted Policy.")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets/teleop_act_v4_raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/teleop_act_v5_wrist_only")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=30)
    parser.add_argument("--pre-pad", type=int, default=2)
    parser.add_argument("--stride-multi", type=int, default=2)
    parser.add_argument("--stride-red", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--action-mode", choices=("absolute", "delta"), default="absolute")
    parser.add_argument("--approach-state-noise", type=float, default=0.0)
    parser.add_argument("--approach-state-dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    setup_offline_cache()
    import torch
    from torch.utils.data import DataLoader

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((args.dataset_dir / "manifest.json").read_text())
    image_hw = (int(manifest["image_size_hw"][0]), int(manifest["image_size_hw"][1]))  # (H, W)

    print(f"Loading raw dataset from {args.dataset_dir}...", flush=True)
    with open(args.dataset_dir / "train_episodes.pkl", "rb") as f:
        train_eps = pickle.load(f)
    with open(args.dataset_dir / "val_episodes.pkl", "rb") as f:
        val_eps = pickle.load(f)

    stats, first_seen_pose_med = compute_wrist_stats(
        train_eps, pre_pad=args.pre_pad, chunk_size=args.chunk_size, action_mode=args.action_mode
    )

    train_ds = WristOnlyACTDataset(
        train_eps,
        stats,
        chunk_size=args.chunk_size,
        pre_pad=args.pre_pad,
        stride_multi=args.stride_multi,
        stride_red=args.stride_red,
        is_val=False,
        action_mode=args.action_mode,
    )
    val_ds = WristOnlyACTDataset(
        val_eps,
        stats,
        chunk_size=args.chunk_size,
        pre_pad=args.pre_pad,
        is_val=True,
        action_mode=args.action_mode,
    )
    print(
        f"Wrist-Only ACT v5 ({args.action_mode}, state_noise={args.approach_state_noise}, state_drop={args.approach_state_dropout}): "
        f"train={len(train_eps)} eps ({len(train_ds)} samples/epoch), "
        f"val={len(val_eps)} eps ({len(val_ds)} samples), device={device}",
        flush=True,
    )
    print(f"Scan handover median pose (ticks): {[round(x, 1) for x in first_seen_pose_med]}", flush=True)

    policy = build_v5_wrist_policy(
        chunk_size=args.chunk_size,
        image_hw=image_hw,
        lr=args.lr,
        lr_backbone=args.lr_backbone,
        device=device,
    )

    backbone_params, other_params = [], []
    for name, p in policy.named_parameters():
        if not p.requires_grad:
            continue
        if "backbone" in name:
            backbone_params.append(p)
        else:
            other_params.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr},
            {"params": backbone_params, "lr": args.lr_backbone},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.1)

    imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    imagenet_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = args.output_dir / "checkpoints"
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    meta = {
        "version": "act_v5_wrist_only",
        "action_mode": args.action_mode,
        "approach_state_noise": args.approach_state_noise,
        "approach_state_dropout": args.approach_state_dropout,
        "env_state_dim": ENV_STATE_V5_WRIST_DIM,
        "chunk_size": args.chunk_size,
        "image_hw": list(image_hw),
        "color_agnostic_aug": True,
        "use_wrist_visual_prompt": True,
        "wrist_only": True,
        "pre_pad": args.pre_pad,
        "scan_handover_pose_ticks": [round(float(x), 1) for x in first_seen_pose_med],
        "dataset_dir": str(args.dataset_dir),
    }

    best_val_l1 = float("inf")
    history = []
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        train_ds.set_offset(epoch - 1)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)

        policy.train()
        losses, l1s, klds = [], [], []
        for batch in train_loader:
            gpu_batch = prepare_gpu_batch(
                batch,
                device,
                augment=True,
                imagenet_mean=imagenet_mean,
                imagenet_std=imagenet_std,
                approach_state_noise=args.approach_state_noise,
                approach_state_dropout=args.approach_state_dropout,
            )
            optimizer.zero_grad(set_to_none=True)
            loss, out_dict = policy.forward(gpu_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            optimizer.step()
            losses.append(float(loss.item()))
            if isinstance(out_dict, dict):
                if "l1_loss" in out_dict:
                    l1s.append(float(out_dict["l1_loss"]))
                if "kld_loss" in out_dict:
                    klds.append(float(out_dict["kld_loss"]))
        scheduler.step()

        val_metrics = evaluate_validation(
            policy, val_loader, stats, device, imagenet_mean, imagenet_std, action_mode=args.action_mode
        )
        ep_sec = time.time() - ep_t0
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "train_l1": float(np.mean(l1s)) if l1s else float(np.mean(losses)),
            "train_kld": float(np.mean(klds)) if klds else 0.0,
            **val_metrics,
            "epoch_sec": round(ep_sec, 1),
            "elapsed_sec": round(time.time() - t_start, 1),
        }
        history.append(row)

        is_best = val_metrics["val_l1"] < best_val_l1
        if is_best:
            best_val_l1 = val_metrics["val_l1"]
            save_checkpoint(policy, ckpt_root / "best", stats, {**meta, "best_epoch": epoch, "val_metrics": val_metrics})
        save_checkpoint(policy, ckpt_root / "latest", stats, {**meta, "epoch": epoch, "val_metrics": val_metrics})

        atomic_json(
            args.output_dir / "training_summary.json",
            {
                "updated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                "best_val_l1": best_val_l1,
                "meta": meta,
                "history": history,
            },
        )
        print(
            f"[Epoch {epoch:02d}/{args.epochs}] loss={row['train_loss']:.4f} (l1={row['train_l1']:.4f}, kld={row['train_kld']:.4f}) | "
            f"val_l1={row['val_l1']:.4f} MAE={row['val_overall_mae_deg']:.2f}deg multi_MAE={row['val_multi_mae_deg']:.2f}deg "
            f"step1={row['val_step1_mae_deg']:.2f}deg multi_step1={row['val_multi_step1_mae_deg']:.2f}deg "
            f"({ep_sec:.1f}s){' *BEST*' if is_best else ''}",
            flush=True,
        )

    print(f"DONE in {(time.time() - t_start)/60.0:.1f} min. Best val_l1={best_val_l1:.4f}", flush=True)


if __name__ == "__main__":
    main()
