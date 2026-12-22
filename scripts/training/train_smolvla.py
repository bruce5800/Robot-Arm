#!/usr/bin/env python3
"""Fine-tune pretrained lerobot/smolvla_base on our 110 raw dual-camera multi-object episodes.

Pure end-to-end Vision-Language-Action (VLA):
  - Raw RGB images from workspace + wrist cameras (NO YOLO, NO HSV rules, NO visual prompt overlays!)
  - Natural language task instructions (e.g. "Pick up the yellow cube and place it on the tray.")
  - Frozen SmolVLM2-500M backbone + trainable Flow Matching Action Expert on Apple Silicon MPS.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import shutil
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TICKS_TO_DEG = 360.0 / 4096.0

CANONICAL_PROMPTS = {
    "red_cube": "Pick up the red cube and place it on the tray.",
    "red_cylinder": "Pick up the red cylinder and place it on the tray.",
    "yellow_cube": "Pick up the yellow cube and place it on the tray.",
    "brown_cube": "Pick up the brown cube and place it on the tray.",
    "blue_cube": "Pick up the light blue cube and place it on the tray.",
    "blue_bar": "Pick up the long blue rectangular bar and place it on the tray.",
}

PROMPT_VARIANTS = {
    "red_cube": [
        "Pick up the red cube and place it on the tray.",
        "Grasp the small red cube and put it on the plate.",
        "Pick up the red block and drop it in the tray.",
    ],
    "red_cylinder": [
        "Pick up the red cylinder and place it on the tray.",
        "Grasp the round red cylinder and put it on the plate.",
        "Pick up the red circular block and drop it in the tray.",
    ],
    "yellow_cube": [
        "Pick up the yellow cube and place it on the tray.",
        "Grasp the small yellow block and put it on the plate.",
        "Pick up the yellow cube and drop it in the tray.",
    ],
    "brown_cube": [
        "Pick up the brown cube and place it on the tray.",
        "Grasp the dark brown cube and put it on the plate.",
        "Pick up the dark block and drop it in the tray.",
    ],
    "blue_cube": [
        "Pick up the light blue cube and place it on the tray.",
        "Grasp the large blue square block and put it on the plate.",
        "Pick up the blue cube and drop it in the tray.",
    ],
    "blue_bar": [
        "Pick up the long blue rectangular bar and place it on the tray.",
        "Grasp the blue bar and put it on the plate.",
        "Pick up the long light blue block and drop it in the tray.",
    ],
}


def setup_hf_cache(offline: bool = False):
    cache = ROOT / ".cache-act"
    os.environ["HF_HOME"] = str(cache / "huggingface")
    os.environ["HF_DATASETS_CACHE"] = str(cache / "datasets")
    os.environ["TORCH_HOME"] = str(cache / "torch")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"


def atomic_json(path: Path, value: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def compute_stats(episodes: list[dict]) -> dict:
    st = np.concatenate([ep["states_ticks"] for ep in episodes], axis=0)
    ac = np.concatenate([ep["actions_ticks"] for ep in episodes], axis=0)
    return {
        "state": {
            "mean": st.mean(axis=0).astype(np.float32).tolist(),
            "std": np.maximum(st.std(axis=0), 15.0).astype(np.float32).tolist(),
        },
        "action": {
            "mean": ac.mean(axis=0).astype(np.float32).tolist(),
            "std": np.maximum(ac.std(axis=0), 15.0).astype(np.float32).tolist(),
        },
    }


class SmolVLARawDataset:
    """In-RAM raw dual-camera dataset with pre-tokenized language prompts for SmolVLA."""

    def __init__(
        self,
        episodes: list[dict],
        stats: dict,
        tokenizer,
        max_lang_len: int,
        chunk_size: int,
        ws_key: str,
        wr_key: str,
        stride_multi: int = 2,
        stride_red: int = 4,
        is_val: bool = False,
    ):
        import torch

        self.episodes = episodes
        self.chunk_size = chunk_size
        self.ws_key = ws_key
        self.wr_key = wr_key
        self.is_val = is_val
        self.state_mean = np.asarray(stats["state"]["mean"], dtype=np.float32)
        self.state_std = np.asarray(stats["state"]["std"], dtype=np.float32)
        self.action_mean = np.asarray(stats["action"]["mean"], dtype=np.float32)
        self.action_std = np.asarray(stats["action"]["std"], dtype=np.float32)
        self._torch = torch

        # Pre-tokenize all prompt variants once for zero CPU overhead during training
        self.tok_cache: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        for lbl, variants in PROMPT_VARIANTS.items():
            lst = []
            for text in variants:
                enc = tokenizer(
                    text + "\n",
                    max_length=max_lang_len,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                lst.append((enc["input_ids"][0].long(), enc["attention_mask"][0].bool()))
            self.tok_cache[lbl] = lst

        self.index_map: list[tuple[int, int]] = []
        for ep_i, ep in enumerate(episodes):
            n = len(ep["states_ticks"])
            if is_val:
                st = 6  # fast validation (~450 diverse val samples)
            else:
                st = stride_multi if ep.get("source_group") == "multi_object" else stride_red
            for t in range(0, n, st):
                self.index_map.append((ep_i, t))

    def __len__(self) -> int:
        return len(self.index_map)

    @staticmethod
    def _decode_rgb_chw_u8(jpg_bytes: bytes) -> np.ndarray:
        bgr = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb.transpose(2, 0, 1))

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

        lbl = ep.get("target_label", "red_cube")
        variants = self.tok_cache.get(lbl, self.tok_cache["red_cube"])
        lang_ids, lang_mask = variants[0] if self.is_val else random.choice(variants)

        ws_u8 = self._decode_rgb_chw_u8(ep["workspace_jpegs"][t])
        wr_u8 = self._decode_rgb_chw_u8(ep["wrist_jpegs"][t])

        return {
            self.ws_key: torch.from_numpy(ws_u8),
            self.wr_key: torch.from_numpy(wr_u8),
            "observation.state": torch.from_numpy(state_norm),
            "observation.language.tokens": lang_ids,
            "observation.language.attention_mask": lang_mask,
            "action": torch.from_numpy(chunk_norm),
            "action_is_pad": torch.from_numpy(is_pad),
            "action_raw_ticks": torch.from_numpy(chunk_raw),
            "is_multi": 1 if ep.get("source_group") == "multi_object" else 0,
        }


def move_batch_to_device(batch: dict, device: str, ws_key: str, wr_key: str, augment: bool) -> dict:
    import torch

    out = {
        "observation.state": batch["observation.state"].to(device, non_blocking=True),
        "observation.language.tokens": batch["observation.language.tokens"].to(device, non_blocking=True),
        "observation.language.attention_mask": batch["observation.language.attention_mask"].to(device, non_blocking=True),
        "action": batch["action"].to(device, non_blocking=True),
        "action_is_pad": batch["action_is_pad"].to(device, non_blocking=True),
    }
    for k in (ws_key, wr_key):
        imgs = batch[k].to(device, dtype=torch.float32) / 255.0
        if augment:
            bright = 1.0 + random.uniform(-0.10, 0.10)
            contrast = 1.0 + random.uniform(-0.10, 0.10)
            mean_sp = imgs.mean(dim=(2, 3), keepdim=True)
            imgs = ((imgs - mean_sp) * contrast + mean_sp) * bright
            imgs = imgs.clamp(0.0, 1.0)
        out[k] = imgs
    return out


def evaluate_val(policy, val_loader, stats: dict, device: str, ws_key: str, wr_key: str, max_batches: int = 8) -> dict:
    import torch

    policy.eval()
    a_mean = np.asarray(stats["action"]["mean"], dtype=np.float32)
    a_std = np.asarray(stats["action"]["std"], dtype=np.float32)

    val_losses = []
    err_degs = []
    step1_degs = []
    with torch.no_grad():
        for b_i, batch in enumerate(val_loader):
            if b_i >= max_batches:
                break
            gpu_b = move_batch_to_device(batch, device, ws_key, wr_key, augment=False)
            loss, _ = policy.forward(gpu_b)
            val_losses.append(float(loss.item()))

            # Also measure real Flow-Matching denoising action-chunk MAE on first 3 val batches
            if b_i < 3:
                infer_in = {
                    ws_key: gpu_b[ws_key],
                    wr_key: gpu_b[wr_key],
                    "observation.state": gpu_b["observation.state"],
                    "observation.language.tokens": gpu_b["observation.language.tokens"],
                    "observation.language.attention_mask": gpu_b["observation.language.attention_mask"],
                }
                pred_norm = policy.predict_action_chunk(infer_in).detach().cpu().numpy()
                pred_ticks = pred_norm * a_std + a_mean
                targ_ticks = batch["action_raw_ticks"].numpy()
                err = np.abs(pred_ticks - targ_ticks) * TICKS_TO_DEG
                err_degs.append(float(np.mean(err)))
                step1_degs.append(float(np.mean(err[:, 0, :])))

    return {
        "val_loss": float(np.mean(val_losses)) if val_losses else 0.0,
        "val_mae_deg": float(np.mean(err_degs)) if err_degs else 0.0,
        "val_step1_deg": float(np.mean(step1_degs)) if step1_degs else 0.0,
    }


def save_checkpoint(policy, ckpt_dir: Path, stats: dict, meta: dict):
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(str(ckpt_dir))
    atomic_json(ckpt_dir / "normalization_stats.json", stats)
    atomic_json(ckpt_dir / "smolvla_meta.json", meta)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune SmolVLA on 110 raw dual-camera episodes.")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets/teleop_act_v4_raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/smolvla_multi_object")
    parser.add_argument("--pretrained", type=str, default="lerobot/smolvla_base")
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    setup_hf_cache(offline=True)
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading pretrained SmolVLA: {args.pretrained} -> device={device}", flush=True)
    policy = SmolVLAPolicy.from_pretrained(args.pretrained).to(device)
    policy.config.empty_cameras = max(1, int(getattr(policy.config, "empty_cameras", 0)))

    # Ensure only the Flow Matching Action Expert trains (fast, stable, preserves SmolVLM2 vision-language)
    img_keys = list(policy.config.image_features.keys())
    if len(img_keys) < 2:
        raise RuntimeError(f"Expected >=2 image features in SmolVLA config, got {img_keys}")
    ws_key, wr_key = img_keys[0], img_keys[1]
    chunk_size = int(policy.config.chunk_size)
    max_lang_len = int(policy.config.tokenizer_max_length)
    print(
        f"SmolVLA ready: cameras=({ws_key}, {wr_key}), chunk_size={chunk_size}, "
        f"trainable={sum(p.numel() for p in policy.parameters() if p.requires_grad)/1e6:.1f}M / "
        f"{sum(p.numel() for p in policy.parameters())/1e6:.1f}M",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(policy.config.vlm_model_name)

    with open(args.dataset_dir / "train_episodes.pkl", "rb") as f:
        train_eps = pickle.load(f)
    with open(args.dataset_dir / "val_episodes.pkl", "rb") as f:
        val_eps = pickle.load(f)

    stats = compute_stats(train_eps)
    train_ds = SmolVLARawDataset(
        train_eps, stats, tokenizer, max_lang_len, chunk_size, ws_key, wr_key, is_val=False
    )
    val_ds = SmolVLARawDataset(
        val_eps, stats, tokenizer, max_lang_len, chunk_size, ws_key, wr_key, is_val=True
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"Dataset ready: train_samples={len(train_ds)}, val_samples={len(val_ds)}", flush=True)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4)
    warmup_steps = min(100, max(10, args.max_steps // 12))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, args.max_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = args.output_dir / "checkpoints"
    meta = {
        "version": "smolvla_multi_object",
        "pretrained": args.pretrained,
        "vlm_model_name": policy.config.vlm_model_name,
        "ws_key": ws_key,
        "wr_key": wr_key,
        "chunk_size": chunk_size,
        "max_lang_len": max_lang_len,
        "canonical_prompts": CANONICAL_PROMPTS,
        "median_start_home_ticks": [2121, 2184, 1980, 2116, 2033, 2022],
    }

    best_val_loss = float("inf")
    history = []
    t_start = time.time()
    step = 0
    accum_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    policy.train()

    data_iter = iter(train_loader)
    while step < args.max_steps:
        step_t0 = time.time()
        loss_sum = 0.0
        for _ in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)
            gpu_b = move_batch_to_device(batch, device, ws_key, wr_key, augment=True)
            loss, _ = policy.forward(gpu_b)
            (loss / args.grad_accum).backward()
            loss_sum += float(loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(trainable_params, 10.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        accum_loss = loss_sum if accum_loss == 0.0 else (0.9 * accum_loss + 0.1 * loss_sum)

        if step == 1 or step % 25 == 0:
            sec_per_step = (time.time() - t_start) / step
            eta_min = (args.max_steps - step) * sec_per_step / 60.0
            print(
                f"[Step {step:04d}/{args.max_steps}] train_loss={loss_sum:.4f} (ema={accum_loss:.4f}) "
                f"lr={scheduler.get_last_lr()[0]:.2e} ({time.time()-step_t0:.2f}s/step, ETA {eta_min:.1f}m)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.max_steps:
            val_m = evaluate_val(policy, val_loader, stats, device, ws_key, wr_key)
            row = {
                "step": step,
                "train_loss_ema": round(accum_loss, 5),
                **{k: round(v, 4) for k, v in val_m.items()},
                "elapsed_min": round((time.time() - t_start) / 60.0, 2),
            }
            history.append(row)
            is_best = val_m["val_loss"] < best_val_loss
            if is_best:
                best_val_loss = val_m["val_loss"]
                save_checkpoint(policy, ckpt_root / "best", stats, {**meta, "best_step": step, "val_metrics": val_m})
            save_checkpoint(policy, ckpt_root / "latest", stats, {**meta, "step": step, "val_metrics": val_m})
            atomic_json(
                args.output_dir / "training_summary.json",
                {
                    "updated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                    "best_val_loss": best_val_loss,
                    "meta": meta,
                    "history": history,
                },
            )
            print(
                f"  >>> EVAL Step {step:04d}: val_loss={val_m['val_loss']:.4f} | "
                f"MAE={val_m['val_mae_deg']:.2f}deg | step1={val_m['val_step1_deg']:.2f}deg"
                f"{' *BEST*' if is_best else ''}",
                flush=True,
            )
            policy.train()

    print(f"DONE in {(time.time() - t_start)/60.0:.1f} min. Best val_loss={best_val_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
