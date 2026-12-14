#!/usr/bin/env python3
"""Prepare 50 leader-follower teleop episodes into a fast RAM-ready 320x240 ACT dataset."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CAMERAS = ("workspace", "wrist")
TARGET_W, TARGET_H = 320, 240
MAX_TRAILING_IDLE_FRAMES = 20  # Trim >1.0s trailing idle hover at end of episode


def trim_trailing_idle(rows: list[dict], max_keep: int = MAX_TRAILING_IDLE_FRAMES) -> list[dict]:
    if len(rows) <= max_keep + 30:
        return rows
    end_state = rows[-1]["observation_state_ticks"]
    idle_count = 0
    for r in reversed(rows):
        if max(abs(a - b) for a, b in zip(r["observation_state_ticks"], end_state)) <= 10:
            idle_count += 1
        else:
            break
    if idle_count > max_keep:
        cut = idle_count - max_keep
        return rows[:-cut]
    return rows


def resize_jpeg(jpg_path: Path) -> bytes:
    raw = np.frombuffer(jpg_path.read_bytes(), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to decode image: {jpg_path}")
    resized = cv2.resize(bgr, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError(f"Failed to encode image: {jpg_path}")
    return enc.tobytes()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "data/teleop_demonstrations")
    parser.add_argument("--robot-config", type=Path, default=ROOT / "configs/robot.teleop.local.json")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/teleop_act_v1")
    args = parser.parse_args()

    ep_dirs = sorted(args.source.glob("*.episode"))
    valid_eps = []
    for ep in ep_dirs:
        meta = json.loads((ep / "metadata.json").read_text())
        if meta.get("record_kind") == "leader_follower_teleop" and meta.get("success") and meta.get("training_eligible"):
            valid_eps.append((ep, meta))

    if len(valid_eps) < 10:
        raise RuntimeError(f"Expected at least 10 valid episodes, found {len(valid_eps)}")

    robot_cfg = json.loads(args.robot_config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)

    # Stratified 90/10 train/val split across recording session (every 10th episode is validation)
    train_episodes = []
    val_episodes = []
    all_train_states = []
    all_train_actions = []
    start_states = []

    raw_total_frames = 0
    trimmed_total_frames = 0

    for ep_idx, (ep, meta) in enumerate(valid_eps):
        rows = [json.loads(line) for line in (ep / "frames.jsonl").read_text().splitlines() if line.strip()]
        raw_total_frames += len(rows)
        rows = trim_trailing_idle(rows)
        trimmed_total_frames += len(rows)

        states = np.asarray([r["observation_state_ticks"] for r in rows], dtype=np.float32)
        actions = np.asarray([r["action_goal_ticks"] for r in rows], dtype=np.float32)
        if not (np.all(states >= 0) and np.all(states <= 4095) and np.all(actions >= 0) and np.all(actions <= 4095)):
            raise RuntimeError(f"Out-of-bounds ticks in {ep.name}")

        start_states.append(states[0])
        ws_jpegs = [resize_jpeg(ep / "images" / "workspace" / f"{r['frame_index']:06d}.jpg") for r in rows]
        wr_jpegs = [resize_jpeg(ep / "images" / "wrist" / f"{r['frame_index']:06d}.jpg") for r in rows]

        record = {
            "episode_id": ep.name,
            "states_ticks": states,
            "actions_ticks": actions,
            "workspace_jpegs": ws_jpegs,
            "wrist_jpegs": wr_jpegs,
        }
        is_val = (ep_idx % 10 == 9)
        if is_val:
            val_episodes.append(record)
        else:
            train_episodes.append(record)
            all_train_states.append(states)
            all_train_actions.append(actions)

    cat_states = np.concatenate(all_train_states, axis=0)
    cat_actions = np.concatenate(all_train_actions, axis=0)

    # Compute train-only normalization in ticks, with a 15-tick (~1.3 deg) std floor
    state_mean = cat_states.mean(axis=0).astype(np.float32)
    state_std = np.maximum(cat_states.std(axis=0), 15.0).astype(np.float32)
    action_mean = cat_actions.mean(axis=0).astype(np.float32)
    action_std = np.maximum(cat_actions.std(axis=0), 15.0).astype(np.float32)

    median_home_ticks = np.median(np.stack(start_states, axis=0), axis=0).round().astype(int).tolist()

    stats = {
        "unit": "student_encoder_ticks",
        "state": {"mean": state_mean.tolist(), "std": state_std.tolist(),
                  "min": cat_states.min(axis=0).tolist(), "max": cat_states.max(axis=0).tolist()},
        "action": {"mean": action_mean.tolist(), "std": action_std.tolist(),
                   "min": cat_actions.min(axis=0).tolist(), "max": cat_actions.max(axis=0).tolist()},
    }

    manifest = {
        "schema_version": 1,
        "kind": "teleop_leader_follower_act_dataset",
        "fps": 20.0,
        "image_size_hw": [TARGET_H, TARGET_W],
        "cameras": list(CAMERAS),
        "total_episodes": len(valid_eps),
        "train_episodes": len(train_episodes),
        "val_episodes": len(val_episodes),
        "raw_total_frames": raw_total_frames,
        "trimmed_total_frames": trimmed_total_frames,
        "train_frames": int(cat_states.shape[0]),
        "val_frames": int(sum(len(e["states_ticks"]) for e in val_episodes)),
        "median_start_home_ticks": median_home_ticks,
        "configured_home_ticks": robot_cfg.get("home_student_ticks", median_home_ticks),
        "normalization": stats,
        "robot_config": robot_cfg,
        "train_episode_ids": [e["episode_id"] for e in train_episodes],
        "val_episode_ids": [e["episode_id"] for e in val_episodes],
    }

    with open(args.output / "train_episodes.pkl", "wb") as fp:
        pickle.dump(train_episodes, fp, protocol=pickle.HIGHEST_PROTOCOL)
    with open(args.output / "val_episodes.pkl", "wb") as fp:
        pickle.dump(val_episodes, fp, protocol=pickle.HIGHEST_PROTOCOL)
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    print(json.dumps({k: v for k, v in manifest.items() if k not in ("train_episode_ids", "val_episode_ids", "robot_config")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
