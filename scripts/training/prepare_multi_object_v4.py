#!/usr/bin/env python3
"""Prepare unified 110-episode Visual-Prompted Multi-Object ACT v4 dataset (50 red + 60 multi-object)."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from multi_object_tracker import (
    ENV_STATE_V4_DIM,
    TargetObjectTracker,
    detect_objects,
)

TARGET_W, TARGET_H = 320, 240
MAX_TRAILING_IDLE_FRAMES = 20
MAX_MID_PAUSE_FRAMES = 3


def trim_and_compress_rows(rows: list[dict]) -> list[dict]:
    """Trim >1s trailing idle at Home and compress mid-episode human hesitation pauses to <=3 frames."""
    if len(rows) <= 50:
        return rows
    # 1) Trim excessive trailing idle
    end_s = rows[-1]["observation_state_ticks"]
    idle_tail = 0
    for r in reversed(rows):
        if max(abs(a - b) for a, b in zip(r["observation_state_ticks"], end_s)) <= 10:
            idle_tail += 1
        else:
            break
    if idle_tail > MAX_TRAILING_IDLE_FRAMES:
        rows = rows[: -(idle_tail - MAX_TRAILING_IDLE_FRAMES)]

    # 2) Compress mid-episode pauses while protecting final 20 frames (Home settle)
    n = len(rows)
    keep = [rows[0]]
    run_still = 0
    for i in range(1, n):
        if i >= n - 20:
            keep.append(rows[i])
            continue
        prev = rows[i - 1]
        cur = rows[i]
        ds = max(abs(a - b) for a, b in zip(cur["observation_state_ticks"], prev["observation_state_ticks"]))
        da = max(abs(a - b) for a, b in zip(cur["action_goal_ticks"], prev["action_goal_ticks"]))
        if ds <= 5 and da <= 5:
            run_still += 1
        else:
            run_still = 0
        if run_still <= MAX_MID_PAUSE_FRAMES:
            keep.append(cur)
    return keep


def encode_jpg(bgr: np.ndarray, quality: int = 95) -> bytes:
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return enc.tobytes()


def load_resized_bgr(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read {path}")
    return cv2.resize(bgr, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)


def process_episode(ep_dir: Path, is_multi_object: bool) -> dict:
    meta = json.loads((ep_dir / "metadata.json").read_text())
    rows = [json.loads(line) for line in (ep_dir / "frames.jsonl").read_text().splitlines() if line.strip()]
    rows = trim_and_compress_rows(rows)

    states = np.asarray([r["observation_state_ticks"] for r in rows], dtype=np.float32)
    actions = np.asarray([r["action_goal_ticks"] for r in rows], dtype=np.float32)

    ws0 = load_resized_bgr(ep_dir / "images/workspace" / f"{rows[0]['frame_index']:06d}.jpg")
    tgt = meta.get("target_object")
    if is_multi_object and tgt is not None:
        tracker = TargetObjectTracker(
            target_color=tgt["color"],
            init_ws_xy=tuple(tgt["init_ws_xy"]),
            init_lin_size=float(tgt.get("init_lin_size", 0.08)),
            init_aspect=float(tgt.get("init_aspect", 1.2)),
            target_label=tgt.get("label", "unknown"),
        )
        label = tgt.get("label", "unknown")
        color = tgt["color"]
    else:
        reds = detect_objects(ws0, is_workspace=True, color_filter="red")
        if not reds:
            # Fallback to largest red blob in full frame
            tracker = TargetObjectTracker("red", (0.55, 0.45), 0.065, 1.15, "red_cube")
        else:
            tracker = TargetObjectTracker.from_selected_object(reds[0])
        label = "red_cube"
        color = "red"

    n = len(rows)
    env_arr = np.empty((n, ENV_STATE_V4_DIM), dtype=np.float32)
    ws_prompted_jpegs: list[bytes] = []
    wr_jpegs: list[bytes] = []
    ws_vis_frames = 0
    wr_vis_frames = 0

    for t, r in enumerate(rows):
        fi = r["frame_index"]
        ws_bgr = ws0 if t == 0 else load_resized_bgr(ep_dir / "images/workspace" / f"{fi:06d}.jpg")
        wr_bgr = load_resized_bgr(ep_dir / "images/wrist" / f"{fi:06d}.jpg")
        s_cur = states[t]
        s_p5 = states[max(0, t - 5)]
        s_p15 = states[max(0, t - 15)]
        env_vec, prompted_ws, dbg = tracker.update_and_build_features(ws_bgr, wr_bgr, s_cur, s_p5, s_p15)
        env_arr[t] = env_vec
        # Store raw un-prompted 320x240 JPEGs so training can apply Color-Agnostic Hue augmentation BEFORE drawing Visual Prompts
        ws_prompted_jpegs.append(encode_jpg(ws_bgr))
        wr_jpegs.append(encode_jpg(wr_bgr))
        ws_vis_frames += int(dbg["ws_visible"])
        wr_vis_frames += int(dbg["wrist_xy"] is not None)

    return {
        "episode_id": ep_dir.name,
        "source_group": "multi_object" if is_multi_object else "red_single",
        "target_label": label,
        "target_color": color,
        "states_ticks": states,
        "actions_ticks": actions,
        "env_features_raw": env_arr,
        "workspace_jpegs": ws_prompted_jpegs,
        "wrist_jpegs": wr_jpegs,
        "ws_vis_ratio": round(ws_vis_frames / float(n), 3),
        "wr_vis_ratio": round(wr_vis_frames / float(n), 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--red-dir", type=Path, default=ROOT / "data/teleop_demonstrations")
    parser.add_argument("--multi-dir", type=Path, default=ROOT / "data/teleop_multi_object")
    parser.add_argument("--robot-config", type=Path, default=ROOT / "configs/robot.teleop.local.json")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/teleop_act_v4_raw")
    args = parser.parse_args()

    robot_cfg = json.loads(args.robot_config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)

    red_eps = [ep for ep in sorted(args.red_dir.glob("*.episode")) if json.loads((ep / "metadata.json").read_text()).get("success")]
    multi_eps = [ep for ep in sorted(args.multi_dir.glob("*.episode")) if json.loads((ep / "metadata.json").read_text()).get("success")]
    print(f"Found {len(red_eps)} single-red episodes + {len(multi_eps)} multi-object episodes", flush=True)

    train_records, val_records = [], []

    # Process 50 single-red episodes (hold out 4 evenly spaced for validation)
    val_red_indices = {9, 21, 33, 45}
    for i, ep in enumerate(red_eps):
        rec = process_episode(ep, is_multi_object=False)
        if i in val_red_indices:
            val_records.append(rec)
        else:
            train_records.append(rec)

    # Process 60 multi-object episodes (hold out 1 per target_label for validation -> 6 val eps)
    seen_val_labels: set[str] = set()
    # Pick validation from middle/late episodes so each label has one held-out test
    multi_processed = [process_episode(ep, is_multi_object=True) for ep in multi_eps]
    for rec in reversed(multi_processed):
        lbl = rec["target_label"]
        if lbl not in seen_val_labels:
            seen_val_labels.add(lbl)
            val_records.append(rec)
        else:
            train_records.append(rec)

    # Compute train-only normalization stats
    cat_states = np.concatenate([r["states_ticks"] for r in train_records], axis=0)
    cat_actions = np.concatenate([r["actions_ticks"] for r in train_records], axis=0)
    cat_env = np.concatenate([r["env_features_raw"] for r in train_records], axis=0)
    start_states = np.stack([r["states_ticks"][0] for r in train_records], axis=0)
    median_home_ticks = np.median(start_states, axis=0).round().astype(int).tolist()

    stats = {
        "unit": "student_encoder_ticks",
        "state": {
            "mean": cat_states.mean(axis=0).astype(np.float32).tolist(),
            "std": np.maximum(cat_states.std(axis=0), 15.0).astype(np.float32).tolist(),
        },
        "action": {
            "mean": cat_actions.mean(axis=0).astype(np.float32).tolist(),
            "std": np.maximum(cat_actions.std(axis=0), 15.0).astype(np.float32).tolist(),
        },
        "env_state": {
            "mean": cat_env.mean(axis=0).astype(np.float32).tolist(),
            "std": np.maximum(cat_env.std(axis=0), 0.05).astype(np.float32).tolist(),
        },
    }

    # Save 2 sample visual-prompted frames for quick sanity inspection
    sample_dir = args.output / "sample_visual_prompts"
    sample_dir.mkdir(exist_ok=True)
    for rec in val_records:
        if rec["source_group"] == "multi_object":
            (sample_dir / f"{rec['target_label']}_f0.jpg").write_bytes(rec["workspace_jpegs"][0])

    manifest = {
        "schema_version": 3,
        "kind": "teleop_multi_object_visual_prompt_act_v4",
        "use_visual_env_state": True,
        "use_visual_prompt": True,
        "env_state_dim": ENV_STATE_V4_DIM,
        "fps": 20.0,
        "image_size_hw": [TARGET_H, TARGET_W],
        "cameras": ["workspace", "wrist"],
        "total_episodes": len(train_records) + len(val_records),
        "train_episodes": len(train_records),
        "val_episodes": len(val_records),
        "train_frames": int(cat_states.shape[0]),
        "val_frames": int(sum(len(r["states_ticks"]) for r in val_records)),
        "median_start_home_ticks": median_home_ticks,
        "configured_home_ticks": robot_cfg.get("home_student_ticks", median_home_ticks),
        "normalization": stats,
        "robot_config": robot_cfg,
        "val_summary": [
            {"id": r["episode_id"], "group": r["source_group"], "label": r["target_label"],
             "frames": len(r["states_ticks"]), "ws_vis": r["ws_vis_ratio"], "wr_vis": r["wr_vis_ratio"]}
            for r in val_records
        ],
    }

    with open(args.output / "train_episodes.pkl", "wb") as fp:
        pickle.dump(train_records, fp, protocol=pickle.HIGHEST_PROTOCOL)
    with open(args.output / "val_episodes.pkl", "wb") as fp:
        pickle.dump(val_records, fp, protocol=pickle.HIGHEST_PROTOCOL)
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("robot_config", "normalization")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
