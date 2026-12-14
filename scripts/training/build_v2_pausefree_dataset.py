#!/usr/bin/env python3
"""Build datasets/teleop_act_v2 from teleop_act_v1 by compressing mid-episode human hesitation pauses."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def compress_episode_pauses(ep: dict, max_mid_still: int = 3, end_protect_frames: int = 20) -> tuple[dict, int]:
    s = ep["states_ticks"]
    a = ep["actions_ticks"]
    n = len(s)
    keep = [0]
    run_still = 0
    trimmed = 0
    for t in range(1, n):
        if t >= n - end_protect_frames:
            keep.append(t)
            continue
        ds = float(np.max(np.abs(s[t] - s[t - 1])))
        da = float(np.max(np.abs(a[t] - a[t - 1])))
        if ds <= 5.0 and da <= 5.0:
            run_still += 1
        else:
            run_still = 0
        if run_still <= max_mid_still:
            keep.append(t)
        else:
            trimmed += 1

    idx = np.asarray(keep, dtype=np.int64)
    new_ep = {
        "episode_id": ep["episode_id"],
        "states_ticks": s[idx],
        "actions_ticks": a[idx],
        "workspace_jpegs": [ep["workspace_jpegs"][i] for i in keep],
        "wrist_jpegs": [ep["wrist_jpegs"][i] for i in keep],
    }
    return new_ep, trimmed


def main():
    src = ROOT / "datasets/teleop_act_v1"
    dst = ROOT / "datasets/teleop_act_v2"
    dst.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((src / "manifest.json").read_text())
    with open(src / "train_episodes.pkl", "rb") as fp:
        train_eps = pickle.load(fp)
    with open(src / "val_episodes.pkl", "rb") as fp:
        val_eps = pickle.load(fp)

    new_train, trimmed_train = [], 0
    for ep in train_eps:
        nep, tr = compress_episode_pauses(ep)
        new_train.append(nep)
        trimmed_train += tr

    new_val, trimmed_val = [], 0
    for ep in val_eps:
        nep, tr = compress_episode_pauses(ep)
        new_val.append(nep)
        trimmed_val += tr

    # Keep identical normalization statistics so resumed v1 weights map 1-to-1 seamlessly
    new_manifest = dict(
        manifest,
        kind="teleop_leader_follower_act_dataset_v2_pausefree",
        train_frames=int(sum(len(e["states_ticks"]) for e in new_train)),
        val_frames=int(sum(len(e["states_ticks"]) for e in new_val)),
        trimmed_mid_pause_train_frames=trimmed_train,
        trimmed_mid_pause_val_frames=trimmed_val,
    )

    with open(dst / "train_episodes.pkl", "wb") as fp:
        pickle.dump(new_train, fp, protocol=pickle.HIGHEST_PROTOCOL)
    with open(dst / "val_episodes.pkl", "wb") as fp:
        pickle.dump(new_val, fp, protocol=pickle.HIGHEST_PROTOCOL)
    (dst / "manifest.json").write_text(json.dumps(new_manifest, ensure_ascii=False, indent=2) + "\n")
    print(
        f"Built v2 dataset: train={new_manifest['train_frames']} (trimmed {trimmed_train}), "
        f"val={new_manifest['val_frames']} (trimmed {trimmed_val})"
    )


if __name__ == "__main__":
    main()
