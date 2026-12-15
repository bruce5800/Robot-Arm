#!/usr/bin/env python3
"""Extract 180 diverse 640x480 frames (workspace + wrist) from recorded episodes and pre-label 7 YOLO classes.

Classes:
  0: red_cube
  1: red_cylinder
  2: yellow_cube
  3: brown_cube
  4: blue_cube
  5: blue_bar
  6: tray
"""
from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from multi_object_tracker import detect_objects, detect_tray_in_workspace, detect_tray_in_wrist

YOLO_CLASSES = [
    "red_cube",
    "red_cylinder",
    "yellow_cube",
    "brown_cube",
    "blue_cube",
    "blue_bar",
    "tray",
]
CLS_TO_ID = {name: i for i, name in enumerate(YOLO_CLASSES)}


def prelabel_frame(bgr: np.ndarray, is_workspace: bool) -> list[tuple[int, float, float, float, float]]:
    """Generate clean initial YOLO boxes: detect tray first, mask tray interior before detecting blocks."""
    h, w = bgr.shape[:2]
    boxes: list[tuple[int, float, float, float, float]] = []

    bgr_320 = cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_AREA)
    tray = detect_tray_in_workspace(bgr_320) if is_workspace else detect_tray_in_wrist(bgr_320)

    clean_bgr = bgr.copy()
    if tray is not None:
        tx, ty, tbw, tbh = tray["bbox_px"]
        sx, sy = w / 320.0, h / 240.0
        x1 = max(0, int(tx * sx))
        y1 = max(0, int(ty * sy))
        x2 = min(w, int((tx + tbw) * sx))
        y2 = min(h, int((ty + tbh) * sy))
        if x2 > x1 + 10 and y2 > y1 + 10:
            cx = ((x1 + x2) * 0.5) / float(w)
            cy = ((y1 + y2) * 0.5) / float(h)
            bw = (x2 - x1) / float(w)
            bh = (y2 - y1) / float(h)
            boxes.append((CLS_TO_ID["tray"], cx, cy, bw, bh))
            # Mask out tray interior so cyan floral patterns don't spawn fake blue_bar pre-labels!
            if is_workspace:
                clean_bgr[y1:y2, x1:x2] = (180, 175, 170)

    objs = detect_objects(clean_bgr, is_workspace=is_workspace, mask_fixed_plate=False)
    for o in objs:
        lbl = o["label"]
        if lbl not in CLS_TO_ID:
            continue
        x, y, bw_px, bh_px = o["bbox_px"]
        # In wrist view, skip small cyan/blue detections that lie strictly inside the tray box
        if not is_workspace and tray is not None and lbl in ("blue_cube", "blue_bar"):
            tx, ty, tbw, tbh = tray["bbox_px"]
            sx, sy = w / 320.0, h / 240.0
            if (x + bw_px * 0.5) >= tx * sx and (x + bw_px * 0.5) <= (tx + tbw) * sx and (y + bh_px * 0.5) >= ty * sy and (y + bh_px * 0.5) <= (ty + tbh) * sy:
                continue
        cx = (x + bw_px * 0.5) / float(w)
        cy = (y + bh_px * 0.5) / float(h)
        bw = bw_px / float(w)
        bh = bh_px / float(h)
        boxes.append((CLS_TO_ID[lbl], cx, cy, bw, bh))
    return boxes


def main():
    random.seed(42)
    out_root = ROOT / "datasets" / "yolo_tabletop"
    if out_root.exists():
        shutil.rmtree(out_root)
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    multi_dir = ROOT / "data" / "teleop_multi_object"
    eps = sorted([p for p in multi_dir.glob("*.episode") if p.is_dir()])
    if not eps:
        raise RuntimeError(f"No episodes found in {multi_dir}")

    # Collect ~180 diverse frames across all 60 cluttered multi-object episodes:
    # - 1 workspace frame per episode (t=0, all 6 blocks + tray cleanly visible) = 60
    # - 1 mid-episode workspace frame from every 2nd episode = 30
    # - 1 wrist approach frame per episode (t ~ 25% of episode, looking at blocks) = 60
    # - 1 wrist over-tray frame from every 2nd episode (t ~ 72% of episode, tray visible) = 30
    samples: list[tuple[Path, bool, str]] = []
    for idx, ep in enumerate(eps):
        ws_imgs = sorted((ep / "images" / "workspace").glob("*.jpg"))
        wr_imgs = sorted((ep / "images" / "wrist").glob("*.jpg"))
        n = min(len(ws_imgs), len(wr_imgs))
        if n < 20:
            continue
        samples.append((ws_imgs[0], True, f"ep{idx:02d}_ws_start"))
        if idx % 2 == 0:
            t_mid = min(n - 1, int(n * 0.35))
            samples.append((ws_imgs[t_mid], True, f"ep{idx:02d}_ws_mid"))
        t_app = min(n - 1, int(n * 0.28))
        samples.append((wr_imgs[t_app], False, f"ep{idx:02d}_wr_app"))
        if idx % 2 == 1:
            t_tray = min(n - 1, int(n * 0.72))
            samples.append((wr_imgs[t_tray], False, f"ep{idx:02d}_wr_tray"))

    random.shuffle(samples)
    n_val = max(20, int(round(len(samples) * 0.15)))
    total_boxes = 0
    for i, (img_path, is_ws, stem) in enumerate(samples):
        split = "val" if i < n_val else "train"
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        boxes = prelabel_frame(bgr, is_workspace=is_ws)
        total_boxes += len(boxes)

        dst_img = out_root / "images" / split / f"{stem}.jpg"
        dst_lbl = out_root / "labels" / split / f"{stem}.txt"
        shutil.copy2(img_path, dst_img)
        lines = [f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cid, cx, cy, bw, bh in boxes]
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""))

    yaml_text = (
        f"path: {out_root.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(YOLO_CLASSES))
    )
    (out_root / "data.yaml").write_text(yaml_text)
    print(f"Prepared {len(samples)} frames ({len(samples)-n_val} train / {n_val} val), {total_boxes} pre-labeled boxes -> {out_root}")


if __name__ == "__main__":
    main()
