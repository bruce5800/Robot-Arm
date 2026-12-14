#!/usr/bin/env python3
"""Shared 24-dim sub-pixel red-cube visual coordinates + causal joint velocity features for ACT v3."""
from __future__ import annotations

import cv2
import numpy as np

ENV_STATE_DIM = 24


def detect_red_cube_blob(bgr_320x240: np.ndarray, is_workspace: bool) -> tuple[list[float], tuple[float, float] | None]:
    """Extract normalized [cx, cy, bw, bh, linear_size, visible] of red block from 320x240 BGR image."""
    h, w = bgr_320x240.shape[:2]
    b = bgr_320x240[:, :, 0].astype(np.int16)
    g = bgr_320x240[:, :, 1].astype(np.int16)
    r = bgr_320x240[:, :, 2].astype(np.int16)
    mask = ((r - np.maximum(g, b) > 42) & (r > 90)).astype(np.uint8)
    if is_workspace:
        # Mask out fixed C-clamp red pads on black robot base (top-center-left)
        mask[: int(0.31 * h), int(0.28 * w) : int(0.50 * w)] = 0

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = 6 if is_workspace else 12
    best_i, best_area = -1, 0
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= min_area and area > best_area:
            best_area = area
            best_i = i

    if best_i < 0:
        return [0.5, 0.5, 0.0, 0.0, 0.0, 0.0], None

    cx, cy = float(centroids[best_i][0]), float(centroids[best_i][1])
    bw = float(stats[best_i, cv2.CC_STAT_WIDTH]) / float(w)
    bh = float(stats[best_i, cv2.CC_STAT_HEIGHT]) / float(h)
    lin_size = float(np.sqrt(best_area / float(w * h)))
    nx, ny = cx / float(w), cy / float(h)
    return [nx, ny, bw, bh, lin_size, 1.0], (nx, ny)


def build_env_state_vector(
    ws_bgr_320x240: np.ndarray,
    wr_bgr_320x240: np.ndarray,
    cur_state_ticks: np.ndarray,
    prev5_state_ticks: np.ndarray,
    prev15_state_ticks: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Build 24-dim float32 raw environment_state vector + debug centroids."""
    ws_feat, ws_pt = detect_red_cube_blob(ws_bgr_320x240, is_workspace=True)
    wr_feat, wr_pt = detect_red_cube_blob(wr_bgr_320x240, is_workspace=False)

    dq_short = ((cur_state_ticks - prev5_state_ticks) / 200.0).tolist()
    dq_med = ((cur_state_ticks - prev15_state_ticks) / 400.0).tolist()

    vec = np.asarray(ws_feat + wr_feat + dq_short + dq_med, dtype=np.float32)
    return vec, {"workspace_xy": ws_pt, "wrist_xy": wr_pt}
