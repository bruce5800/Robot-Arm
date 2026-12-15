#!/usr/bin/env python3
"""Multi-object color+shape detector, stateful target tracker, and Visual Prompt builder for ACT v4.

Supports 6 object types on the light-blue blanket:
- red_cube, red_cylinder (color='red')
- yellow_cube (color='yellow')
- brown_cube (color='dark')
- blue_cube (3x3cm), blue_bar (2x5cm) (color='cyan')
"""
from __future__ import annotations

from pathlib import Path
import threading

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_YOLO_WEIGHTS = ROOT / "runs" / "yolo_tabletop" / "weights" / "best.pt"
ENV_STATE_V4_DIM = 26

_YOLO_LOCK = threading.Lock()
_YOLO_MODEL = None
_YOLO_TRIED = False
_YOLO_DEVICE = "cpu"


def _get_yolo_model():
    global _YOLO_MODEL, _YOLO_TRIED, _YOLO_DEVICE
    if _YOLO_TRIED:
        return _YOLO_MODEL
    with _YOLO_LOCK:
        if _YOLO_TRIED:
            return _YOLO_MODEL
        _YOLO_TRIED = True
        if not DEFAULT_YOLO_WEIGHTS.exists():
            return None
        try:
            import torch
            from ultralytics import YOLO

            _YOLO_DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
            _YOLO_MODEL = YOLO(str(DEFAULT_YOLO_WEIGHTS))
            return _YOLO_MODEL
        except Exception:
            _YOLO_MODEL = None
            return None


def get_detector_backend_name() -> str:
    return f"YOLO11n ({_YOLO_DEVICE})" if _get_yolo_model() is not None else "HSV 规则"


def _yolo_infer_all(bgr: np.ndarray, conf: float = 0.35) -> list[dict] | None:
    model = _get_yolo_model()
    if model is None:
        return None
    h, w = bgr.shape[:2]
    with _YOLO_LOCK:
        preds = model.predict(bgr, imgsz=480, conf=conf, iou=0.50, device=_YOLO_DEVICE, verbose=False)
    if not preds:
        return []
    r = preds[0]
    names = r.names
    boxes = r.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.detach().cpu().numpy()
    cls_ids = boxes.cls.detach().cpu().numpy().astype(int)
    confs = boxes.conf.detach().cpu().numpy()

    out: list[dict] = []
    for (x1, y1, x2, y2), cid, cf in zip(xyxy, cls_ids, confs):
        label = str(names[int(cid)])
        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(w, int(round(x2))), min(h, int(round(y2)))
        bw_px = max(1, ix2 - ix1)
        bh_px = max(1, iy2 - iy1)
        nx = (ix1 + bw_px * 0.5) / float(w)
        ny = (iy1 + bh_px * 0.5) / float(h)
        nbw = bw_px / float(w)
        nbh = bh_px / float(h)
        area_ratio = (bw_px * bh_px) / float(w * h)
        lin_size = float(np.sqrt(area_ratio))
        aspect = float(max(bw_px, bh_px) / max(1.0, min(bw_px, bh_px)))
        out.append({
            "label": label,
            "label_zh": OBJECT_LABELS_ZH.get(label, "花纹托盘" if label == "tray" else label),
            "color": COLOR_OF_LABEL.get(label, "tray"),
            "cx": nx,
            "cy": ny,
            "bw": nbw,
            "bh": nbh,
            "lin_size": lin_size,
            "area_ratio": area_ratio,
            "aspect": aspect,
            "circ": 0.90 if label == "red_cylinder" else 0.78,
            "conf": float(cf),
            "bbox_px": (ix1, iy1, bw_px, bh_px),
        })
    return out

OBJECT_LABELS_ZH = {
    "red_cube": "红色小方块",
    "red_cylinder": "红色圆柱",
    "yellow_cube": "黄色小方块",
    "brown_cube": "棕色小方块",
    "blue_cube": "浅蓝大方块(3x3)",
    "blue_bar": "浅蓝长方体",
}

COLOR_OF_LABEL = {
    "red_cube": "red",
    "red_cylinder": "red",
    "yellow_cube": "yellow",
    "brown_cube": "dark",
    "blue_cube": "cyan",
    "blue_bar": "cyan",
}


def build_workspace_roi(h: int, w: int, mask_fixed_plate: bool = True) -> np.ndarray:
    """Mask out wall/chair above table, optional fixed turquoise plate ellipse on left, and fixed black arm base."""
    roi = np.ones((h, w), dtype=np.uint8)
    # Upper wall / chair / cables (table back edge is higher on the right ~0.26h, lower on left ~0.34h)
    roi[: int(0.25 * h), :] = 0
    roi[: int(0.34 * h), : int(0.48 * w)] = 0
    if mask_fixed_plate:
        # Left turquoise plate (tight ellipse so nearby blocks to right/below are not clipped)
        cv2.ellipse(
            roi,
            center=(int(0.115 * w), int(0.545 * h)),
            axes=(int(0.175 * w), int(0.135 * h)),
            angle=-8,
            startAngle=0,
            endAngle=360,
            color=0,
            thickness=-1,
        )
    # Fixed black robot base pads at back edge of table (keep table front completely unmasked!)
    roi[: int(0.34 * h), int(0.31 * w) : int(0.49 * w)] = 0
    return roi


def detect_objects(
    bgr: np.ndarray,
    is_workspace: bool = True,
    color_filter: str | None = None,
    mask_fixed_plate: bool = True,
    use_yolo: bool = True,
) -> list[dict]:
    """Detect all candidate tabletop objects in a BGR image (uses fine-tuned YOLO11n if available, else HSV rules)."""
    if use_yolo:
        yolo_all = _yolo_infer_all(bgr, conf=0.35)
        if yolo_all is not None:
            objs = [o for o in yolo_all if o["label"] != "tray"]
            if color_filter is not None:
                objs = [o for o in objs if o["color"] == color_filter]
            # Sort by confidence descending so highest-confidence instance wins
            objs.sort(key=lambda o: o.get("conf", 0.0), reverse=True)
            return objs

    h, w = bgr.shape[:2]
    scale = (w * h) / float(640 * 480)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    roi = build_workspace_roi(h, w, mask_fixed_plate=mask_fixed_plate) if is_workspace else np.ones((h, w), dtype=np.uint8)

    # Color masks tuned to separate all 6 objects cleanly from the desaturated gray-blue blanket
    masks = {
        "red": (((H <= 10) | (H >= 168)) & (S >= 90) & (V >= 65)).astype(np.uint8) * roi,
        "yellow": ((H >= 17) & (H <= 40) & (S >= 70) & (V >= 95)).astype(np.uint8) * roi,
        "cyan": ((H >= 82) & (H <= 112) & (S >= 42) & (V >= 100)).astype(np.uint8) * roi,
        "dark": ((V <= 65) & (S <= 115)).astype(np.uint8) * roi,
    }

    ksize = 5 if w >= 480 else 3
    kernel = np.ones((ksize, ksize), np.uint8)

    colors_to_scan = (color_filter,) if color_filter in masks else ("red", "yellow", "cyan", "dark")
    min_areas_640 = {"red": 220, "yellow": 220, "cyan": 350, "dark": 250}

    results: list[dict] = []
    for cname in colors_to_scan:
        raw_mask = masks[cname]
        clean = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(clean, connectivity=8)
        min_area = max(12, int(min_areas_640[cname] * scale))

        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])

            # In wrist view, ignore the black gripper fingers touching the bottom border
            if cname == "dark" and not is_workspace and (y + bh >= h - max(3, int(0.015 * h))):
                continue
            # In workspace view, ignore the black robot arm shadow/links if touching top ROI boundary
            if cname == "dark" and is_workspace and y <= int(0.39 * h):
                continue

            comp = (labels == i).astype(np.uint8)
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            peri = float(cv2.arcLength(cnt, True))
            circ = float(4.0 * np.pi * area / (peri * peri + 1e-6))
            (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
            aspect = float(max(rw, rh) / max(1.0, min(rw, rh)))

            cx, cy = float(centroids[i][0]), float(centroids[i][1])
            nx, ny = cx / float(w), cy / float(h)
            nbw, nbh = bw / float(w), bh / float(h)
            lin_size = float(np.sqrt(area / float(w * h)))

            if cname == "red":
                # Normalized area threshold independent of resolution (~0.0053 = ~1630px at 640x480)
                norm_area = area / float(w * h)
                label = "red_cylinder" if (norm_area > 0.0053 or circ > 0.89) else "red_cube"
            elif cname == "yellow":
                label = "yellow_cube"
            elif cname == "dark":
                label = "brown_cube"
            else:
                label = "blue_bar" if aspect > 1.35 else "blue_cube"

            results.append({
                "label": label,
                "label_zh": OBJECT_LABELS_ZH[label],
                "color": cname,
                "cx": nx,
                "cy": ny,
                "bw": nbw,
                "bh": nbh,
                "lin_size": lin_size,
                "aspect": aspect,
                "circ": circ,
                "bbox_px": (x, y, bw, bh),
            })

    # Post-disambiguate if BOTH red objects or BOTH cyan objects are simultaneously visible:
    reds = [o for o in results if o["color"] == "red"]
    if len(reds) == 2:
        # Larger/rounder one is red_cylinder, smaller one is red_cube
        reds.sort(key=lambda o: o["lin_size"] + 0.15 * o["circ"])
        reds[0]["label"] = "red_cube"
        reds[0]["label_zh"] = OBJECT_LABELS_ZH["red_cube"]
        reds[1]["label"] = "red_cylinder"
        reds[1]["label_zh"] = OBJECT_LABELS_ZH["red_cylinder"]

    cyans = [o for o in results if o["color"] == "cyan"]
    if len(cyans) == 2:
        # Compare horizontal-to-vertical ratio (bw/bh) + vertical size: standing 3x3 cube is taller, lying bar is wider
        cyans.sort(key=lambda o: o["bw"] / max(1e-4, o["bh"]))
        cyans[0]["label"] = "blue_cube"
        cyans[0]["label_zh"] = OBJECT_LABELS_ZH["blue_cube"]
        cyans[1]["label"] = "blue_bar"
        cyans[1]["label_zh"] = OBJECT_LABELS_ZH["blue_bar"]

    return results


def pick_object_near_point(objects: list[dict], nx: float, ny: float, max_dist: float = 0.15) -> dict | None:
    """Return the detected object closest to normalized click (nx, ny)."""
    best, best_d = None, max_dist
    for obj in objects:
        d = float(np.hypot(obj["cx"] - nx, obj["cy"] - ny))
        if d < best_d:
            best_d = d
            best = obj
    return best


def pick_object_by_label(objects: list[dict], label: str) -> dict | None:
    """Return the detected object matching a requested label (e.g. 'yellow_cube', 'blue_bar')."""
    exact = [o for o in objects if o["label"] == label]
    if exact:
        return exact[0]
    color = COLOR_OF_LABEL.get(label)
    if color:
        same_col = [o for o in objects if o["color"] == color]
        if same_col:
            return same_col[0]
    return None


def draw_visual_prompt(bgr_img: np.ndarray, ws_xy: tuple[float, float] | None, bw_bh: tuple[float, float] | None = None) -> np.ndarray:
    """Overlay a clean, unified bright-green Visual Prompt on the selected target for ResNet18."""
    if ws_xy is None:
        return bgr_img
    out = bgr_img.copy()
    h, w = out.shape[:2]
    px, py = int(round(ws_xy[0] * w)), int(round(ws_xy[1] * h))
    rad = max(10, int(round(0.045 * min(h, w))))
    if bw_bh is not None and bw_bh[0] > 0.01 and bw_bh[1] > 0.01:
        rx = max(8, int(round(bw_bh[0] * w * 0.55)))
        ry = max(8, int(round(bw_bh[1] * h * 0.55)))
        cv2.rectangle(out, (px - rx, py - ry), (px + rx, py + ry), (0, 255, 0), 2)
    else:
        cv2.circle(out, (px, py), rad, (0, 255, 0), 2)
    cv2.drawMarker(out, (px, py), (0, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2)
    return out


class TargetObjectTracker:
    """Tracks one selected target object across frames in workspace & wrist cameras."""

    def __init__(
        self,
        target_color: str,
        init_ws_xy: tuple[float, float],
        init_lin_size: float = 0.06,
        init_aspect: float = 1.15,
        target_label: str = "red_cube",
    ):
        self.target_color = target_color
        self.target_label = target_label
        self.last_ws_xy: tuple[float, float] = (float(init_ws_xy[0]), float(init_ws_xy[1]))
        self.last_ws_bwbh: tuple[float, float] | None = None
        self.init_lin_size = float(init_lin_size)
        self.init_aspect = float(init_aspect)
        self.last_wr_xy: tuple[float, float] | None = None

    @classmethod
    def from_selected_object(cls, obj: dict) -> "TargetObjectTracker":
        tr = cls(
            target_color=obj["color"],
            init_ws_xy=(obj["cx"], obj["cy"]),
            init_lin_size=obj["lin_size"],
            init_aspect=obj["aspect"],
            target_label=obj["label"],
        )
        tr.last_ws_bwbh = (obj["bw"], obj["bh"])
        return tr

    def update_and_build_features(
        self,
        ws_bgr_320x240: np.ndarray,
        wr_bgr_320x240: np.ndarray,
        cur_state_ticks: np.ndarray,
        prev5_state_ticks: np.ndarray,
        prev15_state_ticks: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Returns (env_vec_26, prompted_ws_bgr_320x240, debug_dict)."""
        # 1) Track in workspace (allow full frame including plate once picked up, only exclude top wall)
        ws_objs = detect_objects(ws_bgr_320x240, is_workspace=True, color_filter=self.target_color)
        ws_match = pick_object_near_point(ws_objs, self.last_ws_xy[0], self.last_ws_xy[1], max_dist=0.22)
        if ws_match is not None:
            self.last_ws_xy = (ws_match["cx"], ws_match["cy"])
            self.last_ws_bwbh = (ws_match["bw"], ws_match["bh"])
            ws_feat = [ws_match["cx"], ws_match["cy"], ws_match["bw"], ws_match["bh"], ws_match["lin_size"], 1.0]
            ws_pt = self.last_ws_xy
            ws_bwbh = self.last_ws_bwbh
        else:
            # Briefly occluded by gripper during grasp/carry: keep last known anchor, vis=0
            ws_feat = [self.last_ws_xy[0], self.last_ws_xy[1], 0.0, 0.0, 0.0, 0.0]
            ws_pt = self.last_ws_xy
            ws_bwbh = None

        # 2) Track in wrist camera: pick same-color blob closest to gripper grasp center (0.50, 0.58)
        wr_objs = detect_objects(wr_bgr_320x240, is_workspace=False, color_filter=self.target_color)
        ref_wr = self.last_wr_xy if self.last_wr_xy is not None else (0.50, 0.58)
        wr_match = pick_object_near_point(wr_objs, ref_wr[0], ref_wr[1], max_dist=0.35)
        if wr_match is None and wr_objs:
            wr_match = pick_object_near_point(wr_objs, 0.50, 0.58, max_dist=0.75)

        if wr_match is not None:
            self.last_wr_xy = (wr_match["cx"], wr_match["cy"])
            wr_feat = [wr_match["cx"], wr_match["cy"], wr_match["bw"], wr_match["bh"], wr_match["lin_size"], 1.0]
            wr_pt = self.last_wr_xy
        else:
            self.last_wr_xy = None
            wr_feat = [0.5, 0.5, 0.0, 0.0, 0.0, 0.0]
            wr_pt = None

        shape_hint = [self.init_lin_size, min(3.0, self.init_aspect) / 3.0]
        dq_short = ((cur_state_ticks - prev5_state_ticks) / 200.0).tolist()
        dq_med = ((cur_state_ticks - prev15_state_ticks) / 400.0).tolist()

        env_vec = np.asarray(ws_feat + wr_feat + shape_hint + dq_short + dq_med, dtype=np.float32)
        prompted_ws = draw_visual_prompt(ws_bgr_320x240, ws_pt, ws_bwbh)
        wr_bwbh = (wr_match["bw"], wr_match["bh"]) if wr_match is not None else None
        prompted_wr = draw_visual_prompt(wr_bgr_320x240, wr_pt, wr_bwbh)
        return env_vec, prompted_ws, {
            "workspace_xy": ws_pt,
            "wrist_xy": wr_pt,
            "ws_visible": ws_match is not None,
            "prompted_wr": prompted_wr,
        }


def detect_tray_in_wrist(bgr: np.ndarray, use_yolo: bool = True) -> dict | None:
    """Detect the turquoise patterned circular tray in a wrist-camera BGR frame (YOLO11n primary, texture fallback)."""
    if use_yolo:
        yolo_all = _yolo_infer_all(bgr, conf=0.32)
        if yolo_all is not None:
            trays = [o for o in yolo_all if o["label"] == "tray"]
            if trays:
                trays.sort(key=lambda o: o.get("conf", 0.0) * o.get("area_ratio", 0.1), reverse=True)
                return trays[0]
            return None

    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Mask out black gripper fingers in the bottom half so their sharp silhouette doesn't add texture
    gripper = ((V < 55) & (S < 110)).astype(np.uint8)
    gripper[: int(0.45 * h), :] = 0
    k_grip = max(5, int(0.03 * w) | 1)
    gripper_dil = cv2.dilate(gripper, np.ones((k_grip, k_grip), np.uint8))

    edges = cv2.Canny(gray, 55, 145)
    edges[gripper_dil > 0] = 0
    edges_f = (edges > 0).astype(np.float32)

    ks = max(15, int(0.12 * w) | 1)
    density = cv2.blur(edges_f, (ks, ks))

    mask = (density > 0.10).astype(np.uint8)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = int(0.065 * w * h)
    teal = (H >= 72) & (H <= 118) & (S >= 42) & (V >= 70)

    best = None
    best_area = 0
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        comp = labels == i
        teal_ratio = float(teal[comp].mean())
        mean_dens = float(density[comp].mean())
        if teal_ratio < 0.08 or mean_dens < 0.14:
            continue
        if area > best_area:
            best_area = area
            x, y, bw, bh = int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])
            cx, cy = float(centroids[i][0]) / float(w), float(centroids[i][1]) / float(h)
            best = {
                "cx": cx,
                "cy": cy,
                "area_ratio": area / float(w * h),
                "teal_ratio": teal_ratio,
                "density": mean_dens,
                "bbox_px": (x, y, bw, bh),
            }
    return best


def detect_tray_in_workspace(bgr: np.ndarray, use_yolo: bool = True) -> dict | None:
    """Detect the movable turquoise patterned tray anywhere on the tabletop (YOLO11n primary, texture fallback)."""
    if use_yolo:
        yolo_all = _yolo_infer_all(bgr, conf=0.32)
        if yolo_all is not None:
            trays = [o for o in yolo_all if o["label"] == "tray"]
            if trays:
                trays.sort(key=lambda o: o.get("conf", 0.0) * o.get("area_ratio", 0.1), reverse=True)
                return trays[0]
            return None

    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    roi = np.ones((h, w), dtype=np.uint8)
    roi[: int(0.26 * h), :] = 0

    edges = cv2.Canny(gray, 60, 150)
    edges[roi == 0] = 0
    ks = max(9, int(0.055 * w) | 1)
    edge_dens = cv2.blur((edges > 0).astype(np.float32), (ks, ks))
    teal = ((H >= 72) & (H <= 118) & (S >= 42) & (V >= 70)).astype(np.float32)
    teal_dens = cv2.blur(teal, (ks, ks))

    mask = ((edge_dens > 0.16) & (teal_dens > 0.12) & (roi > 0)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    best = None
    best_score = 0.0
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        ar = area / float(w * h)
        if ar < 0.015 or ar > 0.25:
            continue
        comp = labels == i
        mean_dens = float(edge_dens[comp].mean())
        teal_ratio = float(teal_dens[comp].mean())
        score = float(area) * mean_dens
        if score > best_score:
            best_score = score
            x, y, bw, bh = int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])
            cx, cy = float(centroids[i][0]) / float(w), float(centroids[i][1]) / float(h)
            best = {
                "cx": cx,
                "cy": cy,
                "area_ratio": ar,
                "teal_ratio": teal_ratio,
                "density": mean_dens,
                "bbox_px": (x, y, bw, bh),
            }
    return best


def detect_arm_tip_in_workspace(bgr: np.ndarray) -> tuple[float, float] | None:
    """Estimate the normalized (x, y) of the black robot arm's gripper tip in an uncalibrated workspace view.

    Excludes far-left/far-right dark room doorways and selects the black arm silhouette
    extending down from the upper region (y_top < 0.35h).
    """
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    S, V = hsv[:, :, 1], hsv[:, :, 2]

    dark = ((V <= 62) & (S <= 125)).astype(np.uint8)
    dark[:, : int(0.14 * w)] = 0
    dark[:, int(0.82 * w) :] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    num, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    min_area = int(0.004 * w * h)
    best_comp = None
    best_bottom = -1
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        y_top = int(stats[i, cv2.CC_STAT_TOP])
        y_bot = y_top + int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < min_area or y_top > int(0.35 * h):
            continue
        if y_bot > best_bottom:
            best_bottom = y_bot
            best_comp = i

    if best_comp is None:
        return None
    ys, xs = np.where(labels == best_comp)
    if len(ys) == 0:
        return None
    y_cut = np.percentile(ys, 85)
    tip_mask = ys >= y_cut
    tip_x = float(np.median(xs[tip_mask])) / float(w)
    tip_y = float(np.median(ys[tip_mask])) / float(h)
    return (tip_x, tip_y)


def verify_object_in_gripper(wr_bgr: np.ndarray, target_label: str) -> tuple[bool, float]:
    """Verify whether the target object is actually held between the gripper fingers after lifting.

    Offline verified across all 6 object types:
      - red/yellow/cyan: empty=0.00 vs held=0.24..0.49 (threshold 0.10)
      - dark (brown_cube): empty=0.11 vs held=0.50..0.58 (threshold 0.26)
    """
    color = COLOR_OF_LABEL.get(target_label, "red")
    h, w = wr_bgr.shape[:2]
    if color == "dark":
        crop = wr_bgr[int(0.40 * h) : int(0.80 * h), int(0.36 * w) : int(0.60 * w)]
    else:
        crop = wr_bgr[int(0.28 * h) : int(0.88 * h), int(0.26 * w) : int(0.70 * w)]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    if color == "red":
        m = ((H <= 12) | (H >= 166)) & (S >= 80) & (V >= 55)
    elif color == "yellow":
        m = (H >= 15) & (H <= 42) & (S >= 65) & (V >= 85)
    elif color == "cyan":
        m = (H >= 80) & (H <= 115) & (S >= 40) & (V >= 90)
    else:
        m = (V <= 75) & (S <= 120)
    ratio = float(m.mean())
    thresh = 0.26 if color == "dark" else 0.10
    return (ratio >= thresh), ratio
