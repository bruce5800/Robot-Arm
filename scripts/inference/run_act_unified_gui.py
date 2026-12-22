#!/usr/bin/env python3
"""Unified Dual-Mode ACT Real-Robot Console (v5.2 Uncalibrated Active Search <-> v4.5 Fixed Dual-View).

One-click toggle between:
  1) v5.2 免标定主动搜索 (Wrist-Only Delta ACT + Uncalibrated WS Coarse-Pan + Wrist Radial Sweep
          + IBVS Centering + In-Gripper Grasp Verification + Movable Tray Search & Drop)
  2) v4.5 固定双视角直抓 (Color-Agnostic Dual-View Visual-Prompted ACT, direct pick-and-place)
"""
from __future__ import annotations

import argparse
import base64
from collections import deque
from contextlib import ExitStack
import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "collection"))
sys.path.insert(0, str(ROOT / "scripts" / "training"))
sys.path.append(str(ROOT / ".venv" / "lib" / "python3.12" / "site-packages"))

from teleop_session import IDS, ServoBus
from multi_object_tracker import (
    COLOR_OF_LABEL,
    OBJECT_LABELS_ZH,
    TargetObjectTracker,
    detect_arm_tip_in_workspace,
    detect_objects,
    detect_tray_in_workspace,
    detect_tray_in_wrist,
    draw_visual_prompt,
    get_detector_backend_name,
    pick_object_by_label,
    pick_object_near_point,
    verify_object_in_gripper,
)

JOINT_NAMES = ("1 底座", "2 肩部", "3 肘部", "4 腕俯仰", "5 腕旋转", "6 夹爪")

CANONICAL_SHAPE_HINT = {
    "red_cube": (0.0548, 0.4767),
    "red_cylinder": (0.0621, 0.3831),
    "yellow_cube": (0.0585, 0.4801),
    "brown_cube": (0.0415, 0.5053),
    "blue_cube": (0.0901, 0.4741),
    "blue_bar": (0.0777, 0.5406),
}

DEFAULT_HOME_TICKS = [2121, 2184, 1980, 2116, 2033, 2022]
DEFAULT_SCAN_POSE_TICKS = [2100, 2120, 2930, 2580, 2045, 2260]

MODE_V5 = "v5_active_search"
MODE_V4 = "v4_dual_view"


def setup_offline_cache():
    cache = ROOT / ".cache-act"
    os.environ["HF_HOME"] = str(cache / "huggingface")
    os.environ["HF_DATASETS_CACHE"] = str(cache / "datasets")
    os.environ["TORCH_HOME"] = str(cache / "torch")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def fit_size(w: int, h: int, avail_w: int, avail_h: int) -> tuple[int, int]:
    if min(w, h, avail_w, avail_h) <= 0:
        return 640, 480
    scale = min(avail_w / w, avail_h / h)
    return max(1, int(w * scale)), max(1, int(h * scale))


def parse_command_to_label(text: str) -> str | None:
    t = text.strip().lower()
    if not t:
        return None
    if any(k in t for k in ("盘", "托盘", "tray", "plate")):
        return "tray"
    if any(k in t for k in ("黄", "yellow")):
        return "yellow_cube"
    if any(k in t for k in ("棕", "黑", "褐", "brown", "black", "dark")):
        return "brown_cube"
    if any(k in t for k in ("蓝", "青", "blue", "cyan")):
        if any(k in t for k in ("长", "条", "bar", "rect", "long")):
            return "blue_bar"
        return "blue_cube"
    if any(k in t for k in ("红", "red")):
        if any(k in t for k in ("圆", "柱", "饼", "cyl", "round", "circle")):
            return "red_cylinder"
        return "red_cube"
    if any(k in t for k in ("圆", "柱", "cyl")):
        return "red_cylinder"
    if any(k in t for k in ("长", "条", "bar")):
        return "blue_bar"
    return None


def parse_command_to_pick_place(text: str) -> tuple[str | None, str | None]:
    """Parse commands like '把黄方块叠在蓝方块上' or 'stack yellow cube on blue cube' -> (pick, place)."""
    t = text.strip()
    for sep in ("叠在", "放到", "放在", "放进", "堆在", "落到", " on ", " onto ", " into ", " in "):
        if sep in t.lower():
            idx = t.lower().find(sep)
            left, right = t[:idx], t[idx + len(sep) :]
            p = parse_command_to_label(left)
            d = parse_command_to_label(right)
            if p is not None and p != "tray":
                return p, (d if d is not None else "tray")
    p = parse_command_to_label(t)
    return (p if p != "tray" else None), None


def resolve_flexible_camera_config(cam_cfg_path: Path) -> dict:
    """Resolve wrist (required) + workspace (optional) via AVFoundation list_cameras.swift."""
    raw_cfg = json.loads(cam_cfg_path.read_text())
    wrist_cfg = next((dict(c) for c in raw_cfg.get("cameras", []) if c.get("name") == "wrist"), None)
    ws_cfg = next((dict(c) for c in raw_cfg.get("cameras", []) if c.get("name") == "workspace"), None)
    if wrist_cfg is None:
        raise RuntimeError(f"相机配置中未找到 wrist 相机条目: {cam_cfg_path}")

    list_script = ROOT / "scripts" / "collection" / "list_cameras.swift"
    cache_dir = Path(tempfile.gettempdir()) / "robot_camera_swift_module_cache"
    proc = subprocess.run(
        ["swift", "-module-cache-path", str(cache_dir), str(list_script)],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    devices = json.loads(proc.stdout)

    def _match(cfg: dict, vid_hint: str, pid_hint: str) -> dict | None:
        uid = cfg.get("device_unique_id", "")
        model = cfg.get("model", "")
        m = next((d for d in devices if d.get("unique_id") == uid), None)
        if m is None and model:
            m = next((d for d in devices if d.get("model") == model), None)
        if m is None:
            m = next((d for d in devices if vid_hint in str(d.get("model", "")) or pid_hint in str(d.get("model", ""))), None)
        return m

    w_match = _match(wrist_cfg, "VendorID_3141", "ProductID_25376")
    if w_match is None:
        avail = [f"{d.get('localized_name')} ({d.get('model')})" for d in devices]
        raise RuntimeError(f"未检测到手腕相机 (wrist)。当前可用摄像头: {avail}")
    wrist_cfg["device_unique_id"] = w_match["unique_id"]
    wrist_cfg["model"] = w_match.get("model", wrist_cfg.get("model", ""))
    cams = [wrist_cfg]

    if ws_cfg is not None:
        ws_match = _match(ws_cfg, "VendorID_7749", "ProductID_521")
        if ws_match is not None and ws_match["unique_id"] != w_match["unique_id"]:
            ws_cfg["device_unique_id"] = ws_match["unique_id"]
            ws_cfg["model"] = ws_match.get("model", ws_cfg.get("model", ""))
            cams.append(ws_cfg)
    return {"cameras": cams}


class NativeFlexibleCameras:
    """Opens wrist camera + optional workspace camera via capture_single_camera.swift."""

    def __init__(self, cam_config: dict, *, duration: int = 1800):
        self.config = json.loads(json.dumps(cam_config))
        self.expected_names = {c["name"] for c in self.config["cameras"]}
        self.has_workspace = "workspace" in self.expected_names
        self.frames: dict[str, dict] = {}
        self.error: str | None = None
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.temp = tempfile.TemporaryDirectory(prefix="grasp_unified_cam_")
        self.stderr = open(Path(self.temp.name) / "stderr.log", "w+b")
        cfg_path = Path(self.temp.name) / "cameras.json"
        cfg_path.write_text(json.dumps(self.config))
        script = ROOT / "scripts" / "collection" / "capture_single_camera.swift"
        cache_dir = Path(tempfile.gettempdir()) / "robot_camera_swift_module_cache"
        try:
            self.process = subprocess.Popen(
                ["swift", "-module-cache-path", str(cache_dir), str(script), str(cfg_path), str(duration)],
                stdout=subprocess.PIPE,
                stderr=self.stderr,
                start_new_session=True,
            )
            self.worker = threading.Thread(target=self._read, daemon=True)
            self.worker.start()
            if not self.ready.wait(20):
                raise RuntimeError("手腕相机 20 秒内未返回首帧")
            self.latest_wrist()
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            uid_by_name = {c["name"]: c["device_unique_id"] for c in self.config["cameras"]}
            for line in self.process.stdout:
                received = time.monotonic_ns()
                value = json.loads(line)
                name = value["name"]
                if name not in uid_by_name or value["device_unique_id"] != uid_by_name[name]:
                    raise RuntimeError(f"Camera identity mismatch: {name}")
                frame = {
                    "sequence": value["sequence"],
                    "arrival_ns": value["native_arrival_ns"],
                    "received_ns": received,
                    "width": value["width"],
                    "height": value["height"],
                    "bytes": base64.b64decode(value["jpeg_base64"], validate=True),
                }
                with self.lock:
                    self.frames[name] = frame
                    if "wrist" in self.frames:
                        self.ready.set()
            raise RuntimeError("相机视频流已结束")
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
                self.ready.set()

    def latest_wrist(self) -> dict:
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            if "wrist" not in self.frames:
                raise RuntimeError("尚无手腕画面")
            return self.frames["wrist"]

    def latest_workspace(self) -> dict | None:
        with self.lock:
            return self.frames.get("workspace")

    def close(self):
        proc = getattr(self, "process", None)
        if proc is not None:
            try:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=3)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
            try:
                if proc.stdout:
                    proc.stdout.close()
            except Exception:
                pass
        if getattr(self, "stderr", None):
            try:
                self.stderr.close()
            except Exception:
                pass
        if getattr(self, "temp", None):
            try:
                self.temp.cleanup()
            except Exception:
                pass


class WristOnlyTracker:
    """Tracks one selected target purely in the wrist camera and builds the 20-dim env_state."""

    def __init__(self, target_label: str, init_wr_xy: tuple[float, float] | None = None):
        self.target_label = target_label
        self.target_color = COLOR_OF_LABEL.get(target_label, "red")
        self.last_wr_xy: tuple[float, float] | None = init_wr_xy
        self.shape_hint = CANONICAL_SHAPE_HINT.get(target_label, (0.06, 0.48))

    def update_and_build_features(
        self,
        wr_bgr_320x240: np.ndarray,
        cur_state_ticks: np.ndarray,
        prev5_state_ticks: np.ndarray,
        prev15_state_ticks: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        wr_objs = detect_objects(wr_bgr_320x240, is_workspace=False, color_filter=self.target_color)
        wr_match = None
        if self.last_wr_xy is not None:
            wr_match = pick_object_near_point(wr_objs, self.last_wr_xy[0], self.last_wr_xy[1], max_dist=0.35)
        if wr_match is None and wr_objs:
            exact = [o for o in wr_objs if o["label"] == self.target_label]
            pool = exact if exact else wr_objs
            wr_match = pick_object_near_point(pool, 0.50, 0.58, max_dist=0.80)

        if wr_match is not None:
            self.last_wr_xy = (wr_match["cx"], wr_match["cy"])
            wr_feat = [wr_match["cx"], wr_match["cy"], wr_match["bw"], wr_match["bh"], wr_match["lin_size"], 1.0]
            wr_pt = self.last_wr_xy
            wr_bwbh = (wr_match["bw"], wr_match["bh"])
        else:
            self.last_wr_xy = None
            wr_feat = [0.5, 0.5, 0.0, 0.0, 0.0, 0.0]
            wr_pt = None
            wr_bwbh = None

        shape_hint = [float(self.shape_hint[0]), float(self.shape_hint[1])]
        dq_short = ((cur_state_ticks - prev5_state_ticks) / 200.0).tolist()
        dq_med = ((cur_state_ticks - prev15_state_ticks) / 400.0).tolist()

        env_vec20 = np.asarray(wr_feat + shape_hint + dq_short + dq_med, dtype=np.float32)
        prompted_wr = draw_visual_prompt(wr_bgr_320x240, wr_pt, wr_bwbh)
        return env_vec20, prompted_wr, {
            "wrist_xy": wr_pt,
            "wr_visible": wr_match is not None,
            "wr_bwbh": wr_bwbh,
        }


class UnifiedACTRunner:
    """Single hardware/camera owner supporting hot-switching between v5.2 Active Search and v4.5 Dual-View."""

    INFER_HZ = 20.0
    HOME_STEP_TICKS = 24
    SCAN_APPROACH_STEP = 26
    SCAN_SWEEP_STEP = 14
    SCAN_BASE_MIN = 1820
    SCAN_BASE_MAX = 2400
    IBVS_TARGET_CX = 0.42
    IBVS_TARGET_CY = 0.60
    IBVS_TOL_X = 0.07
    IBVS_TOL_Y = 0.09

    TRAY_SCAN_BASE_MIN = 1650
    TRAY_SCAN_BASE_MAX = 2660
    TRAY_SCAN_SWEEP_STEP = 16
    TRAY_CARRY_POSE = [2100, 2060, 2900, 2560, 2045, 2025]
    TRAY_RELEASE_SHOULDER = 2300
    TRAY_RELEASE_ELBOW = 2850
    TRAY_RELEASE_PITCH = 2560
    TRAY_TARGET_CX = 0.44
    TRAY_TARGET_CY = 0.56
    TRAY_TOL_X = 0.11
    TRAY_TOL_Y = 0.13

    RADIAL_SCAN_WAYPOINTS = (
        (2120, 2930, 2580),
        (2250, 2720, 2420),
        (1990, 3040, 2750),
        (2120, 2930, 2580),
    )
    TRAY_RADIAL_WAYPOINTS = (
        (2060, 2900, 2560),
        (2190, 2710, 2420),
        (1960, 3020, 2730),
        (2060, 2900, 2560),
    )
    MAX_ARM_STEP_TICKS = 95
    MAX_ARM_LEAD_TICKS = 360
    TEMP_STOP_C = 63

    def __init__(self, v5_ckpt: Path, v4_ckpt: Path, initial_mode: str = MODE_V5):
        self.v5_ckpt = Path(v5_ckpt).resolve()
        self.v4_ckpt = Path(v4_ckpt).resolve()
        self.mode: str = initial_mode

        # Cached models (loaded lazily & retained in RAM for instant mode toggle)
        self.device = "mps"
        self._torch = None
        self._imagenet_mean = None
        self._imagenet_std = None

        self.v5_policy = None
        self.v5_stats: dict | None = None
        self.v5_meta: dict | None = None

        self.v4_policy = None
        self.v4_bundle: dict | None = None

        # Hardware
        self.stack: ExitStack | None = None
        self.student: ServoBus | None = None
        self.cam: NativeFlexibleCameras | None = None
        self.robot_cfg: dict | None = None

        self.state = "disconnected"
        self.torque_enabled = False
        self.student_pos: list[int] | None = None
        self.cmd_pos: list[int] | None = None
        self.latest_frame: dict | None = None
        self.latest_ws_frame: dict | None = None

        self.target_label: str = "yellow_cube"
        self.place_target_label: str = "tray"  # "tray" OR any of the 6 object labels for block stacking!
        self.stack_height_offset: int = 0      # +ticks lowers release height slightly, -ticks raises it
        self._place_substage: str = "high_align"  # high_align | mid_refine (for precision stacking)
        self._place_aligned_pose: list[int] | None = None
        self.v5_tracker: WristOnlyTracker | None = None
        self.v4_tracker: TargetObjectTracker | None = None
        self.detected_wr_xy: tuple[float, float] | None = None
        self.detected_ws_xy: tuple[float, float] | None = None
        self.status_note: str = "未连接"

        # v5.2 options & state
        self.use_ws_coarse_guide = True
        self.flip_ws_lr = False
        self.movable_tray_mode = True
        self.scan_pitch_offset = 0
        self._ws_click_xy: tuple[float, float] | None = None
        self._ws_pan_start_time = 0.0
        self._ws_pan_ok_streak = 0
        self._radial_wp_idx = 0
        self._radial_base_offsets = (0, 95, -95)
        self._radial_base_idx = 0
        self._radial_center_base = 2125
        self._scan_phase = "move_to_scan"
        self._scan_dir = 1
        self._scan_sweeps_done = 0
        self._scan_lock_streak = 0
        self._scan_target_base = 2125
        self._center_start_time = 0.0
        self._center_ok_streak = 0
        self._center_miss_streak = 0
        self._rescan_count = 0
        self._early_miss_streak = 0

        self._gripper_seen_open = False
        self._grasp_hold_streak = 0
        self._hold_grip_ticks = 2025
        self._tray_scan_phase = "lift_to_scan"
        self._tray_scan_dir = 1
        self._tray_scan_sweeps_done = 0
        self._tray_lock_streak = 0
        self._tray_center_start_time = 0.0
        self._tray_center_ok_streak = 0
        self._tray_center_miss_streak = 0
        self._tray_place_phase = "lower"
        self._tray_place_base = 2100
        self._tray_open_wait = 0
        self._grasp_retry_count = 0
        self.detected_tray_xy: tuple[float, float] | None = None

        # Shared ACT execution state
        self.replan_interval = 10
        self.crossfade_steps = 4
        self.gripper_extra_squeeze = -10
        self._active_chunk: tuple[int, np.ndarray] | None = None
        self._prev_chunk: tuple[int, np.ndarray] | None = None
        self._state_history: deque[np.ndarray] = deque(maxlen=25)
        self._step_counter = 0
        self._run_start_time = 0.0
        self.run_elapsed_s = 0.0
        self.max_run_seconds = 40.0

        self.infer_ms = 0.0
        self.loop_hz = 0.0
        self._last_tick: float | None = None
        self.student_temps = [0] * 6
        self.max_temp_c = 0
        self.min_voltage_v = 0.0
        self._health_idx = 0
        self._next_health_time = 0.0
        self.error: str | None = None

    @property
    def connected(self) -> bool:
        return self.student is not None and self.cam is not None

    def _init_torch(self):
        if self._torch is not None:
            return
        setup_offline_cache()
        import torch
        self._torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self._imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self._imagenet_std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def ensure_v5_loaded(self):
        if self.v5_policy is not None:
            return
        self._init_torch()
        from lerobot.policies.act.modeling_act import ACTPolicy
        stats_p = self.v5_ckpt / "normalization_stats.json"
        meta_p = self.v5_ckpt / "v5_wrist_meta.json"
        if not stats_p.exists() or not meta_p.exists():
            raise RuntimeError(f"未找到 v5.2 纯腕部模型: {self.v5_ckpt}")
        self.v5_stats = json.loads(stats_p.read_text())
        self.v5_meta = json.loads(meta_p.read_text())
        self.v5_policy = ACTPolicy.from_pretrained(str(self.v5_ckpt)).to(self.device)
        self.v5_policy.eval()

    def ensure_v4_loaded(self):
        if self.v4_policy is not None:
            return
        self._init_torch()
        from lerobot.policies.act.modeling_act import ACTPolicy
        bundle_p = self.v4_ckpt / "deploy_bundle.json"
        if not bundle_p.exists():
            raise RuntimeError(f"未找到 v4.5 双视角模型: {self.v4_ckpt}")
        self.v4_bundle = json.loads(bundle_p.read_text())
        self.v4_policy = ACTPolicy.from_pretrained(str(self.v4_ckpt)).to(self.device)
        self.v4_policy.eval()

    def connect(self, robot_cfg_path: str, cam_cfg_path: str):
        if self.connected:
            return
        if self.mode == MODE_V5:
            self.ensure_v5_loaded()
        else:
            self.ensure_v4_loaded()
        self.robot_cfg = json.loads(Path(robot_cfg_path).read_text())
        cam_cfg = resolve_flexible_camera_config(Path(cam_cfg_path))
        self.stack = ExitStack()
        try:
            self.student = ServoBus(self.robot_cfg["student_port"], self.stack)
            s_info = self.student.inspect_preflight(expect_torque_off=False)
            self.student_temps = [m["temp_c"] for m in s_info]
            self.max_temp_c = max(self.student_temps)
            self.min_voltage_v = min(m["voltage_v"] for m in s_info)
            for i in IDS:
                if self.student.byte(i, 40) != 0:
                    self.student.set_torque(i, False)
            self.cam = NativeFlexibleCameras(cam_cfg, duration=1800)
            self.torque_enabled = False
            self.state = "preview"
            cam_desc = "双相机（手腕+手外）" if self.cam.has_workspace else "仅手腕单相机"
            self.status_note = f"已连接（{cam_desc}）"
            self.error = None
            self._last_tick = None
            self.tick()
        except BaseException:
            self.disconnect()
            raise

    def switch_mode(self, new_mode: str):
        if new_mode == self.mode:
            return
        if self.state not in ("disconnected", "preview", "paused"):
            self.pause()
        self.error = None
        if new_mode == MODE_V4:
            if self.connected and (self.cam is None or not self.cam.has_workspace):
                raise RuntimeError("v4.5 固定双视角模式需要连接手外相机！当前未检测到手外相机。")
            self.status_note = "正在加载 v4.5 双视角模型..."
            self.ensure_v4_loaded()
            self.mode = MODE_V4
            self._reset_policy_state()
            self.status_note = "已切换到【v4.5 固定双视角直抓】模式（点击右侧手外画面物体即可直抓）"
        else:
            self.status_note = "正在加载 v5.2 免标定模型..."
            self.ensure_v5_loaded()
            self.mode = MODE_V5
            self._reset_policy_state()
            self.status_note = "已切换到【v5.2 免标定主动搜索 + 可移动托盘】模式"

    def _clamp_pose(self, pose: list[int | float]) -> list[int]:
        out = []
        for j, v in zip(self.robot_cfg["joints"], pose):
            lo, hi = j["student_range"]
            out.append(int(max(lo, min(hi, int(round(v))))))
        return out

    def _home_target(self) -> list[int]:
        if self.mode == MODE_V4 and self.v4_bundle:
            home = self.v4_bundle.get("median_start_home_ticks") or self.v4_bundle.get("configured_home_ticks") or DEFAULT_HOME_TICKS
            return self._clamp_pose(home)
        return self._clamp_pose(DEFAULT_HOME_TICKS)

    def _scan_target(self, base_override: int | None = None) -> list[int]:
        pose = list(DEFAULT_SCAN_POSE_TICKS)
        pose[3] = int(pose[3] + self.scan_pitch_offset)
        if base_override is not None:
            pose[0] = base_override
        return self._clamp_pose(pose)

    def _ensure_torque_on(self):
        if self.torque_enabled:
            return
        s_now = self.student.positions()
        for i, p in zip(IDS, s_now):
            self.student.write_single_pos(i, p, speed=80, acc=10)
        for i in IDS:
            self.student.set_torque(i, True)
        self.student_pos = s_now
        self.cmd_pos = list(s_now)
        self.torque_enabled = True

    def set_target_label(self, label: str):
        self.target_label = label
        self._ws_click_xy = None
        if self.mode == MODE_V4 and self.latest_ws_frame is not None:
            ws_bgr = cv2.imdecode(np.frombuffer(self.latest_ws_frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
            if ws_bgr is not None:
                objs = detect_objects(ws_bgr, is_workspace=True, mask_fixed_plate=True)
                obj = pick_object_by_label(objs, label)
                if obj is not None:
                    self.v4_tracker = TargetObjectTracker.from_selected_object(obj)
                    self.detected_ws_xy = (obj["cx"], obj["cy"])
                    self.status_note = f"v4.5 已锁定：{OBJECT_LABELS_ZH.get(label, label)}，按 Space 直接抓放"
                    return
        self.status_note = f"目标已设：{OBJECT_LABELS_ZH.get(label, label)}"

    def select_v4_object(self, obj: dict):
        self.target_label = obj["label"]
        self.v4_tracker = TargetObjectTracker.from_selected_object(obj)
        self.detected_ws_xy = (obj["cx"], obj["cy"])
        self.status_note = f"v4.5 已锁定：{OBJECT_LABELS_ZH.get(obj['label'], obj['label'])}，按 Space 直接抓放"

    def go_home(self):
        if not self.connected:
            raise RuntimeError("请先连接设备")
        self._ensure_torque_on()
        self._reset_policy_state()
        self.state = "homing"
        self.status_note = "回 Home 姿态中..."
        self.error = None

    def goto_scan_pose(self):
        if not self.connected:
            raise RuntimeError("请先连接设备")
        self._ensure_torque_on()
        self._reset_policy_state()
        self.state = "goto_scan"
        self.status_note = "前往俯视扫描位..."
        self.error = None

    def start_task(self, direct_wrist_obj: dict | None = None):
        if not self.connected:
            raise RuntimeError("请先连接设备")
        self.error = None

        if self.mode == MODE_V4:
            self.ensure_v4_loaded()
            if self.latest_ws_frame is None:
                raise RuntimeError("v4.5 模式需要手外相机画面！")
            if self.v4_tracker is None or self.v4_tracker.target_label != self.target_label:
                ws_bgr = cv2.imdecode(np.frombuffer(self.latest_ws_frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
                objs = detect_objects(ws_bgr, is_workspace=True, mask_fixed_plate=True)
                obj = pick_object_by_label(objs, self.target_label)
                if obj is None:
                    raise RuntimeError(f"手外画面未找到 {OBJECT_LABELS_ZH.get(self.target_label, self.target_label)}，请先点击选中物体")
                self.v4_tracker = TargetObjectTracker.from_selected_object(obj)
                self.detected_ws_xy = (obj["cx"], obj["cy"])
            self._ensure_torque_on()
            self._reset_policy_state()
            self._run_start_time = time.monotonic()
            self.state = "running_v4"
            self.status_note = f"v4.5 双视角直抓中：{OBJECT_LABELS_ZH.get(self.target_label, self.target_label)}"
            return

        # MODE_V5: Active Search + Wrist-Only Delta ACT
        self.ensure_v5_loaded()
        self._ensure_torque_on()
        self._reset_policy_state()
        self._rescan_count = 0
        self._grasp_retry_count = 0

        if direct_wrist_obj is not None:
            self.target_label = direct_wrist_obj["label"]
            self.v5_tracker = WristOnlyTracker(self.target_label, init_wr_xy=(direct_wrist_obj["cx"], direct_wrist_obj["cy"]))
            self.detected_wr_xy = (direct_wrist_obj["cx"], direct_wrist_obj["cy"])
            self._run_start_time = time.monotonic()
            self.state = "running_v5"
            self.status_note = f"纯腕部直接接管抓取：{OBJECT_LABELS_ZH.get(self.target_label, self.target_label)}"
            return

        self._scan_phase = "move_to_scan"
        self._scan_dir = 1
        self._scan_sweeps_done = 0
        self._scan_lock_streak = 0
        self._scan_target_base = int(round((self.SCAN_BASE_MIN + self.SCAN_BASE_MAX) * 0.5))
        self.v5_tracker = None
        self.detected_wr_xy = None
        self.state = "scanning"
        self.status_note = f"主动搜索中：寻找 {OBJECT_LABELS_ZH.get(self.target_label, self.target_label)}..."

    def pause(self):
        if self.state not in ("disconnected", "preview", "paused"):
            self.state = "paused"
            self.status_note = "已暂停（保持力矩）"

    def relax_torque(self):
        if self.student is not None:
            for i in IDS:
                try:
                    self.student.set_torque(i, False)
                except Exception:
                    pass
        self.torque_enabled = False
        self._reset_policy_state()
        if self.connected:
            self.state = "preview"
            self.status_note = "已卸力（预览模式）"

    def _reset_policy_state(self):
        self._active_chunk = None
        self._prev_chunk = None
        self._state_history.clear()
        self._step_counter = 0
        self._early_miss_streak = 0
        self._gripper_seen_open = False
        self._grasp_hold_streak = 0
        self.detected_tray_xy = None
        self.run_elapsed_s = 0.0

    def _move_toward(self, target: list[int], max_step: int) -> tuple[list[int], bool]:
        cur = list(self.cmd_pos or self.student_pos)
        nxt = []
        done = True
        for c, t in zip(cur, target):
            d = t - c
            if abs(d) > max_step:
                nxt.append(c + (max_step if d > 0 else -max_step))
                done = False
            else:
                nxt.append(t)
        return nxt, done

    def _safe_write(self, desired: list[int], s_pos: list[int], speed: int = 1100, acc: int = 65):
        safe = []
        for idx, (j, d, s) in enumerate(zip(self.robot_cfg["joints"], desired, s_pos)):
            lo, hi = j["student_range"]
            prev = self.cmd_pos[idx] if self.cmd_pos is not None else s
            if idx < 5:
                step_d = max(-self.MAX_ARM_STEP_TICKS, min(self.MAX_ARM_STEP_TICKS, d - prev))
                v = prev + step_d
                v = max(s - self.MAX_ARM_LEAD_TICKS, min(s + self.MAX_ARM_LEAD_TICKS, v))
            else:
                step_d = max(-180, min(180, d - prev))
                v = prev + step_d
            safe.append(int(max(lo, min(hi, v))))
        self.student.sync_write_goals(safe, speed=speed, acc=acc)
        self.cmd_pos = safe

    def _predict_chunk_v5(self, s_pos: list[int], wr_frame: dict) -> tuple[np.ndarray, bool]:
        torch = self._torch
        t0 = time.perf_counter()
        th, tw = self.v5_meta["image_hw"]

        s_arr = np.asarray(s_pos, dtype=np.float32)
        s_mean = np.asarray(self.v5_stats["state"]["mean"], dtype=np.float32)
        s_std = np.asarray(self.v5_stats["state"]["std"], dtype=np.float32)
        s_norm = torch.from_numpy((s_arr - s_mean) / s_std).unsqueeze(0).to(self.device)

        wr_raw = cv2.imdecode(np.frombuffer(wr_frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        wr_320 = cv2.resize(wr_raw, (tw, th), interpolation=cv2.INTER_AREA)

        p5 = self._state_history[-6] if len(self._state_history) >= 6 else s_arr
        p15 = self._state_history[-16] if len(self._state_history) >= 16 else (
            self._state_history[0] if len(self._state_history) > 0 else s_arr
        )
        env_raw20, prompted_wr, dbg = self.v5_tracker.update_and_build_features(wr_320, s_arr, p5, p15)
        self.detected_wr_xy = dbg["wrist_xy"]

        e_mean = np.asarray(self.v5_stats["env_state"]["mean"], dtype=np.float32)
        e_std = np.asarray(self.v5_stats["env_state"]["std"], dtype=np.float32)
        e_norm = torch.from_numpy((env_raw20 - e_mean) / e_std).unsqueeze(0).to(self.device)

        rgb = cv2.cvtColor(prompted_wr, cv2.COLOR_BGR2RGB)
        chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
        img_t = torch.from_numpy(chw).unsqueeze(0).to(self.device, dtype=torch.float32) / 255.0
        img_norm = (img_t - self._imagenet_mean) / self._imagenet_std

        obs = {
            "observation.state": s_norm,
            "observation.environment_state": e_norm,
            "observation.images.wrist": img_norm,
        }
        with torch.no_grad():
            pred_norm = self.v5_policy.predict_action_chunk(obs)[0].cpu().numpy()

        a_mean = np.asarray(self.v5_stats["action"]["mean"], dtype=np.float32)
        a_std = np.asarray(self.v5_stats["action"]["std"], dtype=np.float32)
        pred_ticks = pred_norm * a_std + a_mean
        if self.v5_meta.get("action_mode") == "delta":
            pred_ticks = s_arr[None, :] + pred_ticks
        self.infer_ms = (time.perf_counter() - t0) * 1000.0
        return pred_ticks, bool(dbg["wr_visible"])

    def _predict_chunk_v4(self, s_pos: list[int], wr_frame: dict, ws_frame: dict) -> np.ndarray:
        torch = self._torch
        t0 = time.perf_counter()
        stats = self.v4_bundle["normalization"]
        th, tw = self.v4_bundle["image_size_hw"]

        s_arr = np.asarray(s_pos, dtype=np.float32)
        s_mean = np.asarray(stats["state"]["mean"], dtype=np.float32)
        s_std = np.asarray(stats["state"]["std"], dtype=np.float32)
        s_norm = torch.from_numpy((s_arr - s_mean) / s_std).unsqueeze(0).to(self.device)

        ws_raw = cv2.imdecode(np.frombuffer(ws_frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        wr_raw = cv2.imdecode(np.frombuffer(wr_frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        ws_320 = cv2.resize(ws_raw, (tw, th), interpolation=cv2.INTER_AREA)
        wr_320 = cv2.resize(wr_raw, (tw, th), interpolation=cv2.INTER_AREA)

        p5 = self._state_history[-6] if len(self._state_history) >= 6 else s_arr
        p15 = self._state_history[-16] if len(self._state_history) >= 16 else (
            self._state_history[0] if len(self._state_history) > 0 else s_arr
        )
        env_raw26, prompted_ws, dbg = self.v4_tracker.update_and_build_features(ws_320, wr_320, s_arr, p5, p15)
        self.detected_ws_xy = dbg["workspace_xy"]
        self.detected_wr_xy = dbg["wrist_xy"]

        e_mean = np.asarray(stats["env_state"]["mean"], dtype=np.float32)
        e_std = np.asarray(stats["env_state"]["std"], dtype=np.float32)
        e_norm = torch.from_numpy((env_raw26 - e_mean) / e_std).unsqueeze(0).to(self.device)

        obs = {"observation.state": s_norm, "observation.environment_state": e_norm}
        wr_feed = dbg["prompted_wr"] if self.v4_bundle.get("use_wrist_visual_prompt") else wr_320
        for cname, img_bgr in (("workspace", prompted_ws), ("wrist", wr_feed)):
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
            img_t = torch.from_numpy(chw).unsqueeze(0).to(self.device, dtype=torch.float32) / 255.0
            obs[f"observation.images.{cname}"] = (img_t - self._imagenet_mean) / self._imagenet_std

        with torch.no_grad():
            pred_norm = self.v4_policy.predict_action_chunk(obs)[0].cpu().numpy()

        a_mean = np.asarray(stats["action"]["mean"], dtype=np.float32)
        a_std = np.asarray(stats["action"]["std"], dtype=np.float32)
        pred_ticks = pred_norm * a_std + a_mean
        self.infer_ms = (time.perf_counter() - t0) * 1000.0
        return pred_ticks

    def _step_receding_chunk(self, step_idx: int, s_pos: list[int], predict_fn) -> tuple[list[int], bool]:
        self._state_history.append(np.asarray(s_pos, dtype=np.float32))
        extra_flag = self.detected_wr_xy is not None
        need_replan = self._active_chunk is None or (step_idx - self._active_chunk[0] >= self.replan_interval)
        if need_replan:
            self._prev_chunk = self._active_chunk
            res = predict_fn()
            if isinstance(res, tuple):
                new_chunk, extra_flag = res
            else:
                new_chunk = res
            self._active_chunk = (step_idx, new_chunk)

        act_origin, act_chunk = self._active_chunk
        act_off = min(len(act_chunk) - 1, max(0, step_idx - act_origin))
        target_vec = act_chunk[act_off].astype(np.float64).copy()

        if self._prev_chunk is not None and act_off < self.crossfade_steps:
            prev_origin, prev_chunk = self._prev_chunk
            prev_off = step_idx - prev_origin
            if 0 <= prev_off < len(prev_chunk):
                alpha = (act_off + 1.0) / (self.crossfade_steps + 1.0)
                target_vec = alpha * target_vec + (1.0 - alpha) * prev_chunk[prev_off].astype(np.float64)

        if self.cmd_pos is not None:
            for j_idx in range(5):
                target_vec[j_idx] = 0.72 * target_vec[j_idx] + 0.28 * float(self.cmd_pos[j_idx])

        if target_vec[5] < 2140:
            target_vec[5] += self.gripper_extra_squeeze
        return [int(round(x)) for x in target_vec], extra_flag

    def set_place_target_label(self, label: str):
        self.place_target_label = label
        dest_zh = "花纹托盘" if label == "tray" else OBJECT_LABELS_ZH.get(label, label)
        self.status_note = f"放置目标已设：{dest_zh}"

    def _place_target_zh(self) -> str:
        return "花纹托盘" if self.place_target_label == "tray" else OBJECT_LABELS_ZH.get(self.place_target_label, self.place_target_label)

    def _detect_place_target_in_wrist(self, wr_320: np.ndarray) -> dict | None:
        if self.place_target_label == "tray":
            return detect_tray_in_wrist(wr_320)
        objs = detect_objects(wr_320, is_workspace=False)
        # Filter out the held object sitting right between the closed fingers at bottom-center!
        table_objs = [
            o for o in objs
            if not (o["cy"] > 0.70 and 0.28 <= o["cx"] <= 0.70 and o["label"] == self.target_label)
        ]
        exact = [o for o in table_objs if o["label"] == self.place_target_label]
        if exact:
            exact.sort(key=lambda o: o.get("conf", 0.5), reverse=True)
            return exact[0]
        return None

    def _detect_place_target_in_workspace(self, ws_320: np.ndarray) -> dict | None:
        if self.place_target_label == "tray":
            return detect_tray_in_workspace(ws_320)
        objs = detect_objects(ws_320, is_workspace=True, mask_fixed_plate=False)
        exact = [o for o in objs if o["label"] == self.place_target_label]
        if exact:
            exact.sort(key=lambda o: o.get("conf", 0.5), reverse=True)
            return exact[0]
        return None

    def _ws_coarse_pan_error(self, for_tray: bool) -> tuple[float | None, str]:
        ws_frame = self.latest_ws_frame
        if not self.use_ws_coarse_guide or ws_frame is None:
            return None, "no_ws"
        ws_raw = cv2.imdecode(np.frombuffer(ws_frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if ws_raw is None:
            return None, "no_ws"
        ws_320 = cv2.resize(ws_raw, (320, 240), interpolation=cv2.INTER_AREA)
        arm_tip = detect_arm_tip_in_workspace(ws_320)
        if arm_tip is None:
            return None, "no_arm"

        if for_tray:
            dest = self._detect_place_target_in_workspace(ws_320)
            if dest is None:
                return None, "no_dest"
            target_x = float(dest["cx"])
        else:
            objs = detect_objects(ws_320, is_workspace=True, mask_fixed_plate=False)
            match = None
            if self._ws_click_xy is not None:
                match = pick_object_near_point(objs, self._ws_click_xy[0], self._ws_click_xy[1], max_dist=0.18)
            if match is None:
                match = pick_object_by_label(objs, self.target_label)
            if match is None:
                return None, "no_obj"
            target_x = float(match["cx"])
            self._ws_click_xy = (float(match["cx"]), float(match["cy"]))
        return (target_x - float(arm_tip[0])), "ok"

    def _step_active_search(self, s_pos: list[int], frame: dict):
        cur = list(self.cmd_pos or s_pos)
        if self._scan_phase == "move_to_scan":
            target = self._scan_target(base_override=self._scan_target_base)
            nxt, done = self._move_toward(target, self.SCAN_APPROACH_STEP)
            self._safe_write(nxt, s_pos, speed=700, acc=40)
            if done:
                self._scan_lock_streak = 0
                if self.use_ws_coarse_guide and self.latest_ws_frame is not None:
                    self._scan_phase = "ws_coarse_pan"
                    self._ws_pan_start_time = time.monotonic()
                    self._ws_pan_ok_streak = 0
                    self.status_note = f"手外粗定左右中：对准 {OBJECT_LABELS_ZH.get(self.target_label, self.target_label)}..."
                else:
                    self._scan_phase = "sweep"
                    self.status_note = f"纯腕部扫视中：寻找 {OBJECT_LABELS_ZH.get(self.target_label, self.target_label)}..."
            return

        th, tw = self.v5_meta["image_hw"]
        wr_raw = cv2.imdecode(np.frombuffer(frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        wr_320 = cv2.resize(wr_raw, (tw, th), interpolation=cv2.INTER_AREA)
        objs = detect_objects(wr_320, is_workspace=False)
        match = pick_object_by_label(objs, self.target_label)

        if match is not None and 0.08 <= match["cx"] <= 0.92 and 0.08 <= match["cy"] <= 0.96:
            self.detected_wr_xy = (match["cx"], match["cy"])
            self._scan_lock_streak += 1
            if self._scan_lock_streak >= 2:
                self._center_start_time = time.monotonic()
                self._center_ok_streak = 0
                self._center_miss_streak = 0
                self.state = "centering"
                self.status_note = f"腕部发现 {OBJECT_LABELS_ZH.get(self.target_label, self.target_label)}，视觉伺服居中中..."
                return
            self._safe_write(cur, s_pos, speed=700, acc=40)
            return
        else:
            self._scan_lock_streak = 0
            self.detected_wr_xy = None

        if self._scan_phase == "ws_coarse_pan":
            ex_ws, reason = self._ws_coarse_pan_error(for_tray=False)
            elapsed = time.monotonic() - self._ws_pan_start_time
            if ex_ws is None:
                self._scan_phase = "sweep"
                self.status_note = f"手外未定位({reason})，切回腕部全范围扫视..."
                return
            if abs(ex_ws) <= 0.075:
                self._ws_pan_ok_streak += 1
            else:
                self._ws_pan_ok_streak = 0
            if self._ws_pan_ok_streak >= 3 or elapsed >= 3.5:
                self._scan_phase = "radial_sweep"
                self._radial_center_base = int(round(cur[0]))
                self._radial_wp_idx = 0
                self._radial_base_idx = 0
                self.status_note = "手外左右已对准！腕部开始前后径向扫描（中→远→近）..."
                return
            sign = 1.0 if self.flip_ws_lr else -1.0
            d_base = int(np.clip(round(sign * ex_ws * 160.0), -22, 22))
            next_base = int(np.clip(cur[0] + d_base, self.TRAY_SCAN_BASE_MIN, self.TRAY_SCAN_BASE_MAX))
            target = self._scan_target(base_override=next_base)
            nxt, _ = self._move_toward(target, self.SCAN_APPROACH_STEP)
            self._safe_write(nxt, s_pos, speed=700, acc=40)
            self.status_note = f"手外粗定左右: Δx={ex_ws:+.2f} -> base={next_base}"
            return

        if self._scan_phase == "radial_sweep":
            sh, el, pi = self.RADIAL_SCAN_WAYPOINTS[self._radial_wp_idx]
            b_off = self._radial_base_offsets[self._radial_base_idx]
            b_tgt = int(np.clip(self._radial_center_base + b_off, self.TRAY_SCAN_BASE_MIN, self.TRAY_SCAN_BASE_MAX))
            target = self._clamp_pose([b_tgt, sh, el, pi + self.scan_pitch_offset, 2045, 2260])
            nxt, done = self._move_toward(target, 18)
            self._safe_write(nxt, s_pos, speed=680, acc=40)
            if done:
                self._radial_wp_idx += 1
                if self._radial_wp_idx >= len(self.RADIAL_SCAN_WAYPOINTS):
                    self._radial_wp_idx = 0
                    self._radial_base_idx += 1
                    if self._radial_base_idx >= len(self._radial_base_offsets):
                        self._scan_phase = "sweep"
                        self._scan_sweeps_done = 0
                        self.status_note = "前后扫描未发现目标，转为全范围左右扫视..."
                        return
            self.status_note = f"腕部前后径向扫描中 (段 {self._radial_wp_idx+1}/4, 偏置 {b_off:+d})..."
            return

        cur_base = int(round(cur[0]))
        next_base = cur_base + self._scan_dir * self.SCAN_SWEEP_STEP
        if next_base >= self.SCAN_BASE_MAX:
            next_base = self.SCAN_BASE_MAX
            self._scan_dir = -1
            self._scan_sweeps_done += 1
        elif next_base <= self.SCAN_BASE_MIN:
            next_base = self.SCAN_BASE_MIN
            self._scan_dir = 1
            self._scan_sweeps_done += 1

        if self._scan_sweeps_done >= 4:
            self.state = "paused"
            self.status_note = f"扫描完成未发现 {OBJECT_LABELS_ZH.get(self.target_label, self.target_label)}，已暂停"
            return

        target = self._scan_target(base_override=next_base)
        nxt, _ = self._move_toward(target, self.SCAN_APPROACH_STEP)
        self._safe_write(nxt, s_pos, speed=700, acc=40)

    def _step_ibvs_centering(self, s_pos: list[int], frame: dict):
        th, tw = self.v5_meta["image_hw"]
        wr_raw = cv2.imdecode(np.frombuffer(frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        wr_320 = cv2.resize(wr_raw, (tw, th), interpolation=cv2.INTER_AREA)
        objs = detect_objects(wr_320, is_workspace=False)
        match = pick_object_by_label(objs, self.target_label)

        cur = list(self.cmd_pos or s_pos)
        if match is None:
            self._center_miss_streak += 1
            self._center_ok_streak = 0
            if self._center_miss_streak >= 12:
                self._scan_phase = "move_to_scan"
                self._scan_target_base = int(cur[0])
                self._scan_sweeps_done = 0
                self._scan_lock_streak = 0
                self.state = "scanning"
                self.status_note = "居中过程中目标短暂丢失，重新扫描..."
                return
            self._safe_write(cur, s_pos, speed=700, acc=40)
            return

        self._center_miss_streak = 0
        cx, cy = float(match["cx"]), float(match["cy"])
        self.detected_wr_xy = (cx, cy)
        ex = cx - self.IBVS_TARGET_CX
        ey = cy - self.IBVS_TARGET_CY

        elapsed = time.monotonic() - self._center_start_time
        if abs(ex) <= self.IBVS_TOL_X and abs(ey) <= self.IBVS_TOL_Y:
            self._center_ok_streak += 1
        else:
            self._center_ok_streak = 0

        if self._center_ok_streak >= 4 or (elapsed >= 3.5 and abs(ex) <= 0.14 and abs(ey) <= 0.16) or elapsed >= 6.0:
            self.v5_tracker = WristOnlyTracker(self.target_label, init_wr_xy=(cx, cy))
            self._reset_policy_state()
            self._run_start_time = time.monotonic()
            self.state = "running_v5"
            self.status_note = f"已居中锁定 ({cx:.2f},{cy:.2f})，纯腕部 ACT v5.2 接管抓取！"
            return

        d_base = int(np.clip(round(ex * 110.0), -14, 14))
        d_pitch = int(np.clip(round(ey * 85.0), -12, 12))
        d_elbow = int(np.clip(round(ey * 35.0), -6, 6))

        nxt = list(cur)
        nxt[0] = int(np.clip(cur[0] + d_base, self.SCAN_BASE_MIN - 100, self.SCAN_BASE_MAX + 100))
        nxt[2] = int(np.clip(cur[2] + d_elbow, 2760, 3100))
        nxt[3] = int(np.clip(cur[3] + d_pitch, 2360, 2780))
        nxt[5] = 2260
        self._safe_write(nxt, s_pos, speed=700, acc=40)
        self.status_note = f"视觉伺服居中中: dx={ex:+.2f}, dy={ey:+.2f}"

    def _tray_carry_target(self, base_override: int) -> list[int]:
        pose = list(self.TRAY_CARRY_POSE)
        pose[0] = int(base_override)
        pose[3] = int(pose[3] + self.scan_pitch_offset)
        pose[5] = int(self._hold_grip_ticks)
        return self._clamp_pose(pose)

    def _step_tray_scanning(self, s_pos: list[int], frame: dict):
        cur = list(self.cmd_pos or s_pos)
        if self._tray_scan_phase == "lift_to_scan":
            target = self._tray_carry_target(cur[0])
            nxt, done = self._move_toward(target, self.SCAN_APPROACH_STEP)
            nxt[5] = self._hold_grip_ticks
            self._safe_write(nxt, s_pos, speed=700, acc=40)
            if done:
                th, tw = self.v5_meta["image_hw"]
                wr_raw = cv2.imdecode(np.frombuffer(frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
                wr_320 = cv2.resize(wr_raw, (tw, th), interpolation=cv2.INTER_AREA)
                has_obj, ratio = verify_object_in_gripper(wr_320, self.target_label)
                if not has_obj:
                    if self._grasp_retry_count < 2:
                        self._grasp_retry_count += 1
                        self._reset_policy_state()
                        self._scan_phase = "move_to_scan"
                        self._scan_target_base = int(round(cur[0]))
                        self._scan_sweeps_done = 0
                        self._scan_lock_streak = 0
                        self.state = "scanning"
                        self.status_note = f"检测到空夹 (爪内目标占比 {ratio*100:.0f}%)，自动重抓第 {self._grasp_retry_count}/2 次..."
                        return
                    self.state = "paused"
                    self.status_note = f"连续多次检测到空夹 (占比 {ratio*100:.0f}%)，已暂停避免空放"
                    return

                self._tray_lock_streak = 0
                if self.use_ws_coarse_guide and self.latest_ws_frame is not None:
                    self._tray_scan_phase = "ws_coarse_pan"
                    self._ws_pan_start_time = time.monotonic()
                    self._ws_pan_ok_streak = 0
                    self.status_note = f"已确认夹住目标 ({ratio*100:.0f}%)！手外粗定托盘左右方向..."
                else:
                    self._tray_scan_phase = "sweep"
                    self.status_note = f"已确认夹住目标 ({ratio*100:.0f}%)！持物俯视扫描托盘..."
            return

        th, tw = self.v5_meta["image_hw"]
        wr_raw = cv2.imdecode(np.frombuffer(frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        wr_320 = cv2.resize(wr_raw, (tw, th), interpolation=cv2.INTER_AREA)
        dest = self._detect_place_target_in_wrist(wr_320)
        dest_zh = self._place_target_zh()
        if dest is not None:
            self.detected_tray_xy = (dest["cx"], dest["cy"])
            self._tray_lock_streak += 1
            if self._tray_lock_streak >= 3:
                self._tray_center_start_time = time.monotonic()
                self._tray_center_ok_streak = 0
                self._tray_center_miss_streak = 0
                self._place_substage = "high_align"
                self._place_aligned_pose = None
                self.state = "tray_centering"
                self.status_note = f"发现 {dest_zh}！持物视觉伺服精细居中对准中..."
                return
            hold = list(cur)
            hold[5] = self._hold_grip_ticks
            self._safe_write(hold, s_pos, speed=700, acc=40)
            return
        else:
            self._tray_lock_streak = 0
            self.detected_tray_xy = None

        if self._tray_scan_phase == "ws_coarse_pan":
            ex_ws, reason = self._ws_coarse_pan_error(for_tray=True)
            elapsed = time.monotonic() - self._ws_pan_start_time
            if ex_ws is None:
                self._tray_scan_phase = "sweep"
                self.status_note = f"手外未见托盘({reason})，转为腕部全范围扫盘..."
                return
            if abs(ex_ws) <= 0.085:
                self._ws_pan_ok_streak += 1
            else:
                self._ws_pan_ok_streak = 0
            if self._ws_pan_ok_streak >= 3 or elapsed >= 3.5:
                self._tray_scan_phase = "radial_sweep"
                self._radial_center_base = int(round(cur[0]))
                self._radial_wp_idx = 0
                self._radial_base_idx = 0
                self.status_note = "手外已对准托盘方向！腕部前后径向扫盘（中→远→近）..."
                return
            sign = 1.0 if self.flip_ws_lr else -1.0
            d_base = int(np.clip(round(sign * ex_ws * 160.0), -22, 22))
            next_base = int(np.clip(cur[0] + d_base, self.TRAY_SCAN_BASE_MIN, self.TRAY_SCAN_BASE_MAX))
            target = self._tray_carry_target(next_base)
            nxt, _ = self._move_toward(target, self.SCAN_APPROACH_STEP)
            nxt[5] = self._hold_grip_ticks
            self._safe_write(nxt, s_pos, speed=700, acc=40)
            self.status_note = f"手外粗定托盘左右: Δx={ex_ws:+.2f} -> base={next_base}"
            return

        if self._tray_scan_phase == "radial_sweep":
            sh, el, pi = self.TRAY_RADIAL_WAYPOINTS[self._radial_wp_idx]
            b_off = self._radial_base_offsets[self._radial_base_idx]
            b_tgt = int(np.clip(self._radial_center_base + b_off, self.TRAY_SCAN_BASE_MIN, self.TRAY_SCAN_BASE_MAX))
            target = self._clamp_pose([b_tgt, sh, el, pi + self.scan_pitch_offset, 2045, self._hold_grip_ticks])
            nxt, done = self._move_toward(target, 18)
            nxt[5] = self._hold_grip_ticks
            self._safe_write(nxt, s_pos, speed=680, acc=40)
            if done:
                self._radial_wp_idx += 1
                if self._radial_wp_idx >= len(self.TRAY_RADIAL_WAYPOINTS):
                    self._radial_wp_idx = 0
                    self._radial_base_idx += 1
                    if self._radial_base_idx >= len(self._radial_base_offsets):
                        self._tray_scan_phase = "sweep"
                        self._tray_scan_sweeps_done = 0
                        self.status_note = "前后扫盘未见托盘，转为全范围左右扫盘..."
                        return
            self.status_note = f"持物前后径向扫盘中 (段 {self._radial_wp_idx+1}/4, 偏置 {b_off:+d})..."
            return

        next_base = int(round(cur[0])) + self._tray_scan_dir * self.TRAY_SCAN_SWEEP_STEP
        if next_base >= self.TRAY_SCAN_BASE_MAX:
            next_base = self.TRAY_SCAN_BASE_MAX
            self._tray_scan_dir = -1
            self._tray_scan_sweeps_done += 1
        elif next_base <= self.TRAY_SCAN_BASE_MIN:
            next_base = self.TRAY_SCAN_BASE_MIN
            self._tray_scan_dir = 1
            self._tray_scan_sweeps_done += 1

        if self._tray_scan_sweeps_done >= 4:
            self.state = "paused"
            self.status_note = "扫描完成未发现托盘，已暂停（保持夹紧）"
            return

        target = self._tray_carry_target(next_base)
        nxt, _ = self._move_toward(target, self.SCAN_APPROACH_STEP)
        nxt[5] = self._hold_grip_ticks
        self._safe_write(nxt, s_pos, speed=700, acc=40)

    def _step_tray_centering(self, s_pos: list[int], frame: dict):
        th, tw = self.v5_meta["image_hw"]
        wr_raw = cv2.imdecode(np.frombuffer(frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        wr_320 = cv2.resize(wr_raw, (tw, th), interpolation=cv2.INTER_AREA)
        is_stack = self.place_target_label != "tray"
        dest_zh = self._place_target_zh()
        dest = self._detect_place_target_in_wrist(wr_320)

        cur = list(self.cmd_pos or s_pos)
        if dest is None:
            self._tray_center_miss_streak += 1
            self._tray_center_ok_streak = 0
            # During close-up mid_refine stacking, the held block may start occluding the target block right underneath!
            if is_stack and self._place_substage == "mid_refine" and self._tray_center_miss_streak >= 6:
                self._tray_place_phase = "lower"
                self._tray_place_base = int(round(cur[0]))
                self._place_aligned_pose = list(cur)
                self._tray_open_wait = 0
                self.state = "tray_placing"
                self.status_note = f"已贴近 {dest_zh} 正上方，保持对准开始轻放叠高高..."
                return
            if self._tray_center_miss_streak >= 14:
                self._tray_scan_phase = "sweep"
                self._tray_scan_sweeps_done = 0
                self._tray_lock_streak = 0
                self.state = "tray_scanning"
                self.status_note = f"{dest_zh} 短暂丢失，继续扫描..."
                return
            cur[5] = self._hold_grip_ticks
            self._safe_write(cur, s_pos, speed=650, acc=35)
            return

        self._tray_center_miss_streak = 0
        cx, cy = float(dest["cx"]), float(dest["cy"])
        self.detected_tray_xy = (cx, cy)

        tgt_cx = self.IBVS_TARGET_CX if is_stack else self.TRAY_TARGET_CX
        tgt_cy = 0.58 if is_stack else self.TRAY_TARGET_CY
        ex = cx - tgt_cx
        ey = cy - tgt_cy
        elapsed = time.monotonic() - self._tray_center_start_time

        if not is_stack:
            # Fast single-stage centering for the large 15cm tray
            if abs(ex) <= self.TRAY_TOL_X and abs(ey) <= self.TRAY_TOL_Y:
                self._tray_center_ok_streak += 1
            else:
                self._tray_center_ok_streak = 0
            if self._tray_center_ok_streak >= 3 or (elapsed >= 3.5 and abs(ex) <= 0.18 and abs(ey) <= 0.20) or elapsed >= 6.0:
                self._tray_place_phase = "lower"
                self._tray_place_base = int(round(cur[0]))
                self._place_aligned_pose = list(cur)
                self._tray_open_wait = 0
                self.state = "tray_placing"
                self.status_note = f"托盘已对准 ({cx:.2f},{cy:.2f})，平滑下降松爪放盘..."
                return
            d_base = int(np.clip(round(ex * 120.0), -16, 16))
            d_pitch = int(np.clip(round(ey * 80.0), -12, 12))
            d_elbow = int(np.clip(round(ey * 35.0), -6, 6))
            nxt = list(cur)
            nxt[0] = int(np.clip(cur[0] + d_base, self.TRAY_SCAN_BASE_MIN - 80, self.TRAY_SCAN_BASE_MAX + 80))
            nxt[2] = int(np.clip(cur[2] + d_elbow, 2720, 3080))
            nxt[3] = int(np.clip(cur[3] + d_pitch, 2360, 2760))
            nxt[5] = self._hold_grip_ticks
            self._safe_write(nxt, s_pos, speed=700, acc=40)
            self.status_note = f"托盘居中对准中: dx={ex:+.2f}, dy={ey:+.2f}"
            return

        # Two-stage precision IBVS for block stacking (high_align -> mid_refine)
        if self._place_substage == "high_align":
            if abs(ex) <= 0.055 and abs(ey) <= 0.065:
                self._tray_center_ok_streak += 1
            else:
                self._tray_center_ok_streak = 0
            if self._tray_center_ok_streak >= 3 or elapsed >= 4.0:
                self._place_substage = "mid_refine"
                self._tray_center_start_time = time.monotonic()
                self._tray_center_ok_streak = 0
                self.status_note = f"高空粗对齐完成！下降至中低空对 {dest_zh} 精细居中..."
                return
            d_base = int(np.clip(round(ex * 105.0), -12, 12))
            d_pitch = int(np.clip(round(ey * 75.0), -10, 10))
            d_elbow = int(np.clip(round(ey * 30.0), -5, 5))
            nxt = list(cur)
            nxt[0] = int(np.clip(cur[0] + d_base, self.TRAY_SCAN_BASE_MIN - 80, self.TRAY_SCAN_BASE_MAX + 80))
            nxt[2] = int(np.clip(cur[2] + d_elbow, 2720, 3080))
            nxt[3] = int(np.clip(cur[3] + d_pitch, 2360, 2780))
            nxt[5] = self._hold_grip_ticks
            self._safe_write(nxt, s_pos, speed=620, acc=35)
            self.status_note = f"叠放高空对齐 {dest_zh}: dx={ex:+.2f}, dy={ey:+.2f}"
        else:
            # mid_refine: gently lower shoulder toward ~2210 while fine-centering to +-0.038!
            if abs(ex) <= 0.038 and abs(ey) <= 0.048 and abs(cur[1] - 2210) <= 35:
                self._tray_center_ok_streak += 1
            else:
                self._tray_center_ok_streak = 0
            if self._tray_center_ok_streak >= 4 or elapsed >= 4.5:
                self._tray_place_phase = "lower"
                self._tray_place_base = int(round(cur[0]))
                self._place_aligned_pose = list(cur)
                self._tray_open_wait = 0
                self.state = "tray_placing"
                self.status_note = f"精细对准 {dest_zh} ({cx:.2f},{cy:.2f})！开始轻放叠高高..."
                return
            d_base = int(np.clip(round(ex * 85.0), -9, 9))
            d_pitch = int(np.clip(round(ey * 65.0), -8, 8))
            d_elbow = int(np.clip(round(ey * 25.0), -4, 4))
            sh_step = int(np.clip(2210 - cur[1], -12, 12))
            nxt = list(cur)
            nxt[0] = int(np.clip(cur[0] + d_base, self.TRAY_SCAN_BASE_MIN - 80, self.TRAY_SCAN_BASE_MAX + 80))
            nxt[1] = cur[1] + sh_step
            nxt[2] = int(np.clip(cur[2] + d_elbow, 2680, 3080))
            nxt[3] = int(np.clip(cur[3] + d_pitch, 2360, 2780))
            nxt[5] = self._hold_grip_ticks
            self._safe_write(nxt, s_pos, speed=520, acc=30)
            self.status_note = f"叠放中低空精对齐 {dest_zh}: dx={ex:+.2f}, dy={ey:+.2f}"

    def _step_tray_placing(self, s_pos: list[int]):
        is_stack = self.place_target_label != "tray"
        dest_zh = self._place_target_zh()

        if is_stack:
            aligned = self._place_aligned_pose or list(self.cmd_pos or s_pos)
            rel_sh = aligned[1] + 145 + int(self.stack_height_offset)
            rel_el = aligned[2] - 40
            rel_pi = aligned[3] + 20
            rel_roll = aligned[4]
        else:
            rel_sh = self.TRAY_RELEASE_SHOULDER + int(self.stack_height_offset)
            rel_el = self.TRAY_RELEASE_ELBOW
            rel_pi = self.TRAY_RELEASE_PITCH
            rel_roll = 2045

        if self._tray_place_phase == "lower":
            target = self._clamp_pose([
                self._tray_place_base,
                rel_sh,
                rel_el,
                rel_pi,
                rel_roll,
                self._hold_grip_ticks,
            ])
            nxt, done = self._move_toward(target, 12 if is_stack else 22)
            nxt[5] = self._hold_grip_ticks
            self._safe_write(nxt, s_pos, speed=420 if is_stack else 650, acc=25 if is_stack else 40)
            if done:
                self._tray_place_phase = "open"
                self._tray_open_wait = 0
                self.status_note = f"到达 {dest_zh} 正上方，缓慢张开夹爪轻放..."
        elif self._tray_place_phase == "open":
            target = self._clamp_pose([
                self._tray_place_base,
                rel_sh,
                rel_el,
                rel_pi,
                rel_roll,
                2360,
            ])
            nxt, done = self._move_toward(target, 16 if is_stack else 45)
            self._safe_write(nxt, s_pos, speed=320 if is_stack else 750, acc=20 if is_stack else 45)
            if done:
                self._tray_open_wait += 1
                if self._tray_open_wait >= (10 if is_stack else 8):
                    self._tray_place_phase = "lift"
                    self.status_note = "已轻放松手，垂直平滑抬起..."
        elif self._tray_place_phase == "lift":
            # Straight vertical lift (base frozen!) so fingers never bump the newly stacked block!
            target = self._tray_carry_target(self._tray_place_base)
            target[5] = 2360
            nxt, done = self._move_toward(target, 18 if is_stack else 24)
            self._safe_write(nxt, s_pos, speed=580 if is_stack else 700, acc=35 if is_stack else 45)
            if done:
                self.state = "paused"
                self.status_note = f"已完成！已将 {OBJECT_LABELS_ZH.get(self.target_label, self.target_label)} 放到 {dest_zh} 上！"

    def tick(self):
        if not self.connected:
            return
        now = time.monotonic()
        if self._last_tick is not None and now > self._last_tick:
            inst_hz = 1.0 / (now - self._last_tick)
            self.loop_hz = inst_hz if self.loop_hz == 0.0 else (0.85 * self.loop_hz + 0.15 * inst_hz)
        self._last_tick = now

        s_pos = self.student.positions()
        wr_frame = self.cam.latest_wrist()
        ws_frame = self.cam.latest_workspace()
        self.student_pos = s_pos
        self.latest_frame = wr_frame
        self.latest_ws_frame = ws_frame

        if now >= self._next_health_time:
            mid = IDS[self._health_idx]
            self._health_idx = (self._health_idx + 1) % len(IDS)
            try:
                t_c = self.student.byte(mid, 63)
                v_v = round(self.student.byte(mid, 62) / 10.0, 1)
                self.student_temps[mid - 1] = t_c
                self.max_temp_c = max(self.student_temps)
                self.min_voltage_v = v_v if self.min_voltage_v == 0.0 else min(self.min_voltage_v, v_v)
                if t_c >= self.TEMP_STOP_C:
                    self.pause()
                    self.error = f"安全暂停：舵机 {mid} 温度达到 {t_c}°C"
            except Exception:
                pass
            self._next_health_time = now + 0.35

        if self.state == "homing":
            nxt, done = self._move_toward(self._home_target(), self.HOME_STEP_TICKS)
            self._safe_write(nxt, s_pos, speed=750, acc=45)
            if done:
                self.state = "paused"
                self.status_note = "已回到 Home 姿态"
        elif self.state == "goto_scan":
            nxt, done = self._move_toward(self._scan_target(), self.SCAN_APPROACH_STEP)
            self._safe_write(nxt, s_pos, speed=750, acc=45)
            if done:
                self.state = "paused"
                self.status_note = "已到达俯视扫描位"
        elif self.state == "scanning":
            self._step_active_search(s_pos, wr_frame)
        elif self.state == "centering":
            self._step_ibvs_centering(s_pos, wr_frame)
        elif self.state == "tray_scanning":
            self._step_tray_scanning(s_pos, wr_frame)
        elif self.state == "tray_centering":
            self._step_tray_centering(s_pos, wr_frame)
        elif self.state == "tray_placing":
            self._step_tray_placing(s_pos)
        elif self.state == "running_v4":
            self.run_elapsed_s = now - self._run_start_time
            if self.run_elapsed_s >= self.max_run_seconds:
                self.state = "paused"
                self.status_note = f"已运行 {self.max_run_seconds:.0f}s 自动暂停"
                return
            desired, _ = self._step_receding_chunk(
                self._step_counter, s_pos, lambda: self._predict_chunk_v4(s_pos, wr_frame, ws_frame)
            )
            self._step_counter += 1
            self._safe_write(desired, s_pos, speed=1100, acc=65)
        elif self.state == "running_v5":
            self.run_elapsed_s = now - self._run_start_time
            if self.run_elapsed_s >= self.max_run_seconds:
                self.state = "paused"
                self.status_note = f"已运行 {self.max_run_seconds:.0f}s 自动暂停"
                return
            desired, wr_vis = self._step_receding_chunk(
                self._step_counter, s_pos, lambda: self._predict_chunk_v5(s_pos, wr_frame)
            )
            self._step_counter += 1
            self._safe_write(desired, s_pos, speed=1100, acc=65)

            if self.movable_tray_mode:
                if s_pos[5] > 2190 or self.run_elapsed_s >= 0.7:
                    self._gripper_seen_open = True
                if self._gripper_seen_open and self.cmd_pos[5] < 2145 and s_pos[5] < 2175:
                    self._grasp_hold_streak += 1
                else:
                    self._grasp_hold_streak = 0
                if self._grasp_hold_streak >= 14:
                    self._hold_grip_ticks = int(max(2015, min(2045, s_pos[5] - 25)))
                    self._tray_scan_phase = "lift_to_scan"
                    self._tray_scan_dir = 1 if s_pos[0] < 2150 else -1
                    self._tray_scan_sweeps_done = 0
                    self._tray_lock_streak = 0
                    self.detected_tray_xy = None
                    self.state = "tray_scanning"
                    self.status_note = "夹爪已闭合，抬起进行爪内验抓与托盘搜索..."
                    return

            if self.run_elapsed_s < 2.5 and s_pos[5] > 2140 and self._rescan_count < 2:
                if not wr_vis:
                    self._early_miss_streak += 1
                else:
                    self._early_miss_streak = 0
                if self._early_miss_streak >= 14:
                    self._rescan_count += 1
                    self._scan_phase = "move_to_scan"
                    self._scan_target_base = int(s_pos[0])
                    self._scan_sweeps_done = 0
                    self._scan_lock_streak = 0
                    self.state = "scanning"
                    self.status_note = f"初期脱锁，自动抬高重新搜索 ({self._rescan_count}/2)..."

    def disconnect(self):
        if self.student is not None:
            for i in IDS:
                try:
                    self.student.set_torque(i, False)
                except Exception:
                    pass
        if self.cam is not None:
            try:
                self.cam.close()
            except Exception:
                pass
        if self.stack is not None:
            try:
                self.stack.close()
            except Exception:
                pass
        self.student = None
        self.cam = None
        self.stack = None
        self.torque_enabled = False
        self.state = "disconnected"
        self.status_note = "已断开"


class UnifiedACTApp:
    """Unified Tkinter GUI with 1-button switch between v5.2 Active Search and v4.5 Dual-View."""

    def __init__(self, root: tk.Tk, v5_ckpt: Path, v4_ckpt: Path, robot_cfg: Path, cam_cfg: Path, initial_mode: str):
        self.root = root
        self.root.title("ACT 统一实机控制台（v5.2 免标定搜索 ⇄ v4.5 固定双视角）")
        self.root.geometry("1380x780")
        self.root.configure(bg="#111827")

        self.runner = UnifiedACTRunner(v5_ckpt, v4_ckpt, initial_mode=initial_mode)
        self.robot_cfg_path = str(robot_cfg)
        self.cam_cfg_path = str(cam_cfg)
        self.cmd_q: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()

        self._photo = None
        self._ws_photo = None
        self._last_canvas_size = (640, 480)
        self._last_ws_canvas_size = (480, 360)
        self._last_detected_objs: list[dict] = []
        self._last_ws_detected_objs: list[dict] = []

        # Built-in GIF recorder & screenshot state
        self._gif_recording = False
        self._gif_frames: list[np.ndarray] = []
        self._gif_start_t = 0.0
        self._gif_last_cap_t = 0.0
        self._gif_max_sec = 45.0
        self._gif_saving = False
        self._last_wr_annot_bgr: np.ndarray | None = None
        self._last_ws_annot_bgr: np.ndarray | None = None

        self._build_ui()
        self.root.bind("<space>", self._on_space)
        self.root.bind("<Escape>", lambda e: self.cmd_q.put(("pause", None)))
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.worker = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker.start()
        self._schedule_ui_refresh()
        self.cmd_q.put(("connect", None))

    def _build_ui(self):
        top = tk.Frame(self.root, bg="#1f2937", padx=12, pady=8)
        top.pack(fill=tk.X)
        tk.Label(
            top,
            text="ACT 统一实机控制台",
            fg="#f9fafb",
            bg="#1f2937",
            font=("PingFang SC", 15, "bold"),
        ).pack(side=tk.LEFT)

        self.btn_mode = tk.Button(
            top,
            text="",
            fg="#111827",
            font=("PingFang SC", 12, "bold"),
            relief=tk.FLAT,
            padx=14,
            pady=4,
            command=self._toggle_mode,
        )
        self.btn_mode.pack(side=tk.LEFT, padx=18)

        self.btn_gif = tk.Button(
            top,
            text="🎬 录制 GIF",
            bg="#e5e7eb",
            fg="#111827",
            font=("PingFang SC", 11, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=4,
            command=self._toggle_gif_record,
        )
        self.btn_gif.pack(side=tk.LEFT, padx=4)

        self.btn_shot = tk.Button(
            top,
            text="📷 截屏",
            bg="#e5e7eb",
            fg="#111827",
            font=("PingFang SC", 11, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=4,
            command=self._take_window_screenshot,
        )
        self.btn_shot.pack(side=tk.LEFT, padx=4)

        self.lbl_state = tk.Label(
            top,
            text="连接中...",
            fg="#34d399",
            bg="#1f2937",
            font=("PingFang SC", 13, "bold"),
        )
        self.lbl_state.pack(side=tk.RIGHT)

        main = tk.Frame(self.root, bg="#111827", padx=10, pady=8)
        main.pack(fill=tk.BOTH, expand=True)

        views = tk.Frame(main, bg="#111827")
        views.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        left = tk.Frame(views, bg="#0b1220", bd=1, relief=tk.SOLID)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        tk.Label(
            left,
            text="手腕相机视角（v5.2 主控 / v4.5 辅助）",
            fg="#93c5fd",
            bg="#0b1220",
            font=("PingFang SC", 11),
            pady=4,
        ).pack(fill=tk.X)
        self.canvas = tk.Canvas(left, bg="#030712", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        mid = tk.Frame(views, bg="#0b1220", bd=1, relief=tk.SOLID)
        mid.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(6, 0))
        self.lbl_ws_title = tk.Label(
            mid,
            text="手外相机视角（点击物体直接选定/搜抓）",
            fg="#fde68a",
            bg="#0b1220",
            font=("PingFang SC", 11),
            pady=4,
        )
        self.lbl_ws_title.pack(fill=tk.X)
        self.ws_canvas = tk.Canvas(mid, bg="#030712", highlightthickness=0, cursor="crosshair")
        self.ws_canvas.pack(fill=tk.BOTH, expand=True)
        self.ws_canvas.bind("<Button-1>", self._on_ws_canvas_click)

        right = tk.Frame(main, bg="#1f2937", width=360, padx=12, pady=10)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        tk.Label(right, text="1. 选择目标物体", fg="#f3f4f6", bg="#1f2937", font=("PingFang SC", 12, "bold")).pack(
            anchor=tk.W, pady=(0, 5)
        )
        btn_grid = tk.Frame(right, bg="#1f2937")
        btn_grid.pack(fill=tk.X, pady=(0, 6))
        self.obj_buttons: dict[str, tk.Button] = {}
        obj_order = [
            ("red_cube", "🔴 红色小方块", "#dc2626"),
            ("red_cylinder", "🔴 红色圆柱", "#ef4444"),
            ("yellow_cube", "🟡 黄色小方块", "#d97706"),
            ("brown_cube", "🟤 棕色小方块", "#57534e"),
            ("blue_cube", "🔵 浅蓝大方块", "#0284c7"),
            ("blue_bar", "🟦 浅蓝长方体", "#0369a1"),
        ]
        for idx, (lbl, text, color) in enumerate(obj_order):
            b = tk.Button(
                btn_grid,
                text=text,
                bg=color,
                fg="#111827",
                font=("PingFang SC", 11, "bold"),
                relief=tk.FLAT,
                pady=5,
                command=lambda l=lbl: self._select_label(l),
            )
            b.grid(row=idx // 2, column=idx % 2, sticky="ew", padx=3, pady=2)
            self.obj_buttons[lbl] = b
        btn_grid.columnconfigure(0, weight=1)
        btn_grid.columnconfigure(1, weight=1)

        cmd_row = tk.Frame(right, bg="#1f2937")
        cmd_row.pack(fill=tk.X, pady=(0, 6))
        self.entry_cmd = tk.Entry(cmd_row, bg="#111827", fg="#f9fafb", insertbackground="#ffffff", font=("PingFang SC", 10))
        self.entry_cmd.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.entry_cmd.insert(0, "把黄方块叠在蓝方块上")
        self.entry_cmd.bind("<Return>", lambda e: self._on_cmd_submit())
        tk.Button(
            cmd_row,
            text="执行指令",
            bg="#2563eb",
            fg="#111827",
            font=("PingFang SC", 10, "bold"),
            relief=tk.FLAT,
            padx=8,
            command=self._on_cmd_submit,
        ).pack(side=tk.RIGHT)

        place_row = tk.Frame(right, bg="#1f2937")
        place_row.pack(fill=tk.X, pady=(0, 6))
        tk.Label(place_row, text="放置/叠放目标:", fg="#e9d5ff", bg="#1f2937", font=("PingFang SC", 10, "bold")).pack(side=tk.LEFT)
        self._place_choices = [
            ("tray", "🟣 花纹托盘 (默认放盘)"),
            ("blue_cube", "🔵 浅蓝大方块 (推荐叠高高)"),
            ("blue_bar", "🟦 浅蓝长方体 (叠高高)"),
            ("red_cube", "🔴 红色小方块 (叠高高)"),
            ("red_cylinder", "🔴 红色圆柱 (叠高高)"),
            ("yellow_cube", "🟡 黄色小方块 (叠高高)"),
            ("brown_cube", "🟤 棕色小方块 (叠高高)"),
        ]
        self.place_var = tk.StringVar(value=self._place_choices[0][1])
        self.cmb_place = ttk.Combobox(
            place_row,
            textvariable=self.place_var,
            values=[zh for _, zh in self._place_choices],
            state="readonly",
            font=("PingFang SC", 10),
        )
        self.cmb_place.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(6, 0))
        self.cmb_place.bind("<<ComboboxSelected>>", self._on_place_selected)

        tk.Label(right, text="2. 执行与姿态控制", fg="#f3f4f6", bg="#1f2937", font=("PingFang SC", 12, "bold")).pack(
            anchor=tk.W, pady=(2, 5)
        )
        self.btn_start = tk.Button(
            right,
            text="开始执行 (Space)",
            bg="#10b981",
            fg="#052e16",
            font=("PingFang SC", 13, "bold"),
            relief=tk.FLAT,
            pady=9,
            command=lambda: self.cmd_q.put(("start_task", None)),
        )
        self.btn_start.pack(fill=tk.X, pady=(0, 6))

        row2 = tk.Frame(right, bg="#1f2937")
        row2.pack(fill=tk.X, pady=(0, 5))
        tk.Button(
            row2,
            text="直达俯视扫描位",
            bg="#0ea5e9",
            fg="#111827",
            font=("PingFang SC", 11, "bold"),
            relief=tk.FLAT,
            pady=5,
            command=lambda: self.cmd_q.put(("goto_scan", None)),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(
            row2,
            text="回 Home 姿态",
            bg="#4b5563",
            fg="#111827",
            font=("PingFang SC", 11, "bold"),
            relief=tk.FLAT,
            pady=5,
            command=lambda: self.cmd_q.put(("go_home", None)),
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        row3 = tk.Frame(right, bg="#1f2937")
        row3.pack(fill=tk.X, pady=(0, 6))
        tk.Button(
            row3,
            text="暂停保持 (Esc)",
            bg="#f59e0b",
            fg="#111827",
            font=("PingFang SC", 11, "bold"),
            relief=tk.FLAT,
            pady=5,
            command=lambda: self.cmd_q.put(("pause", None)),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(
            row3,
            text="安全卸力（请托住臂）",
            bg="#dc2626",
            fg="#b91c1c",
            font=("PingFang SC", 11, "bold"),
            relief=tk.FLAT,
            pady=5,
            command=self._confirm_relax,
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        # v5.2 specific options panel
        self.v5_opts = tk.Frame(right, bg="#1f2937")
        self.v5_opts.pack(fill=tk.X, pady=(0, 4))

        pitch_row = tk.Frame(self.v5_opts, bg="#1f2937")
        pitch_row.pack(fill=tk.X, pady=(0, 2))
        tk.Label(pitch_row, text="俯视微调(+低头):", fg="#d1d5db", bg="#1f2937", font=("PingFang SC", 9)).pack(side=tk.LEFT)
        self.pitch_var = tk.IntVar(value=0)
        tk.Scale(
            pitch_row,
            from_=-200,
            to=300,
            orient=tk.HORIZONTAL,
            variable=self.pitch_var,
            bg="#1f2937",
            fg="#f9fafb",
            highlightthickness=0,
            length=170,
            command=lambda v: setattr(self.runner, "scan_pitch_offset", int(float(v))),
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True)

        stack_row = tk.Frame(self.v5_opts, bg="#1f2937")
        stack_row.pack(fill=tk.X, pady=(0, 2))
        tk.Label(stack_row, text="轻放高度(+更低):", fg="#e9d5ff", bg="#1f2937", font=("PingFang SC", 9)).pack(side=tk.LEFT)
        self.stack_h_var = tk.IntVar(value=0)
        tk.Scale(
            stack_row,
            from_=-150,
            to=150,
            orient=tk.HORIZONTAL,
            variable=self.stack_h_var,
            bg="#1f2937",
            fg="#f9fafb",
            highlightthickness=0,
            length=170,
            command=lambda v: setattr(self.runner, "stack_height_offset", int(float(v))),
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True)

        self.movable_tray_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            self.v5_opts,
            text="启用「可移动托盘」搜盘放盘 + 空夹重抓",
            variable=self.movable_tray_var,
            bg="#1f2937",
            fg="#c4b5fd",
            selectcolor="#111827",
            activebackground="#1f2937",
            activeforeground="#e9d5ff",
            font=("PingFang SC", 10, "bold"),
            command=lambda: setattr(self.runner, "movable_tray_mode", bool(self.movable_tray_var.get())),
        ).pack(anchor=tk.W)

        self.ws_guide_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            self.v5_opts,
            text="启用「手外粗定左右 + 腕部前后扫」",
            variable=self.ws_guide_var,
            bg="#1f2937",
            fg="#fde68a",
            selectcolor="#111827",
            activebackground="#1f2937",
            activeforeground="#fef3c7",
            font=("PingFang SC", 10, "bold"),
            command=lambda: setattr(self.runner, "use_ws_coarse_guide", bool(self.ws_guide_var.get())),
        ).pack(anchor=tk.W)

        self.flip_ws_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            self.v5_opts,
            text="翻转手外左右方向（若相机摆在臂后）",
            variable=self.flip_ws_var,
            bg="#1f2937",
            fg="#9ca3af",
            selectcolor="#111827",
            activebackground="#1f2937",
            activeforeground="#e5e7eb",
            font=("PingFang SC", 9),
            command=lambda: setattr(self.runner, "flip_ws_lr", bool(self.flip_ws_var.get())),
        ).pack(anchor=tk.W)

        tk.Label(right, text="3. 实时状态", fg="#f3f4f6", bg="#1f2937", font=("PingFang SC", 12, "bold")).pack(
            anchor=tk.W, pady=(4, 3)
        )
        self.lbl_note = tk.Label(
            right,
            text="初始化中...",
            fg="#fde68a",
            bg="#111827",
            font=("PingFang SC", 10),
            wraplength=330,
            justify=tk.LEFT,
            padx=8,
            pady=6,
        )
        self.lbl_note.pack(fill=tk.X, pady=(0, 6))

        self.lbl_metrics = tk.Label(
            right,
            text="Loop: -- Hz | Infer: -- ms\nTemp: -- °C | Volt: -- V",
            fg="#d1d5db",
            bg="#111827",
            font=("Menlo", 10),
            justify=tk.LEFT,
            padx=8,
            pady=5,
        )
        self.lbl_metrics.pack(fill=tk.X, pady=(0, 6))

        self.lbl_joints = tk.Label(
            right,
            text="关节读数：等待连接...",
            fg="#9ca3af",
            bg="#111827",
            font=("Menlo", 10),
            justify=tk.LEFT,
            padx=8,
            pady=5,
        )
        self.lbl_joints.pack(fill=tk.X)

        self._highlight_selected("yellow_cube")
        self._sync_mode_widgets()

    def _toggle_mode(self):
        nxt = MODE_V4 if self.runner.mode == MODE_V5 else MODE_V5
        self.cmd_q.put(("switch_mode", nxt))

    def _toggle_gif_record(self):
        if self._gif_saving:
            return
        if not self._gif_recording:
            self._gif_frames = []
            self._gif_start_t = time.monotonic()
            self._gif_last_cap_t = 0.0
            self._gif_recording = True
            self.btn_gif.configure(text="⏹ 停止并保存 GIF (0.0s)", fg="#b91c1c")
            self.runner.status_note = "正在录制动图 GIF（10fps），完成抓放后再次点击按钮保存..."
        else:
            self._finish_gif_record()

    def _finish_gif_record(self):
        self._gif_recording = False
        frames = list(self._gif_frames)
        self._gif_frames = []
        if len(frames) < 3:
            self.btn_gif.configure(text="🎬 录制 GIF", fg="#111827")
            self.runner.status_note = "录制帧数过少，已取消保存 GIF"
            return
        self._gif_saving = True
        self.btn_gif.configure(text="⏳ 正在编码 GIF...", fg="#111827")
        self.runner.status_note = f"正在后台编码 {len(frames)} 帧 GIF，请稍候..."

        def _encode():
            try:
                from PIL import Image
                media_dir = ROOT / "docs" / "media"
                media_dir.mkdir(parents=True, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                out_ts = media_dir / f"grasp_demo_{ts}.gif"
                out_latest = media_dir / "grasp_demo.gif"
                pil_frames = [
                    Image.fromarray(f).quantize(colors=128, method=Image.Quantize.MEDIANCUT)
                    for f in frames
                ]
                pil_frames[0].save(
                    out_ts,
                    save_all=True,
                    append_images=pil_frames[1:],
                    duration=100,
                    loop=0,
                    optimize=True,
                )
                import shutil
                shutil.copy2(out_ts, out_latest)
                mb = out_ts.stat().st_size / (1024 * 1024)
                self.runner.status_note = f"GIF 已保存：{out_latest.relative_to(ROOT)} ({len(frames)} 帧, {mb:.2f} MB)"
            except Exception as exc:
                self.runner.error = f"保存 GIF 失败: {exc}"
            finally:
                self._gif_saving = False
                self.root.after(0, lambda: self.btn_gif.configure(text="🎬 录制 GIF", fg="#111827"))

        threading.Thread(target=_encode, daemon=True).start()

    def _take_window_screenshot(self):
        media_dir = ROOT / "docs" / "media"
        media_dir.mkdir(parents=True, exist_ok=True)
        tag = "v5" if self.runner.mode == MODE_V5 else "v4"
        out_path = media_dir / f"gui_unified_{tag}.png"
        comp = self._build_composite_rgb(high_res=True)
        if comp is not None:
            cv2.imwrite(str(out_path), cv2.cvtColor(comp, cv2.COLOR_RGB2BGR))
            self.runner.status_note = f"高清双视角截图已保存：{out_path.relative_to(ROOT)}"
        else:
            self.runner.status_note = "尚无相机画面，无法截屏"

    def _build_composite_rgb(self, high_res: bool = False) -> np.ndarray | None:
        if self._last_wr_annot_bgr is None:
            return None
        tw, th = (640, 480) if high_res else (320, 240)
        wr = cv2.resize(self._last_wr_annot_bgr, (tw, th), interpolation=cv2.INTER_AREA)
        if self._last_ws_annot_bgr is not None:
            ws = cv2.resize(self._last_ws_annot_bgr, (tw, th), interpolation=cv2.INTER_AREA)
            body = np.hstack([wr, ws])
        else:
            body = wr
        bw = body.shape[1]
        bar_h = 40 if high_res else 28
        bar = np.full((bar_h, bw, 3), (31, 41, 55), dtype=np.uint8)
        mode_s = "v5.2 Uncalibrated Active Search" if self.runner.mode == MODE_V5 else "v4.5 Dual-View ACT"
        label_s = f"{mode_s} | Target: {self.runner.target_label} | State: {self.runner.state}"
        font_scale = 0.72 if high_res else 0.48
        ty = 27 if high_res else 19
        cv2.putText(bar, label_s, (12, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (240, 248, 255), 1, cv2.LINE_AA)
        comp_bgr = np.vstack([bar, body])
        return cv2.cvtColor(comp_bgr, cv2.COLOR_BGR2RGB)

    def _sync_mode_widgets(self):
        if self.runner.mode == MODE_V5:
            self.btn_mode.configure(text="模式：v5.2 免标定主动搜索（点击切 v4.5）", bg="#a7f3d0")
            self.btn_start.configure(text="开始主动搜索并抓取 (Space)")
            self.lbl_ws_title.configure(text="手外相机粗引导（免标定，仅定左右；点物体直接搜抓）")
            if not self.v5_opts.winfo_ismapped():
                self.v5_opts.pack(fill=tk.X, pady=(0, 4), before=self.lbl_note.master.winfo_children()[-4])
        else:
            self.btn_mode.configure(text="模式：v4.5 固定双视角直抓（点击切 v5.2）", bg="#bfdbfe")
            self.btn_start.configure(text="开始双视角直接抓放 (Space)")
            self.lbl_ws_title.configure(text="手外相机主视角（固定双视角：点物体直接锁定直抓）")
            if self.v5_opts.winfo_ismapped():
                self.v5_opts.pack_forget()

    def _highlight_selected(self, label: str):
        for lbl, btn in self.obj_buttons.items():
            btn.configure(bd=3 if lbl == label else 0, relief=tk.SOLID if lbl == label else tk.FLAT)

    def _select_label(self, label: str):
        self._highlight_selected(label)
        self.cmd_q.put(("set_label", label))

    def _on_place_selected(self, event=None):
        val = self.place_var.get()
        for key, zh in self._place_choices:
            if zh == val:
                self.cmd_q.put(("set_place_label", key))
                return

    def _set_place_ui(self, label: str):
        for key, zh in self._place_choices:
            if key == label:
                self.place_var.set(zh)
                break
        self.cmd_q.put(("set_place_label", label))

    def _on_cmd_submit(self):
        text = self.entry_cmd.get().strip()
        pick_lbl, place_lbl = parse_command_to_pick_place(text)
        if pick_lbl is None:
            messagebox.showwarning("无法识别指令", f"未能从「{text}」解析抓取目标，请输入如：把黄方块叠在蓝方块上 / 抓红圆柱")
            return
        self._highlight_selected(pick_lbl)
        self.cmd_q.put(("set_label", pick_lbl))
        if place_lbl is not None:
            self._set_place_ui(place_lbl)
        self.cmd_q.put(("start_task", None))

    def _on_space(self, event):
        if self.root.focus_get() == self.entry_cmd:
            return
        if self.runner.state in ("running_v4", "running_v5", "scanning", "centering", "tray_scanning", "tray_centering", "tray_placing"):
            self.cmd_q.put(("pause", None))
        else:
            self.cmd_q.put(("start_task", None))

    def _on_canvas_click(self, event):
        if not self.runner.connected or not self._last_detected_objs or self.runner.mode != MODE_V5:
            return
        cw, ch = self._last_canvas_size
        ox = (self.canvas.winfo_width() - cw) * 0.5
        oy = (self.canvas.winfo_height() - ch) * 0.5
        nx = (event.x - ox) / max(1.0, cw)
        ny = (event.y - oy) / max(1.0, ch)
        if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            return
        obj = pick_object_near_point(self._last_detected_objs, nx, ny, max_dist=0.18)
        if obj is not None:
            self._highlight_selected(obj["label"])
            self.cmd_q.put(("direct_click_grasp", obj))

    def _on_ws_canvas_click(self, event):
        if not self.runner.connected or not self._last_ws_detected_objs:
            return
        cw, ch = self._last_ws_canvas_size
        ox = (self.ws_canvas.winfo_width() - cw) * 0.5
        oy = (self.ws_canvas.winfo_height() - ch) * 0.5
        nx = (event.x - ox) / max(1.0, cw)
        ny = (event.y - oy) / max(1.0, ch)
        if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            return
        obj = pick_object_near_point(self._last_ws_detected_objs, nx, ny, max_dist=0.18)
        if obj is not None:
            self._highlight_selected(obj["label"])
            if self.runner.mode == MODE_V4:
                self.cmd_q.put(("select_v4_obj", obj))
            else:
                self.runner._ws_click_xy = (float(obj["cx"]), float(obj["cy"]))
                self.cmd_q.put(("set_label", obj["label"]))
                self.cmd_q.put(("start_task", None))

    def _confirm_relax(self):
        if messagebox.askyesno("安全卸力确认", "请先用手托住黑臂或让其平稳落在桌面上，再确认卸力！\n确定关闭全部舵机力矩吗？"):
            self.cmd_q.put(("relax", None))

    def _worker_loop(self):
        period = 1.0 / self.runner.INFER_HZ
        while not self.stop_event.is_set():
            t0 = time.monotonic()
            while True:
                try:
                    cmd, arg = self.cmd_q.get_nowait()
                except queue.Empty:
                    break
                try:
                    if cmd == "connect":
                        self.runner.connect(self.robot_cfg_path, self.cam_cfg_path)
                    elif cmd == "switch_mode":
                        self.runner.switch_mode(arg)
                    elif cmd == "set_label":
                        self.runner.set_target_label(arg)
                    elif cmd == "set_place_label":
                        self.runner.set_place_target_label(arg)
                    elif cmd == "select_v4_obj":
                        self.runner.select_v4_object(arg)
                    elif cmd == "go_home":
                        self.runner.go_home()
                    elif cmd == "goto_scan":
                        self.runner.goto_scan_pose()
                    elif cmd == "start_task":
                        self.runner.start_task(direct_wrist_obj=None)
                    elif cmd == "direct_click_grasp":
                        self.runner.start_task(direct_wrist_obj=arg)
                    elif cmd == "pause":
                        self.runner.pause()
                    elif cmd == "relax":
                        self.runner.relax_torque()
                except Exception as exc:
                    self.runner.error = str(exc)
            try:
                if self.runner.connected:
                    self.runner.tick()
            except Exception as exc:
                self.runner.error = str(exc)
                self.runner.pause()
            dt = time.monotonic() - t0
            if dt < period:
                time.sleep(period - dt)
        self.runner.disconnect()

    def _schedule_ui_refresh(self):
        if self.stop_event.is_set():
            return
        self._refresh_ui()
        self.root.after(50, self._schedule_ui_refresh)

    def _refresh_ui(self):
        r = self.runner
        self._sync_mode_widgets()
        state_map = {
            "disconnected": ("未连接", "#9ca3af"),
            "preview": ("预览模式（未上力）", "#60a5fa"),
            "homing": ("回 Home 中...", "#fbbf24"),
            "goto_scan": ("前往俯视位...", "#38bdf8"),
            "scanning": ("主动搜索物体中...", "#f59e0b"),
            "centering": ("物体视觉伺服居中...", "#38bdf8"),
            "running_v5": (f"v5.2 纯腕部抓取中 ({r.run_elapsed_s:.1f}s)", "#34d399"),
            "running_v4": (f"v4.5 双视角直抓中 ({r.run_elapsed_s:.1f}s)", "#60a5fa"),
            "tray_scanning": (f"持物搜索 {r._place_target_zh()} 中...", "#c084fc"),
            "tray_centering": (f"精细居中 {r._place_target_zh()} 中...", "#e879f9"),
            "tray_placing": (f"轻放至 {r._place_target_zh()} 中...", "#4ade80"),
            "paused": ("已暂停（保持力矩）", "#fbbf24"),
        }
        st_txt, st_col = state_map.get(r.state, (r.state, "#ffffff"))
        self.lbl_state.configure(text=st_txt, fg=st_col)
        note = r.error if r.error else r.status_note
        self.lbl_note.configure(text=note, fg="#fca5a5" if r.error else "#fde68a")

        mode_short = "v5.2 免标定" if r.mode == MODE_V5 else "v4.5 双视角"
        det_name = get_detector_backend_name()
        self.lbl_metrics.configure(
            text=f"Mode: {mode_short} | Det: {det_name}\n"
            f"Loop: {r.loop_hz:4.1f} Hz | ACT: {r.infer_ms:4.1f} ms | {r.max_temp_c:2d}°C {r.min_voltage_v:3.1f}V\n"
            f"Task: {OBJECT_LABELS_ZH.get(r.target_label, r.target_label)} -> {r._place_target_zh()}"
        )
        if r.student_pos:
            lines = [f"{name}: {val:4d}" for name, val in zip(JOINT_NAMES, r.student_pos)]
            self.lbl_joints.configure(text="\n".join(lines))

        frame = r.latest_frame
        if frame is not None:
            bgr = cv2.imdecode(np.frombuffer(frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is not None:
                h, w = bgr.shape[:2]
                objs = detect_objects(bgr, is_workspace=False)
                self._last_detected_objs = objs
                for o in objs:
                    x, y, bw, bh = o["bbox_px"]
                    is_sel = o["label"] == r.target_label
                    col = (0, 255, 0) if is_sel else (255, 220, 80)
                    cv2.rectangle(bgr, (x, y), (x + bw, y + bh), col, 2 if is_sel else 1)
                    cv2.putText(bgr, o["label"], (x, max(14, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
                if r.mode == MODE_V5 and r.state in ("scanning", "centering", "goto_scan"):
                    sx, sy = int(r.IBVS_TARGET_CX * w), int(r.IBVS_TARGET_CY * h)
                    rx, ry = int(r.IBVS_TOL_X * w), int(r.IBVS_TOL_Y * h)
                    cv2.rectangle(bgr, (sx - rx, sy - ry), (sx + rx, sy + ry), (255, 255, 0), 1)
                    cv2.drawMarker(bgr, (sx, sy), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 14, 1)
                if r.mode == MODE_V5 and r.state in ("tray_scanning", "tray_centering", "preview", "goto_scan", "paused"):
                    tray_det = detect_tray_in_wrist(cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_AREA))
                    if tray_det is not None:
                        tx, ty, tbw, tbh = tray_det["bbox_px"]
                        sx_s, sy_s = w / 320.0, h / 240.0
                        x1, y1 = int(tx * sx_s), int(ty * sy_s)
                        x2, y2 = int((tx + tbw) * sx_s), int((ty + tbh) * sy_s)
                        cv2.rectangle(bgr, (x1, y1), (x2, y2), (255, 0, 255), 2)
                        tcx, tcy = int(tray_det["cx"] * w), int(tray_det["cy"] * h)
                        cv2.drawMarker(bgr, (tcx, tcy), (255, 0, 255), cv2.MARKER_DIAMOND, 16, 2)
                        cv2.putText(bgr, "TRAY", (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2, cv2.LINE_AA)
                if r.mode == MODE_V5 and r.state in ("tray_scanning", "tray_centering"):
                    sx, sy = int(r.TRAY_TARGET_CX * w), int(r.TRAY_TARGET_CY * h)
                    rx, ry = int(r.TRAY_TOL_X * w), int(r.TRAY_TOL_Y * h)
                    cv2.rectangle(bgr, (sx - rx, sy - ry), (sx + rx, sy + ry), (255, 0, 255), 1)
                if r.detected_wr_xy is not None:
                    px, py = int(r.detected_wr_xy[0] * w), int(r.detected_wr_xy[1] * h)
                    cv2.circle(bgr, (px, py), 24, (0, 255, 0), 3)
                    cv2.drawMarker(bgr, (px, py), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)

                self._last_wr_annot_bgr = bgr
                avail_w = max(320, self.canvas.winfo_width())
                avail_h = max(240, self.canvas.winfo_height())
                dw, dh = fit_size(w, h, avail_w, avail_h)
                self._last_canvas_size = (dw, dh)
                disp = cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA)
                ok, ppm = cv2.imencode(".ppm", disp)
                if ok:
                    self._photo = tk.PhotoImage(data=ppm.tobytes())
                    self.canvas.delete("all")
                    self.canvas.create_image(avail_w // 2, avail_h // 2, image=self._photo, anchor=tk.CENTER)

        ws_frame = r.latest_ws_frame
        if ws_frame is not None:
            ws_bgr = cv2.imdecode(np.frombuffer(ws_frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
            if ws_bgr is not None:
                wh, ww = ws_bgr.shape[:2]
                mask_plate = r.mode == MODE_V4
                ws_objs = detect_objects(ws_bgr, is_workspace=True, mask_fixed_plate=mask_plate)
                self._last_ws_detected_objs = ws_objs
                for o in ws_objs:
                    x, y, bw, bh = o["bbox_px"]
                    is_sel = o["label"] == r.target_label
                    col = (0, 255, 0) if is_sel else (255, 220, 80)
                    cv2.rectangle(ws_bgr, (x, y), (x + bw, y + bh), col, 2 if is_sel else 1)
                    cv2.putText(ws_bgr, o["label"], (x, max(14, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
                if r.mode == MODE_V4 and r.detected_ws_xy is not None:
                    px, py = int(r.detected_ws_xy[0] * ww), int(r.detected_ws_xy[1] * wh)
                    cv2.circle(ws_bgr, (px, py), 24, (0, 255, 0), 3)
                    cv2.drawMarker(ws_bgr, (px, py), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
                if r.mode == MODE_V5:
                    ws_320 = cv2.resize(ws_bgr, (320, 240), interpolation=cv2.INTER_AREA)
                    ws_tray = detect_tray_in_workspace(ws_320)
                    if ws_tray is not None:
                        tx, ty, tbw, tbh = ws_tray["bbox_px"]
                        sx_s, sy_s = ww / 320.0, wh / 240.0
                        x1, y1 = int(tx * sx_s), int(ty * sy_s)
                        x2, y2 = int((tx + tbw) * sx_s), int((ty + tbh) * sy_s)
                        cv2.rectangle(ws_bgr, (x1, y1), (x2, y2), (255, 0, 255), 2)
                        cv2.putText(ws_bgr, "TRAY", (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2, cv2.LINE_AA)
                    arm_tip = detect_arm_tip_in_workspace(ws_320)
                    if arm_tip is not None:
                        ax, ay = int(arm_tip[0] * ww), int(arm_tip[1] * wh)
                        cv2.line(ws_bgr, (ax, 0), (ax, wh), (0, 165, 255), 1)
                        cv2.drawMarker(ws_bgr, (ax, ay), (0, 165, 255), cv2.MARKER_CROSS, 18, 2)
                        cv2.putText(ws_bgr, "ARM", (ax + 6, max(18, ay - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2, cv2.LINE_AA)

                self._last_ws_annot_bgr = ws_bgr
                ws_aw = max(240, self.ws_canvas.winfo_width())
                ws_ah = max(200, self.ws_canvas.winfo_height())
                dw, dh = fit_size(ww, wh, ws_aw, ws_ah)
                self._last_ws_canvas_size = (dw, dh)
                disp_ws = cv2.resize(ws_bgr, (dw, dh), interpolation=cv2.INTER_AREA)
                ok2, ppm2 = cv2.imencode(".ppm", disp_ws)
                if ok2:
                    self._ws_photo = tk.PhotoImage(data=ppm2.tobytes())
                    self.ws_canvas.delete("all")
                    self.ws_canvas.create_image(ws_aw // 2, ws_ah // 2, image=self._ws_photo, anchor=tk.CENTER)

        if self._gif_recording:
            now_m = time.monotonic()
            elapsed = now_m - self._gif_start_t
            self.btn_gif.configure(text=f"⏹ 停止并保存 GIF ({elapsed:.1f}s)")
            if now_m - self._gif_last_cap_t >= 0.10:
                comp_rgb = self._build_composite_rgb()
                if comp_rgb is not None:
                    self._gif_frames.append(comp_rgb)
                    self._gif_last_cap_t = now_m
            if elapsed >= self._gif_max_sec:
                self._finish_gif_record()

    def _on_close(self):
        if self.runner.torque_enabled:
            if not messagebox.askyesno("退出确认", "黑臂当前仍带力矩，退出会自动卸力。请先托住机械臂，确认退出？"):
                return
        self.stop_event.set()
        if self.worker is not None:
            self.worker.join(timeout=2.0)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Unified Dual-Mode ACT Real-Robot Console (v5.2 <-> v4.5).")
    parser.add_argument("--mode", choices=(MODE_V5, MODE_V4), default=MODE_V5)
    parser.add_argument("--v5-checkpoint", type=Path, default=ROOT / "runs/teleop_act_v5_wrist_delta/checkpoints/best")
    parser.add_argument("--v4-checkpoint", type=Path, default=ROOT / "runs/teleop_act_v4_color_agnostic/checkpoints/best")
    parser.add_argument("--robot-config", type=Path, default=ROOT / "configs/robot.teleop.local.json")
    parser.add_argument("--camera-config", type=Path, default=ROOT / "configs/cameras.teleop.local.json")
    args = parser.parse_args()

    root = tk.Tk()
    UnifiedACTApp(root, args.v5_checkpoint, args.v4_checkpoint, args.robot_config, args.camera_config, args.mode)
    root.mainloop()


if __name__ == "__main__":
    main()
