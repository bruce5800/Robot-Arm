#!/usr/bin/env python3
"""ACT v5 Wrist-Only Active Search + 20Hz Closed-Loop Grasp & Place Real-Robot GUI.

Completely independent of any external workspace camera:
  Phase 1 (Active Search): Moves to an overhead scan pose aligned with training handover
      distribution and smoothly sweeps the base joint until the wrist camera locks onto
      the requested target object.
  Phase 2 (Wrist-Only ACT): Hands over seamlessly to the single-camera Wrist-Only ACT
      policy (with bright-green Visual Prompt) to approach, align, grasp, and place onto
      the left tray. Includes early drop-out auto-rescan protection.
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
    detect_objects,
    draw_visual_prompt,
    pick_object_by_label,
    pick_object_near_point,
)

JOINT_NAMES = ("1 底座", "2 肩部", "3 肘部", "4 腕俯仰", "5 腕旋转", "6 夹爪")

# Exact per-label canonical shape_hint means from training distribution
CANONICAL_SHAPE_HINT = {
    "red_cube": (0.0548, 0.4767),
    "red_cylinder": (0.0621, 0.3831),
    "yellow_cube": (0.0585, 0.4801),
    "brown_cube": (0.0415, 0.5053),
    "blue_cube": (0.0901, 0.4741),
    "blue_bar": (0.0777, 0.5406),
}

DEFAULT_HOME_TICKS = [2121, 2184, 1980, 2116, 2033, 2022]
# Centered downward-looking overhead scan pose from training approach distribution
DEFAULT_SCAN_POSE_TICKS = [2100, 2120, 2930, 2580, 2045, 2260]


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


def resolve_wrist_only_camera_config(cam_cfg_path: Path) -> dict:
    """Resolve ONLY the wrist camera via macOS AVFoundation list_cameras.swift.

    Works even if the external workspace camera is completely unplugged!
    """
    raw_cfg = json.loads(cam_cfg_path.read_text())
    wrist_cfg = next((dict(c) for c in raw_cfg.get("cameras", []) if c.get("name") == "wrist"), None)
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
    target_uid = wrist_cfg.get("device_unique_id", "")
    target_model = wrist_cfg.get("model", "")

    matched = next((d for d in devices if d.get("unique_id") == target_uid), None)
    if matched is None and target_model:
        matched = next((d for d in devices if d.get("model") == target_model), None)
    if matched is None:
        # Fallback: match VendorID_3141 ProductID_25376 (wrist camera USB signature)
        matched = next(
            (d for d in devices if "VendorID_3141" in str(d.get("model", "")) or "ProductID_25376" in str(d.get("model", ""))),
            None,
        )
    if matched is None:
        avail = [f"{d.get('localized_name')} ({d.get('model')})" for d in devices]
        raise RuntimeError(f"未检测到手腕相机 (wrist)。当前可用摄像头: {avail}")

    wrist_cfg["device_unique_id"] = matched["unique_id"]
    wrist_cfg["model"] = matched.get("model", target_model)
    return {"cameras": [wrist_cfg]}


class NativeSingleWristCamera:
    """Opens ONLY the wrist camera via capture_single_camera.swift."""

    def __init__(self, wrist_only_config: dict, *, duration: int = 1800):
        self.config = json.loads(json.dumps(wrist_only_config))
        self.frame: dict | None = None
        self.error: str | None = None
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.temp = tempfile.TemporaryDirectory(prefix="grasp_wrist_cam_")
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
            self.latest()
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            expected = self.config["cameras"][0]
            for line in self.process.stdout:
                received = time.monotonic_ns()
                value = json.loads(line)
                if value["device_unique_id"] != expected["device_unique_id"]:
                    raise RuntimeError("Wrist camera identity mismatch")
                frame = {
                    "sequence": value["sequence"],
                    "arrival_ns": value["native_arrival_ns"],
                    "received_ns": received,
                    "width": value["width"],
                    "height": value["height"],
                    "bytes": base64.b64decode(value["jpeg_base64"], validate=True),
                }
                with self.lock:
                    self.frame = frame
                    self.ready.set()
            raise RuntimeError("手腕相机视频流已结束")
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
                self.ready.set()

    def latest(self) -> dict:
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            if self.frame is None:
                raise RuntimeError("尚无手腕画面")
            return self.frame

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
        # Prefer exact label match when multiple same-color objects exist; fall back to proximity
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


class WristOnlyActiveSearchRunner:
    """Owns Student ServoBus + NativeSingleWristCamera + Active Search + Wrist-Only ACT v5."""

    INFER_HZ = 20.0
    HOME_STEP_TICKS = 24
    SCAN_APPROACH_STEP = 26
    SCAN_SWEEP_STEP = 14  # Smooth ~24 deg/s pan so camera has zero motion blur
    SCAN_BASE_MIN = 1820
    SCAN_BASE_MAX = 2400
    # Empirically measured handover sweet spot from 110 training episodes at scan height
    IBVS_TARGET_CX = 0.42
    IBVS_TARGET_CY = 0.60
    IBVS_TOL_X = 0.07
    IBVS_TOL_Y = 0.09
    MAX_ARM_STEP_TICKS = 95
    MAX_ARM_LEAD_TICKS = 360
    TEMP_STOP_C = 63

    def __init__(self, checkpoint_dir: Path):
        self.checkpoint_dir = Path(checkpoint_dir).resolve()
        self.stats: dict | None = None
        self.meta: dict | None = None
        self.policy = None
        self.device = "mps"

        self.stack: ExitStack | None = None
        self.student: ServoBus | None = None
        self.cam: NativeSingleWristCamera | None = None
        self.robot_cfg: dict | None = None

        self.state = "disconnected"  # disconnected | preview | homing | goto_scan | scanning | running | paused
        self.torque_enabled = False
        self.student_pos: list[int] | None = None
        self.cmd_pos: list[int] | None = None
        self.latest_frame: dict | None = None

        self.target_label: str = "yellow_cube"
        self.tracker: WristOnlyTracker | None = None
        self.detected_wr_xy: tuple[float, float] | None = None
        self.status_note: str = "未连接"

        # Active search state
        self._scan_phase = "move_to_scan"  # move_to_scan | sweep
        self._scan_dir = 1
        self._scan_sweeps_done = 0
        self._scan_lock_streak = 0
        self._scan_target_base = 2125
        self.scan_pitch_offset = 0  # +ticks looks further down, -ticks looks higher
        self._center_start_time = 0.0
        self._center_ok_streak = 0
        self._center_miss_streak = 0
        self._rescan_count = 0
        self._early_miss_streak = 0

        # Policy execution state
        self.replan_interval = 10
        self.crossfade_steps = 4
        self.gripper_extra_squeeze = -10
        self._active_chunk: tuple[int, np.ndarray] | None = None
        self._prev_chunk: tuple[int, np.ndarray] | None = None
        self._state_history: deque[np.ndarray] = deque(maxlen=25)
        self._step_counter = 0
        self._run_start_time = 0.0
        self.run_elapsed_s = 0.0
        self.max_run_seconds = 38.0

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
        return self.student is not None and self.cam is not None and self.policy is not None

    def load_model(self):
        if self.policy is not None:
            return
        setup_offline_cache()
        import torch
        from lerobot.policies.act.modeling_act import ACTPolicy

        stats_path = self.checkpoint_dir / "normalization_stats.json"
        meta_path = self.checkpoint_dir / "v5_wrist_meta.json"
        if not stats_path.exists() or not meta_path.exists():
            raise RuntimeError(f"未找到 v5 纯腕部模型元数据: {self.checkpoint_dir}")
        self.stats = json.loads(stats_path.read_text())
        self.meta = json.loads(meta_path.read_text())
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.policy = ACTPolicy.from_pretrained(str(self.checkpoint_dir)).to(self.device)
        self.policy.eval()
        self._torch = torch
        self._imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self._imagenet_std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def connect(self, robot_cfg_path: str, cam_cfg_path: str):
        if self.connected:
            raise RuntimeError("已连接")
        self.load_model()
        self.robot_cfg = json.loads(Path(robot_cfg_path).read_text())
        wrist_cfg = resolve_wrist_only_camera_config(Path(cam_cfg_path))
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
            self.cam = NativeSingleWristCamera(wrist_cfg, duration=1800)
            self.torque_enabled = False
            self.state = "preview"
            self.status_note = "已连接（仅手腕相机）"
            self.error = None
            self._last_tick = None
            self.tick()
        except BaseException:
            self.disconnect()
            raise

    def _clamp_pose(self, pose: list[int | float]) -> list[int]:
        out = []
        for j, v in zip(self.robot_cfg["joints"], pose):
            lo, hi = j["student_range"]
            out.append(int(max(lo, min(hi, int(round(v))))))
        return out

    def _home_target(self) -> list[int]:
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
        self.status_note = f"目标已设：{OBJECT_LABELS_ZH.get(label, label)}"

    def go_home(self):
        if not self.connected:
            raise RuntimeError("请先连接黑臂与手腕相机")
        self._ensure_torque_on()
        self._reset_policy_state()
        self.state = "homing"
        self.status_note = "回 Home 姿态中..."
        self.error = None

    def goto_scan_pose(self):
        if not self.connected:
            raise RuntimeError("请先连接黑臂与手腕相机")
        self._ensure_torque_on()
        self._reset_policy_state()
        self.state = "goto_scan"
        self.status_note = "前往俯视扫描位..."
        self.error = None

    def start_active_search_and_grasp(self, direct_click_obj: dict | None = None):
        if not self.connected:
            raise RuntimeError("请先连接黑臂与手腕相机")
        self._ensure_torque_on()
        self._reset_policy_state()
        self._rescan_count = 0
        self.error = None

        if direct_click_obj is not None:
            # User clicked directly on an object in the wrist view — start Wrist-Only ACT immediately!
            self.target_label = direct_click_obj["label"]
            self.tracker = WristOnlyTracker(self.target_label, init_wr_xy=(direct_click_obj["cx"], direct_click_obj["cy"]))
            self.detected_wr_xy = (direct_click_obj["cx"], direct_click_obj["cy"])
            self._run_start_time = time.monotonic()
            self.state = "running"
            self.status_note = f"直接接管抓取：{OBJECT_LABELS_ZH.get(self.target_label, self.target_label)}"
            return

        # Enter Phase 1: Active Search
        self._scan_phase = "move_to_scan"
        self._scan_dir = 1
        self._scan_sweeps_done = 0
        self._scan_lock_streak = 0
        self._scan_target_base = int(round((self.SCAN_BASE_MIN + self.SCAN_BASE_MAX) * 0.5))
        self.tracker = None
        self.detected_wr_xy = None
        self.state = "scanning"
        self.status_note = f"主动搜索中：寻找 {OBJECT_LABELS_ZH.get(self.target_label, self.target_label)}..."

    def pause(self):
        if self.state in ("running", "scanning", "centering", "homing", "goto_scan"):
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

    def _predict_chunk_ticks(self, s_pos: list[int], frame: dict) -> tuple[np.ndarray, bool]:
        torch = self._torch
        t0 = time.perf_counter()
        th, tw = self.meta["image_hw"]

        s_arr = np.asarray(s_pos, dtype=np.float32)
        s_mean = np.asarray(self.stats["state"]["mean"], dtype=np.float32)
        s_std = np.asarray(self.stats["state"]["std"], dtype=np.float32)
        s_norm = torch.from_numpy((s_arr - s_mean) / s_std).unsqueeze(0).to(self.device)

        wr_raw = cv2.imdecode(np.frombuffer(frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        wr_320 = cv2.resize(wr_raw, (tw, th), interpolation=cv2.INTER_AREA)

        p5 = self._state_history[-6] if len(self._state_history) >= 6 else s_arr
        p15 = self._state_history[-16] if len(self._state_history) >= 16 else (
            self._state_history[0] if len(self._state_history) > 0 else s_arr
        )
        env_raw20, prompted_wr, dbg = self.tracker.update_and_build_features(wr_320, s_arr, p5, p15)
        self.detected_wr_xy = dbg["wrist_xy"]

        e_mean = np.asarray(self.stats["env_state"]["mean"], dtype=np.float32)
        e_std = np.asarray(self.stats["env_state"]["std"], dtype=np.float32)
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
            pred_norm = self.policy.predict_action_chunk(obs)[0].cpu().numpy()

        a_mean = np.asarray(self.stats["action"]["mean"], dtype=np.float32)
        a_std = np.asarray(self.stats["action"]["std"], dtype=np.float32)
        pred_ticks = pred_norm * a_std + a_mean
        if self.meta.get("action_mode") == "delta":
            pred_ticks = s_arr[None, :] + pred_ticks
        self.infer_ms = (time.perf_counter() - t0) * 1000.0
        return pred_ticks, bool(dbg["wr_visible"])

    def _step_policy(self, step_idx: int, s_pos: list[int], frame: dict) -> tuple[list[int], bool]:
        self._state_history.append(np.asarray(s_pos, dtype=np.float32))
        wr_visible = self.detected_wr_xy is not None
        need_replan = self._active_chunk is None or (step_idx - self._active_chunk[0] >= self.replan_interval)
        if need_replan:
            self._prev_chunk = self._active_chunk
            new_chunk, wr_visible = self._predict_chunk_ticks(s_pos, frame)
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
        return [int(round(x)) for x in target_vec], wr_visible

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

    def _step_active_search(self, s_pos: list[int], frame: dict):
        # 1) First move arm into overhead scan pose
        if self._scan_phase == "move_to_scan":
            target = self._scan_target(base_override=self._scan_target_base)
            nxt, done = self._move_toward(target, self.SCAN_APPROACH_STEP)
            self._safe_write(nxt, s_pos)
            if done:
                self._scan_phase = "sweep"
                self._scan_lock_streak = 0
                self.status_note = f"俯视扫描中：寻找 {OBJECT_LABELS_ZH.get(self.target_label, self.target_label)}..."
            return

        # 2) Inspect current wrist frame for requested target
        th, tw = self.meta["image_hw"]
        wr_raw = cv2.imdecode(np.frombuffer(frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        wr_320 = cv2.resize(wr_raw, (tw, th), interpolation=cv2.INTER_AREA)
        objs = detect_objects(wr_320, is_workspace=False)
        match = pick_object_by_label(objs, self.target_label)

        if match is not None and 0.08 <= match["cx"] <= 0.92 and 0.08 <= match["cy"] <= 0.96:
            self.detected_wr_xy = (match["cx"], match["cy"])
            self._scan_lock_streak += 1
            if self._scan_lock_streak >= 2:
                # Transition to Phase 1b: IBVS Visual Servoing Centering before handing over to ACT!
                self._center_start_time = time.monotonic()
                self._center_ok_streak = 0
                self._center_miss_streak = 0
                self.state = "centering"
                self.status_note = f"发现 {OBJECT_LABELS_ZH.get(self.target_label, self.target_label)}，视觉伺服自动居中对准中..."
                return
            self._safe_write(list(self.cmd_pos or s_pos), s_pos, speed=700, acc=40)
            return
        else:
            self._scan_lock_streak = 0
            self.detected_wr_xy = None

        # 3) Smoothly sweep base joint left <-> right
        cur_base = int(round((self.cmd_pos or s_pos)[0]))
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
        """Phase 1b: Proportional visual servoing to center target onto training sweet spot (0.42, 0.60).

        Empirical Jacobian from 110 episodes:
          d_cx / d_base < 0  ->  ex = cx - target_cx  ->  d_base  = +K_x * ex
          d_cy / d_pitch < 0 ->  ey = cy - target_cy  ->  d_pitch = +K_y * ey
        """
        th, tw = self.meta["image_hw"]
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
        in_sweet_spot = (abs(ex) <= self.IBVS_TOL_X) and (abs(ey) <= self.IBVS_TOL_Y)
        if in_sweet_spot:
            self._center_ok_streak += 1
        else:
            self._center_ok_streak = 0

        # Handover once locked steadily in sweet spot (4 frames = 0.2s) or after 3.5s if close enough
        if self._center_ok_streak >= 4 or (elapsed >= 3.5 and abs(ex) <= 0.14 and abs(ey) <= 0.16):
            self.tracker = WristOnlyTracker(self.target_label, init_wr_xy=(cx, cy))
            self._reset_policy_state()
            self._run_start_time = time.monotonic()
            self.state = "running"
            self.status_note = f"已居中锁定 ({cx:.2f},{cy:.2f})，纯腕部 ACT 接管抓取！"
            return

        if elapsed >= 6.0:
            # Timeout fallback: hand over anyway if visible
            self.tracker = WristOnlyTracker(self.target_label, init_wr_xy=(cx, cy))
            self._reset_policy_state()
            self._run_start_time = time.monotonic()
            self.state = "running"
            self.status_note = f"居中超时，直接移交纯腕部 ACT ({cx:.2f},{cy:.2f})..."
            return

        # Damped proportional visual servoing steps (guaranteed negative feedback)
        d_base = int(np.clip(round(ex * 110.0), -14, 14))
        d_pitch = int(np.clip(round(ey * 85.0), -12, 12))
        d_elbow = int(np.clip(round(ey * 35.0), -6, 6))

        nxt = list(cur)
        nxt[0] = int(np.clip(cur[0] + d_base, self.SCAN_BASE_MIN - 100, self.SCAN_BASE_MAX + 100))
        nxt[2] = int(np.clip(cur[2] + d_elbow, 2760, 3100))
        nxt[3] = int(np.clip(cur[3] + d_pitch, 2360, 2780))
        nxt[5] = 2260  # keep gripper open and ready
        self._safe_write(nxt, s_pos, speed=700, acc=40)
        self.status_note = f"视觉伺服居中中: dx={ex:+.2f}, dy={ey:+.2f}"

    def tick(self):
        if not self.connected:
            return
        now = time.monotonic()
        if self._last_tick is not None and now > self._last_tick:
            inst_hz = 1.0 / (now - self._last_tick)
            self.loop_hz = inst_hz if self.loop_hz == 0.0 else (0.85 * self.loop_hz + 0.15 * inst_hz)
        self._last_tick = now

        s_pos = self.student.positions()
        frame = self.cam.latest()
        self.student_pos = s_pos
        self.latest_frame = frame

        # Periodic temperature & voltage monitor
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
            self._safe_write(nxt, s_pos)
            if done:
                self.state = "paused"
                self.status_note = "已回到 Home 姿态"
        elif self.state == "goto_scan":
            nxt, done = self._move_toward(self._scan_target(), self.SCAN_APPROACH_STEP)
            self._safe_write(nxt, s_pos)
            if done:
                self.state = "paused"
                self.status_note = "已到达俯视扫描位（可直接点选画面物体或开始搜索）"
        elif self.state == "scanning":
            self._step_active_search(s_pos, frame)
        elif self.state == "centering":
            self._step_ibvs_centering(s_pos, frame)
        elif self.state == "running":
            self.run_elapsed_s = now - self._run_start_time
            if self.run_elapsed_s >= self.max_run_seconds:
                self.state = "paused"
                self.status_note = f"已运行 {self.max_run_seconds:.0f}s 自动暂停"
                return
            desired, wr_vis = self._step_policy(self._step_counter, s_pos, frame)
            self._step_counter += 1
            self._safe_write(desired, s_pos)

            # Early drop-out auto-rescan protection during initial approach (first 2.5s, gripper still open)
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


class WristOnlyApp:
    """Tkinter GUI for ACT v5 Wrist-Only Active Search & Grasp."""

    def __init__(self, root: tk.Tk, checkpoint_dir: Path, robot_cfg: Path, cam_cfg: Path):
        self.root = root
        self.root.title("ACT v5 纯腕部主动搜索控制台（零手外相机依赖）")
        self.root.geometry("1120x740")
        self.root.configure(bg="#111827")

        self.runner = WristOnlyActiveSearchRunner(checkpoint_dir)
        self.robot_cfg_path = str(robot_cfg)
        self.cam_cfg_path = str(cam_cfg)
        self.cmd_q: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None

        self._photo = None
        self._last_canvas_size = (640, 480)
        self._last_detected_objs: list[dict] = []

        self._build_ui()
        self.root.bind("<space>", self._on_space)
        self.root.bind("<Escape>", lambda e: self.cmd_q.put(("pause", None)))
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.worker = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker.start()
        self._schedule_ui_refresh()
        # Auto-connect on startup
        self.cmd_q.put(("connect", None))

    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        top = tk.Frame(self.root, bg="#1f2937", padx=12, pady=8)
        top.pack(fill=tk.X)
        tk.Label(
            top,
            text="ACT v5 纯腕部主动搜索控制台（Eye-in-Hand）",
            fg="#f9fafb",
            bg="#1f2937",
            font=("PingFang SC", 15, "bold"),
        ).pack(side=tk.LEFT)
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

        # Left: Live Wrist Camera Feed (clickable)
        left = tk.Frame(main, bg="#0b1220", bd=1, relief=tk.SOLID)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        tk.Label(
            left,
            text="手腕相机实时画面（仅此单视角；俯视位下也可直接点击物体接管抓取）",
            fg="#93c5fd",
            bg="#0b1220",
            font=("PingFang SC", 11),
            pady=4,
        ).pack(fill=tk.X)
        self.canvas = tk.Canvas(left, bg="#030712", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        # Right: Control Panel
        right = tk.Frame(main, bg="#1f2937", width=350, padx=12, pady=10)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        # 1. Target Object Selection
        tk.Label(right, text="1. 选择要搜索抓取的目标", fg="#f3f4f6", bg="#1f2937", font=("PingFang SC", 12, "bold")).pack(
            anchor=tk.W, pady=(0, 6)
        )
        btn_grid = tk.Frame(right, bg="#1f2937")
        btn_grid.pack(fill=tk.X, pady=(0, 8))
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
                pady=6,
                command=lambda l=lbl: self._select_label(l),
            )
            b.grid(row=idx // 2, column=idx % 2, sticky="ew", padx=3, pady=3)
            self.obj_buttons[lbl] = b
        btn_grid.columnconfigure(0, weight=1)
        btn_grid.columnconfigure(1, weight=1)

        # Command entry
        cmd_row = tk.Frame(right, bg="#1f2937")
        cmd_row.pack(fill=tk.X, pady=(0, 10))
        self.entry_cmd = tk.Entry(cmd_row, bg="#111827", fg="#f9fafb", insertbackground="#ffffff", font=("PingFang SC", 11))
        self.entry_cmd.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.entry_cmd.insert(0, "抓黄方块")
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

        # 2. Action Controls
        tk.Label(right, text="2. 主动搜索与控制", fg="#f3f4f6", bg="#1f2937", font=("PingFang SC", 12, "bold")).pack(
            anchor=tk.W, pady=(4, 6)
        )
        tk.Button(
            right,
            text="开始主动搜索并抓取 (Space)",
            bg="#10b981",
            fg="#052e16",
            font=("PingFang SC", 13, "bold"),
            relief=tk.FLAT,
            pady=10,
            command=lambda: self.cmd_q.put(("start_search", None)),
        ).pack(fill=tk.X, pady=(0, 6))

        row2 = tk.Frame(right, bg="#1f2937")
        row2.pack(fill=tk.X, pady=(0, 6))
        tk.Button(
            row2,
            text="直达俯视扫描位",
            bg="#0ea5e9",
            fg="#111827",
            font=("PingFang SC", 11, "bold"),
            relief=tk.FLAT,
            pady=6,
            command=lambda: self.cmd_q.put(("goto_scan", None)),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(
            row2,
            text="回 Home 姿态",
            bg="#4b5563",
            fg="#111827",
            font=("PingFang SC", 11, "bold"),
            relief=tk.FLAT,
            pady=6,
            command=lambda: self.cmd_q.put(("go_home", None)),
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        row3 = tk.Frame(right, bg="#1f2937")
        row3.pack(fill=tk.X, pady=(0, 8))
        tk.Button(
            row3,
            text="暂停保持 (Esc)",
            bg="#f59e0b",
            fg="#111827",
            font=("PingFang SC", 11, "bold"),
            relief=tk.FLAT,
            pady=6,
            command=lambda: self.cmd_q.put(("pause", None)),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(
            row3,
            text="安全卸力（请托住臂）",
            bg="#dc2626",
            fg="#b91c1c",
            font=("PingFang SC", 11, "bold"),
            relief=tk.FLAT,
            pady=6,
            command=self._confirm_relax,
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        pitch_row = tk.Frame(right, bg="#1f2937")
        pitch_row.pack(fill=tk.X, pady=(0, 8))
        tk.Label(pitch_row, text="俯视微调(+更低头):", fg="#d1d5db", bg="#1f2937", font=("PingFang SC", 10)).pack(side=tk.LEFT)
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
            length=180,
            command=lambda v: setattr(self.runner, "scan_pitch_offset", int(float(v))),
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True)

        # 3. Telemetry & Status
        tk.Label(right, text="3. 实时状态", fg="#f3f4f6", bg="#1f2937", font=("PingFang SC", 12, "bold")).pack(
            anchor=tk.W, pady=(4, 4)
        )
        self.lbl_note = tk.Label(
            right,
            text="初始化中...",
            fg="#fde68a",
            bg="#111827",
            font=("PingFang SC", 11),
            wraplength=316,
            justify=tk.LEFT,
            padx=8,
            pady=8,
        )
        self.lbl_note.pack(fill=tk.X, pady=(0, 8))

        self.lbl_metrics = tk.Label(
            right,
            text="Loop: -- Hz | Infer: -- ms\nTemp: -- °C | Volt: -- V",
            fg="#d1d5db",
            bg="#111827",
            font=("Menlo", 10),
            justify=tk.LEFT,
            padx=8,
            pady=6,
        )
        self.lbl_metrics.pack(fill=tk.X, pady=(0, 8))

        self.lbl_joints = tk.Label(
            right,
            text="关节读数：等待连接...",
            fg="#9ca3af",
            bg="#111827",
            font=("Menlo", 10),
            justify=tk.LEFT,
            padx=8,
            pady=6,
        )
        self.lbl_joints.pack(fill=tk.X)

        self._highlight_selected("yellow_cube")

    def _highlight_selected(self, label: str):
        for lbl, btn in self.obj_buttons.items():
            btn.configure(bd=3 if lbl == label else 0, relief=tk.SOLID if lbl == label else tk.FLAT)

    def _select_label(self, label: str):
        self._highlight_selected(label)
        self.cmd_q.put(("set_label", label))

    def _on_cmd_submit(self):
        text = self.entry_cmd.get().strip()
        lbl = parse_command_to_label(text)
        if lbl is None:
            messagebox.showwarning("无法识别指令", f"未能从「{text}」解析目标，请输入如：抓黄方块 / 抓红圆柱 / 抓蓝长条")
            return
        self._highlight_selected(lbl)
        self.cmd_q.put(("set_label", lbl))
        self.cmd_q.put(("start_search", None))

    def _on_space(self, event):
        if self.root.focus_get() == self.entry_cmd:
            return
        if self.runner.state in ("running", "scanning"):
            self.cmd_q.put(("pause", None))
        else:
            self.cmd_q.put(("start_search", None))

    def _on_canvas_click(self, event):
        if not self.runner.connected or not self._last_detected_objs:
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
                    elif cmd == "set_label":
                        self.runner.set_target_label(arg)
                    elif cmd == "go_home":
                        self.runner.go_home()
                    elif cmd == "goto_scan":
                        self.runner.goto_scan_pose()
                    elif cmd == "start_search":
                        self.runner.start_active_search_and_grasp(direct_click_obj=None)
                    elif cmd == "direct_click_grasp":
                        self.runner.start_active_search_and_grasp(direct_click_obj=arg)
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
        state_map = {
            "disconnected": ("未连接", "#9ca3af"),
            "preview": ("预览模式（未上力）", "#60a5fa"),
            "homing": ("回 Home 中...", "#fbbf24"),
            "goto_scan": ("前往俯视位...", "#38bdf8"),
            "scanning": ("主动搜索中...", "#f59e0b"),
            "centering": ("视觉伺服居中中...", "#38bdf8"),
            "running": (f"纯腕部 ACT 运行中 ({r.run_elapsed_s:.1f}s)", "#34d399"),
            "paused": ("已暂停（保持力矩）", "#fbbf24"),
        }
        st_txt, st_col = state_map.get(r.state, (r.state, "#ffffff"))
        self.lbl_state.configure(text=st_txt, fg=st_col)
        note = r.error if r.error else r.status_note
        self.lbl_note.configure(text=note, fg="#fca5a5" if r.error else "#fde68a")

        self.lbl_metrics.configure(
            text=f"Loop: {r.loop_hz:4.1f} Hz | ACT Infer: {r.infer_ms:4.1f} ms\n"
            f"Max Temp: {r.max_temp_c:2d} °C | Min Volt: {r.min_voltage_v:3.1f} V\n"
            f"Target: {OBJECT_LABELS_ZH.get(r.target_label, r.target_label)}"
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
                if r.state in ("scanning", "centering", "goto_scan"):
                    sx, sy = int(r.IBVS_TARGET_CX * w), int(r.IBVS_TARGET_CY * h)
                    rx, ry = int(r.IBVS_TOL_X * w), int(r.IBVS_TOL_Y * h)
                    cv2.rectangle(bgr, (sx - rx, sy - ry), (sx + rx, sy + ry), (255, 255, 0), 1)
                    cv2.drawMarker(bgr, (sx, sy), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 14, 1)
                if r.detected_wr_xy is not None:
                    px, py = int(r.detected_wr_xy[0] * w), int(r.detected_wr_xy[1] * h)
                    cv2.circle(bgr, (px, py), 24, (0, 255, 0), 3)
                    cv2.drawMarker(bgr, (px, py), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)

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

    def _on_close(self):
        if self.runner.torque_enabled:
            if not messagebox.askyesno("退出确认", "黑臂当前仍带力矩，退出会自动卸力。请先托住机械臂，确认退出？"):
                return
        self.stop_event.set()
        if self.worker is not None:
            self.worker.join(timeout=2.0)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="ACT v5 Wrist-Only Active Search Real-Robot GUI.")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/teleop_act_v5_wrist_only/checkpoints/best")
    parser.add_argument("--robot-config", type=Path, default=ROOT / "configs/robot.teleop.local.json")
    parser.add_argument("--camera-config", type=Path, default=ROOT / "configs/cameras.teleop.local.json")
    args = parser.parse_args()

    root = tk.Tk()
    WristOnlyApp(root, args.checkpoint, args.robot_config, args.camera_config)
    root.mainloop()


if __name__ == "__main__":
    main()
