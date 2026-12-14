#!/usr/bin/env python3
"""ACT v4 Multi-Object Click-to-Grasp & Language-Command Real-Robot 20Hz Closed-Loop GUI."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
import json
import os
import queue
import sys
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

from teleop_session import CAMERAS, IDS, ServoBus, resolve_native_camera_config
from native_camera_pair import NativeCameraPair
from multi_object_tracker import (
    OBJECT_LABELS_ZH,
    TargetObjectTracker,
    detect_objects,
    pick_object_by_label,
    pick_object_near_point,
)

JOINT_NAMES = ("1 底座", "2 肩部", "3 肘部", "4 腕俯仰", "5 腕旋转", "6 夹爪")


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
        return 320, 240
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


class MultiObjectACTRunner:
    """Owns Student ServoBus + NativeCameraPair + Visual-Prompted ACT v4 Policy on MPS."""

    INFER_HZ = 20.0
    HOME_STEP_TICKS = 22
    MAX_ARM_STEP_TICKS = 95
    MAX_ARM_LEAD_TICKS = 360
    TEMP_STOP_C = 63

    def __init__(self, checkpoint_dir: Path):
        self.checkpoint_dir = Path(checkpoint_dir).resolve()
        self.bundle: dict | None = None
        self.policy = None
        self.device = "mps"

        self.stack: ExitStack | None = None
        self.student: ServoBus | None = None
        self.pair: NativeCameraPair | None = None
        self.robot_cfg: dict | None = None
        self.cam_cfg: dict | None = None

        self.state = "disconnected"
        self.torque_enabled = False
        self.student_pos: list[int] | None = None
        self.cmd_pos: list[int] | None = None
        self.frames: dict = {}

        self.tracker: TargetObjectTracker | None = None
        self.selected_label_zh: str = ""
        self.detected_xy: dict[str, tuple[float, float] | None] = {"workspace": None, "wrist": None}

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
        return self.student is not None and self.pair is not None and self.policy is not None

    def load_model(self):
        if self.policy is not None:
            return
        setup_offline_cache()
        import torch
        from lerobot.policies.act.modeling_act import ACTPolicy

        bundle_path = self.checkpoint_dir / "deploy_bundle.json"
        if not bundle_path.exists():
            raise RuntimeError(f"未找到模型部署配置: {bundle_path}")
        self.bundle = json.loads(bundle_path.read_text())
        self.robot_cfg = self.bundle.get("robot_config")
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
        self.cam_cfg = resolve_native_camera_config(Path(cam_cfg_path))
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
            self.pair = NativeCameraPair(self.cam_cfg, duration=1800)
            self.torque_enabled = False
            self.state = "preview"
            self.error = None
            self._last_tick = None
            self.tick()
        except BaseException:
            self.disconnect()
            raise

    def set_target(self, obj: dict):
        self.tracker = TargetObjectTracker.from_selected_object(obj)
        self.selected_label_zh = obj.get("label_zh") or OBJECT_LABELS_ZH.get(obj.get("label", ""), "选中物体")
        self.detected_xy = {"workspace": (obj["cx"], obj["cy"]), "wrist": None}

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

    def go_home(self):
        if not self.connected:
            raise RuntimeError("请先连接模型、黑臂与相机")
        self._ensure_torque_on()
        self._active_chunk = None
        self._prev_chunk = None
        self._state_history.clear()
        self.state = "homing"
        self.error = None

    def start_inference(self):
        if not self.connected:
            raise RuntimeError("请先连接设备")
        if self.tracker is None:
            raise RuntimeError("请先在左侧画面点选要抓的物体（或点击快捷按钮 / 输入指令）！")
        if not self.torque_enabled:
            self.go_home()
            return
        self._active_chunk = None
        self._prev_chunk = None
        self._state_history.clear()
        self._step_counter = 0
        self._run_start_time = time.monotonic()
        self.run_elapsed_s = 0.0
        self.state = "running"
        self.error = None

    def pause_inference(self):
        if self.state in ("running", "homing"):
            self.state = "paused"

    def relax_torque(self):
        if self.student is not None:
            for i in IDS:
                try:
                    self.student.set_torque(i, False)
                except Exception:
                    pass
        self.torque_enabled = False
        self._active_chunk = None
        self._prev_chunk = None
        self._state_history.clear()
        if self.connected:
            self.state = "preview"

    def _home_target(self) -> list[int]:
        home = self.bundle.get("median_start_home_ticks") or self.bundle.get("configured_home_ticks")
        out = []
        for j, h in zip(self.robot_cfg["joints"], home):
            lo, hi = j["student_range"]
            out.append(int(max(lo, min(hi, int(h)))))
        return out

    def _predict_chunk_ticks(self, s_pos: list[int], frames: dict) -> np.ndarray:
        torch = self._torch
        t0 = time.perf_counter()
        stats = self.bundle["normalization"]
        th, tw = self.bundle["image_size_hw"]

        s_arr = np.asarray(s_pos, dtype=np.float32)
        s_mean = np.asarray(stats["state"]["mean"], dtype=np.float32)
        s_std = np.asarray(stats["state"]["std"], dtype=np.float32)
        s_norm = torch.from_numpy((s_arr - s_mean) / s_std).unsqueeze(0).to(self.device)

        ws_raw = cv2.imdecode(np.frombuffer(frames["workspace"]["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        wr_raw = cv2.imdecode(np.frombuffer(frames["wrist"]["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        ws_320 = cv2.resize(ws_raw, (tw, th), interpolation=cv2.INTER_AREA)
        wr_320 = cv2.resize(wr_raw, (tw, th), interpolation=cv2.INTER_AREA)

        p5 = self._state_history[-6] if len(self._state_history) >= 6 else s_arr
        p15 = self._state_history[-16] if len(self._state_history) >= 16 else (
            self._state_history[0] if len(self._state_history) > 0 else s_arr
        )
        env_raw, prompted_ws, dbg = self.tracker.update_and_build_features(ws_320, wr_320, s_arr, p5, p15)
        self.detected_xy = {"workspace": dbg["workspace_xy"], "wrist": dbg["wrist_xy"]}

        e_mean = np.asarray(stats["env_state"]["mean"], dtype=np.float32)
        e_std = np.asarray(stats["env_state"]["std"], dtype=np.float32)
        e_norm = torch.from_numpy((env_raw - e_mean) / e_std).unsqueeze(0).to(self.device)

        obs = {"observation.state": s_norm, "observation.environment_state": e_norm}
        wr_feed = dbg["prompted_wr"] if self.bundle.get("use_wrist_visual_prompt") else wr_320
        for cname, img_bgr in (("workspace", prompted_ws), ("wrist", wr_feed)):
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
            img_t = torch.from_numpy(chw).unsqueeze(0).to(self.device, dtype=torch.float32) / 255.0
            obs[f"observation.images.{cname}"] = (img_t - self._imagenet_mean) / self._imagenet_std

        with torch.no_grad():
            pred_norm = self.policy.predict_action_chunk(obs)[0].cpu().numpy()

        a_mean = np.asarray(stats["action"]["mean"], dtype=np.float32)
        a_std = np.asarray(stats["action"]["std"], dtype=np.float32)
        pred_ticks = pred_norm * a_std + a_mean
        self.infer_ms = (time.perf_counter() - t0) * 1000.0
        return pred_ticks

    def _step_policy(self, step_idx: int, s_pos: list[int], frames: dict) -> list[int]:
        self._state_history.append(np.asarray(s_pos, dtype=np.float32))
        need_replan = self._active_chunk is None or (step_idx - self._active_chunk[0] >= self.replan_interval)
        if need_replan:
            self._prev_chunk = self._active_chunk
            new_chunk = self._predict_chunk_ticks(s_pos, frames)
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
        return [int(round(x)) for x in target_vec]

    def tick(self):
        if not self.connected:
            return
        now = time.monotonic()
        if self._last_tick is not None:
            dt = now - self._last_tick
            if dt > 0:
                inst = 1.0 / dt
                self.loop_hz = 0.85 * self.loop_hz + 0.15 * inst if self.loop_hz > 0 else inst
        self._last_tick = now

        s_pos = self.student.positions()
        frames = self.pair.latest()
        self.student_pos = s_pos
        self.frames = frames

        if self.torque_enabled:
            if self.state == "homing":
                home = self._home_target()
                next_cmd = []
                max_rem = 0
                for c, h in zip(self.cmd_pos, home):
                    diff = h - c
                    step = max(-self.HOME_STEP_TICKS, min(self.HOME_STEP_TICKS, diff))
                    nc = c + step
                    next_cmd.append(int(nc))
                    max_rem = max(max_rem, abs(h - nc))
                self.student.sync_write_goals(next_cmd, speed=750, acc=45)
                self.cmd_pos = next_cmd
                if max_rem <= 10:
                    self.state = "ready_at_home"

            elif self.state == "running":
                self.run_elapsed_s = now - self._run_start_time
                now_ns = time.monotonic_ns()
                max_age_ms = max((now_ns - frames[c]["arrival_ns"]) / 1e6 for c in CAMERAS)
                if max_age_ms > 500.0:
                    self.state = "paused"
                    raise RuntimeError(f"相机帧延迟过高 ({max_age_ms:.0f}ms)，已暂停保持")

                ensembled = self._step_policy(self._step_counter, s_pos, frames)
                self._step_counter += 1

                safe_cmd = []
                for idx, (j, cur_s, prev_c, target) in enumerate(
                    zip(self.robot_cfg["joints"], s_pos, self.cmd_pos, ensembled)
                ):
                    lo, hi = j["student_range"]
                    t = max(lo, min(hi, target))
                    if idx < 5:
                        step = max(-self.MAX_ARM_STEP_TICKS, min(self.MAX_ARM_STEP_TICKS, t - prev_c))
                        t = prev_c + step
                        lead = max(-self.MAX_ARM_LEAD_TICKS, min(self.MAX_ARM_LEAD_TICKS, t - cur_s))
                        t = cur_s + lead
                    else:
                        step = max(-180, min(180, t - prev_c))
                        t = prev_c + step
                    safe_cmd.append(max(lo, min(hi, int(round(t)))))

                self.student.sync_write_goals(safe_cmd, speed=1100, acc=65)
                self.cmd_pos = safe_cmd
                if self.run_elapsed_s >= self.max_run_seconds:
                    self.state = "paused"

            if now >= self._next_health_time:
                axis_id = IDS[self._health_idx]
                temp = self.student.byte(axis_id, 63)
                volt = self.student.byte(axis_id, 62) / 10.0
                self.student_temps[self._health_idx] = temp
                self.max_temp_c = max(self.student_temps)
                self.min_voltage_v = volt
                self._health_idx = (self._health_idx + 1) % len(IDS)
                self._next_health_time = now + 0.3
                if temp >= self.TEMP_STOP_C:
                    self.state = "paused"
                    raise RuntimeError(f"ID {axis_id} 温度达 {temp}℃，已暂停保持")

    def snapshot(self) -> dict:
        return {
            "connected": self.connected,
            "state": self.state,
            "torque_enabled": self.torque_enabled,
            "student_pos": self.student_pos,
            "cmd_pos": self.cmd_pos,
            "frames": dict(self.frames),
            "selected_label_zh": self.selected_label_zh,
            "has_target": self.tracker is not None,
            "detected_xy": dict(self.detected_xy),
            "infer_ms": round(self.infer_ms, 1),
            "loop_hz": round(self.loop_hz, 1),
            "run_elapsed_s": round(self.run_elapsed_s, 1),
            "max_temp_c": self.max_temp_c,
            "student_temps": list(self.student_temps),
            "min_voltage_v": self.min_voltage_v,
            "error": self.error,
        }

    def disconnect(self):
        try:
            if self.torque_enabled:
                self.relax_torque()
        except Exception:
            pass
        if self.pair is not None:
            try:
                self.pair.close()
            except Exception:
                pass
            self.pair = None
        if self.stack is not None:
            try:
                self.stack.close()
            except Exception:
                pass
            self.stack = None
        self.student = None
        self.state = "disconnected"
        self.frames = {}


class MultiInferWorker:
    def __init__(self, checkpoint_dir: Path):
        self.checkpoint_dir = checkpoint_dir
        self.cmds: queue.Queue = queue.Queue()
        self.events: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.snap: dict = {"connected": False, "state": "disconnected", "frames": {}}
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def send(self, cmd: str, *args):
        self.cmds.put((cmd, args))

    def snapshot(self) -> dict:
        with self.lock:
            return dict(self.snap)

    def _loop(self):
        runner = MultiObjectACTRunner(self.checkpoint_dir)
        closing = False
        try:
            while not closing:
                t0 = time.monotonic()
                try:
                    while True:
                        cmd, args = self.cmds.get_nowait()
                        try:
                            if cmd == "close":
                                runner.disconnect()
                                closing = True
                            elif cmd == "connect":
                                runner.connect(*args)
                                ep = runner.bundle.get("epoch")
                                mae = runner.bundle.get("validation", {}).get("multi_obj_mae_deg")
                                self.events.put(("info", f"已加载 ACT v4 多物体模型 (Ep {ep}, 多物体验证MAE={mae}°)"))
                            elif cmd == "disconnect":
                                runner.disconnect()
                                self.events.put(("info", "已安全卸力断开"))
                            elif cmd == "home":
                                runner.go_home()
                                self.events.put(("info", "正在平缓回 Home…"))
                            elif cmd == "set_target":
                                runner.set_target(*args)
                                self.events.put(("info", f"★ 已锁定目标：{runner.selected_label_zh}"))
                            elif cmd == "start":
                                runner.start_inference()
                                self.events.put(("info", f"▶ 开始抓取：{runner.selected_label_zh}"))
                            elif cmd == "pause":
                                runner.pause_inference()
                                self.events.put(("info", "⏸ 已暂停保持"))
                            elif cmd == "relax":
                                runner.relax_torque()
                                self.events.put(("info", "已关闭黑臂六轴扭矩"))
                        except Exception as exc:
                            runner.error = str(exc)
                            self.events.put(("error", str(exc)))
                        finally:
                            self.events.put(("cmd_done", cmd))
                except queue.Empty:
                    pass

                if not closing and runner.connected:
                    try:
                        runner.tick()
                    except Exception as exc:
                        runner.error = str(exc)
                        self.events.put(("error", str(exc)))

                with self.lock:
                    self.snap = runner.snapshot()

                if not closing:
                    dt = time.monotonic() - t0
                    time.sleep(max(0.001, (1.0 / runner.INFER_HZ) - dt))
        finally:
            try:
                runner.disconnect()
            except Exception:
                pass
            self.done.set()


class MultiObjectACTApp:
    def __init__(self, root: tk.Tk, checkpoint_dir: Path):
        self.root = root
        self.checkpoint_dir = checkpoint_dir
        self.root.title("ACT v4 多物体“指哪抓哪”实机闭环控制台")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(1360, max(980, sw - 60)), min(900, max(700, sh - 80))
        root.geometry(f"{w}x{h}+25+25")

        self.worker = MultiInferWorker(checkpoint_dir)
        self.busy = False
        self.photos: dict[str, tk.PhotoImage] = {}
        self.rendered_keys: dict[str, tuple] = {}
        self.latest: dict = {}
        self.detected_ws_objects: list[dict] = []
        self._ws_render_rect: tuple[int, int, int, int] = (0, 0, 1, 1)

        self.robot_cfg_var = tk.StringVar(value=str(ROOT / "configs/robot.teleop.local.json"))
        self.cam_cfg_var = tk.StringVar(value=str(ROOT / "configs/cameras.teleop.local.json"))
        self.cmd_entry_var = tk.StringVar(value="")

        self.banner_var = tk.StringVar(value="第 1 步：点击【1. 加载模型并连接】")
        self.target_var = tk.StringVar(value="目标：未选（在左侧画面鼠标点击任意物体，或用下方按钮/指令指定）")
        self.telemetry_var = tk.StringVar(value="闭环频率: — Hz  |  推理耗时: — ms  |  最高温度: — ℃  |  电压: — V")
        self.joint_vars = [tk.StringVar(value=f"{name}: —") for name in JOINT_NAMES]

        self._build_ui()
        self.root.bind("<space>", self._on_space)
        self.root.bind("h", self._on_home_key)
        self.root.bind("H", self._on_home_key)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(50, self.refresh)

    def _build_ui(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f8fafc")
        style.configure("TLabel", background="#f8fafc", foreground="#0f172a", font=("Helvetica", 12))
        style.configure("Header.TLabel", font=("Helvetica", 20, "bold"))
        style.configure("TButton", font=("Helvetica", 12, "bold"), padding=(10, 7))

        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(4, weight=1)

        top = ttk.Frame(main)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        top.columnconfigure(0, weight=1)
        ttk.Label(top, text="ACT v4 多物体 · 鼠标点选 / 指令“指哪抓哪”", style="Header.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(top, text=f"权重: {self.checkpoint_dir.parent.parent.name}/{self.checkpoint_dir.name}", foreground="#334155").grid(row=0, column=1, sticky="e")

        self.banner = tk.Label(main, textvariable=self.banner_var, bg="#e2e8f0", fg="#0f172a", font=("Helvetica", 14, "bold"), anchor="w", padx=14, pady=8)
        self.banner.grid(row=1, column=0, sticky="ew", pady=(0, 6))

        bar = ttk.Frame(main)
        bar.grid(row=2, column=0, sticky="ew", pady=(0, 6))
        self.btn_connect = ttk.Button(bar, text="1. 加载模型并连接", command=self.on_connect)
        self.btn_connect.pack(side="left", padx=(0, 6))
        self.btn_home = ttk.Button(bar, text="2. 回到 Home [H]", command=self.on_home)
        self.btn_home.pack(side="left", padx=6)
        self.btn_run = ttk.Button(bar, text="▶ 3. 开始抓选定物体 [空格]", command=self.on_toggle_run)
        self.btn_run.pack(side="left", padx=12)
        self.btn_relax = ttk.Button(bar, text="放稳后卸力", command=self.on_relax)
        self.btn_relax.pack(side="right", padx=4)
        self.btn_disconnect = ttk.Button(bar, text="断开", command=self.on_disconnect)
        self.btn_disconnect.pack(side="right", padx=4)

        # Row 3: Target selector bar (click buttons OR type Chinese/English command)
        sel_bar = ttk.Frame(main)
        sel_bar.grid(row=3, column=0, sticky="ew", pady=(0, 6))
        self.target_lbl = tk.Label(sel_bar, textvariable=self.target_var, bg="#fef3c7", fg="#92400e", font=("Helvetica", 12, "bold"), padx=10, pady=4)
        self.target_lbl.pack(side="left", padx=(0, 8))
        for lbl_key, short_zh in (
            ("red_cube", "红方块"),
            ("red_cylinder", "红圆柱"),
            ("yellow_cube", "黄方块"),
            ("brown_cube", "棕方块"),
            ("blue_cube", "大蓝块"),
            ("blue_bar", "蓝长条"),
        ):
            ttk.Button(sel_bar, text=short_zh, command=lambda k=lbl_key: self.on_select_label(k)).pack(side="left", padx=2)
        entry = ttk.Entry(sel_bar, textvariable=self.cmd_entry_var, width=16)
        entry.pack(side="right", padx=(4, 0))
        entry.bind("<Return>", self.on_text_command)
        ttk.Button(sel_bar, text="指令选物", command=self.on_text_command).pack(side="right", padx=4)

        cam_area = ttk.Frame(main)
        cam_area.grid(row=4, column=0, sticky="nsew", pady=(0, 8))
        cam_area.columnconfigure(0, weight=1)
        cam_area.columnconfigure(1, weight=1)
        cam_area.rowconfigure(0, weight=1)

        self.canvases: dict[str, tk.Canvas] = {}
        self.img_items: dict[str, int] = {}
        self.txt_items: dict[str, int] = {}
        titles = {"workspace": "手外全局相机 (用鼠标直接点画面上的物体！)", "wrist": "黑臂腕部相机 (自动追踪目标)"}
        for col, cname in enumerate(CAMERAS):
            card = ttk.Frame(cam_area, padding=4)
            card.grid(row=0, column=col, sticky="nsew", padx=4)
            card.columnconfigure(0, weight=1)
            card.rowconfigure(1, weight=1)
            ttk.Label(card, text=titles[cname], font=("Helvetica", 13, "bold")).grid(row=0, column=0, sticky="w")
            cv = tk.Canvas(card, bg="#0f172a", highlightthickness=0)
            cv.grid(row=1, column=0, sticky="nsew", pady=4)
            self.canvases[cname] = cv
            self.img_items[cname] = cv.create_image(10, 10, anchor="center")
            self.txt_items[cname] = cv.create_text(200, 150, text="等待连接相机…", fill="#94a3b8", font=("Helvetica", 15))
            cv.bind("<Configure>", lambda e, n=cname: self._center_canvas(n))
            if cname == "workspace":
                cv.bind("<Button-1>", self.on_workspace_click)

        bottom = ttk.Frame(main)
        bottom.grid(row=5, column=0, sticky="ew")
        bottom.columnconfigure(0, weight=1)
        ttk.Label(bottom, textvariable=self.telemetry_var, font=("Helvetica", 12, "bold"), foreground="#1e293b").grid(row=0, column=0, sticky="w", pady=(0, 6))
        joints_row = ttk.Frame(bottom)
        joints_row.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        for idx, jvar in enumerate(self.joint_vars):
            joints_row.columnconfigure(idx, weight=1)
            tk.Label(joints_row, textvariable=jvar, bg="#ffffff", fg="#0f172a", font=("Menlo", 11), relief="solid", bd=1, padx=6, pady=4).grid(row=0, column=idx, sticky="ew", padx=2)
        self.log = tk.Text(bottom, height=3, bg="#0f172a", fg="#e2e8f0", font=("Menlo", 11), state="disabled")
        self.log.grid(row=2, column=0, sticky="ew")

    def _center_canvas(self, name: str):
        cv = self.canvases[name]
        w, h = max(1, cv.winfo_width()), max(1, cv.winfo_height())
        cv.coords(self.img_items[name], w // 2, h // 2)
        cv.coords(self.txt_items[name], w // 2, h // 2)

    def log_msg(self, text: str):
        self.log.configure(state="normal")
        self.log.insert("end", time.strftime("%H:%M:%S") + "  " + text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _send(self, cmd: str, *args):
        if self.busy:
            return
        self.busy = True
        self.worker.send(cmd, *args)
        self.root.focus_set()

    def on_connect(self):
        self._send("connect", self.robot_cfg_var.get(), self.cam_cfg_var.get())

    def on_home(self):
        if self.latest.get("connected") and self.latest.get("state") != "running":
            self._send("home")

    def on_workspace_click(self, event):
        if not self.latest.get("connected") or self.latest.get("state") == "running":
            return
        x0, y0, tw, th = self._ws_render_rect
        if tw <= 1 or th <= 1:
            return
        nx = (event.x - x0) / float(tw)
        ny = (event.y - y0) / float(th)
        if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            return
        obj = pick_object_near_point(self.detected_ws_objects, nx, ny, max_dist=0.18)
        if obj is None:
            self.log_msg(f"点击 ({nx:.2f}, {ny:.2f}) 附近未识别到物体，请直接点在物体上")
            return
        self._send("set_target", obj)

    def on_select_label(self, label: str):
        if not self.latest.get("connected") or self.latest.get("state") == "running":
            return
        obj = pick_object_by_label(self.detected_ws_objects, label)
        if obj is None:
            self.log_msg(f"当前桌面未检测到 {OBJECT_LABELS_ZH.get(label, label)}，可直接用鼠标点击")
            return
        self._send("set_target", obj)

    def on_text_command(self, event=None):
        txt = self.cmd_entry_var.get()
        lbl = parse_command_to_label(txt)
        if lbl is None:
            self.log_msg(f"未识别指令“{txt}”，请输入如：黄方块 / 红圆柱 / 大蓝块 / 蓝长条 / 棕方块")
            return
        self.cmd_entry_var.set("")
        self.on_select_label(lbl)

    def on_toggle_run(self):
        st = self.latest.get("state")
        if st == "running":
            self._send("pause")
        elif st in ("ready_at_home", "paused"):
            if not self.latest.get("has_target"):
                self.log_msg("⚠️ 请先在左侧画面点一下想抓的物体（或点按钮/输指令）！")
                return
            self._send("start")
        elif st == "preview":
            self.log_msg("提示：请先点【2. 回到 Home】，再点选物体并按空格开抓")

    def _is_typing(self, event) -> bool:
        return isinstance(event.widget, (tk.Entry, ttk.Entry, tk.Text))

    def _on_space(self, event):
        if self._is_typing(event):
            return
        self.on_toggle_run()
        return "break"

    def _on_home_key(self, event):
        if self._is_typing(event):
            return
        self.on_home()
        return "break"

    def on_relax(self):
        if self.latest.get("torque_enabled"):
            if not messagebox.askokcancel("卸力提醒", "即将关闭黑臂六轴扭矩，请先托稳黑臂或放回桌面！"):
                return
        self._send("relax")

    def on_disconnect(self):
        if self.latest.get("torque_enabled"):
            if not messagebox.askokcancel("断开提醒", "黑臂当前带有力矩，请先托稳再确定卸力断开。"):
                return
        self._send("disconnect")

    def _render_camera(self, name: str, frame: dict):
        cv = self.canvases[name]
        cw, ch = max(1, cv.winfo_width() - 8), max(1, cv.winfo_height() - 8)
        det = self.latest.get("detected_xy", {}).get(name)
        key = (frame["sequence"], cw, ch, det)
        if self.rendered_keys.get(name) == key:
            return
        bgr = cv2.imdecode(np.frombuffer(frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return
        if name == "workspace":
            if self.latest.get("state") != "running":
                objs = detect_objects(bgr, is_workspace=True)
                self.detected_ws_objects = objs
                for o in objs:
                    x, y, bw, bh = o["bbox_px"]
                    cv2.rectangle(bgr, (x, y), (x + bw, y + bh), (255, 220, 0), 1)
                    cv2.putText(bgr, o["label"], (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 1)
            if det is not None:
                px, py = int(det[0] * bgr.shape[1]), int(det[1] * bgr.shape[0])
                cv2.circle(bgr, (px, py), 24, (0, 255, 0), 3)
                cv2.drawMarker(bgr, (px, py), (0, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=24, thickness=2)
        elif name == "wrist" and det is not None:
            px, py = int(det[0] * bgr.shape[1]), int(det[1] * bgr.shape[0])
            cv2.drawMarker(bgr, (px, py), (0, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=22, thickness=2)

        tw, th = fit_size(bgr.shape[1], bgr.shape[0], cw, ch)
        if name == "workspace":
            x0 = (cv.winfo_width() - tw) // 2
            y0 = (cv.winfo_height() - th) // 2
            self._ws_render_rect = (x0, y0, tw, th)
        resized = cv2.resize(bgr, (tw, th))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        header = f"P6\n{tw} {th}\n255\n".encode()
        photo = tk.PhotoImage(master=self.root, data=header + rgb.tobytes(), format="PPM")
        self.photos[name] = photo
        self.rendered_keys[name] = key
        cv.itemconfigure(self.img_items[name], image=photo)
        cv.itemconfigure(self.txt_items[name], text="")
        self._center_canvas(name)

    def refresh(self):
        try:
            while True:
                kind, val = self.worker.events.get_nowait()
                if kind == "cmd_done":
                    self.busy = False
                elif kind == "info":
                    self.log_msg(val)
                elif kind == "error":
                    self.log_msg("❌ 错误: " + val)
        except queue.Empty:
            pass

        snap = self.worker.snapshot()
        self.latest = snap
        st = snap.get("state", "disconnected")
        connected = snap.get("connected", False)
        tq = snap.get("torque_enabled", False)

        if snap.get("has_target"):
            self.target_var.set(f"★ 目标：{snap.get('selected_label_zh', '已选中')}")
            self.target_lbl.configure(bg="#bbf7d0", fg="#14532d")
        else:
            self.target_var.set("目标：未选（在左侧画面鼠标点击物体，或点右侧按钮）")
            self.target_lbl.configure(bg="#fef3c7", fg="#92400e")

        if st == "disconnected":
            self.banner_var.set("未连接 · 请先关闭采集窗口，再点【1. 加载模型并连接】")
            self.banner.configure(bg="#e2e8f0", fg="#0f172a")
        elif st == "preview":
            self.banner_var.set("已连接（未上力矩）· 点【2. 回到 Home】准备")
            self.banner.configure(bg="#fef3c7", fg="#92400e")
        elif st == "homing":
            self.banner_var.set("⏳ 正在平缓回到 Home…")
            self.banner.configure(bg="#dbeafe", fg="#1e40af")
        elif st == "ready_at_home":
            self.banner_var.set("✓ 已就位 Home · 在左侧画面点击任意想抓的物体，然后按【空格 Space】开抓！")
            self.banner.configure(bg="#dcfce7", fg="#166534")
        elif st == "running":
            el = snap.get("run_elapsed_s", 0.0)
            self.banner_var.set(f"🤖 正在自动抓取【{snap.get('selected_label_zh','')}】({el:.1f}s) · 按【空格】暂停")
            self.banner.configure(bg="#bbf7d0", fg="#14532d")
        elif st == "paused":
            self.banner_var.set("⏸ 已暂停 · 按【H】回 Home 即可点选下一个物体继续抓！")
            self.banner.configure(bg="#fef08a", fg="#854d0e")

        if snap.get("error"):
            self.banner_var.set(f"⚠️ {snap['error']}")
            self.banner.configure(bg="#fecaca", fg="#7f1d1d")

        self.telemetry_var.set(
            f"闭环频率: {snap.get('loop_hz', 0.0):.1f} Hz  |  "
            f"MPS推理: {snap.get('infer_ms', 0.0):.1f} ms  |  "
            f"最高温度: {snap.get('max_temp_c', 0)} ℃  |  "
            f"电压: {snap.get('min_voltage_v', 0.0):.1f} V"
        )

        for cname in CAMERAS:
            fr = snap.get("frames", {}).get(cname)
            if fr:
                self._render_camera(cname, fr)

        sp = snap.get("student_pos")
        cp = snap.get("cmd_pos")
        temps = snap.get("student_temps", [0] * 6)
        for i in range(6):
            if connected and sp:
                c_str = f"->{cp[i]:4d}" if cp else ""
                self.joint_vars[i].set(f"{JOINT_NAMES[i]}\n当前:{sp[i]:4d}{c_str} ({temps[i]}℃)")
            else:
                self.joint_vars[i].set(f"{JOINT_NAMES[i]}\n—")

        def set_btn(btn, ok: bool):
            btn.configure(state="normal" if (ok and not self.busy) else "disabled")

        set_btn(self.btn_connect, not connected)
        set_btn(self.btn_disconnect, connected and st != "running")
        set_btn(self.btn_home, connected and st != "running")
        set_btn(self.btn_run, st in ("ready_at_home", "running", "paused"))
        self.btn_run.configure(text="⏸ 暂停保持 [空格]" if st == "running" else "▶ 3. 开始抓选定物体 [空格]")
        set_btn(self.btn_relax, connected and tq and st != "running")

        self.root.after(45, self.refresh)

    def on_close(self):
        if self.latest.get("torque_enabled"):
            if not messagebox.askokcancel("退出前卸力提醒", "黑臂当前带有力矩！请先托稳或放回桌面，再点击确定卸力退出。"):
                return
        self.worker.send("close")
        self.worker.done.wait(timeout=5.0)
        self.root.destroy()


def main():
    default_v45 = ROOT / "runs/teleop_act_v4_color_agnostic/checkpoints/best"
    default_v4 = ROOT / "runs/teleop_act_v4_multi/checkpoints/best"
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=default_v45 if default_v45.exists() else default_v4)
    args = parser.parse_args()
    root = tk.Tk()
    MultiObjectACTApp(root, checkpoint_dir=args.checkpoint)
    root.mainloop()


if __name__ == "__main__":
    main()
