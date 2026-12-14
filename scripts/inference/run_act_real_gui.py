#!/usr/bin/env python3
"""Closed-loop 20Hz Real-Robot ACT Inference GUI with Temporal Ensembling & Multi-Layer Safety."""
from __future__ import annotations

import argparse
from collections import deque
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
# Append main .venv site-packages at end so pure-Python pyserial is available inside .venv-act
sys.path.append(str(ROOT / ".venv" / "lib" / "python3.12" / "site-packages"))

from teleop_session import CAMERAS, IDS, ServoBus, resolve_native_camera_config
from native_camera_pair import NativeCameraPair
from visual_env_features import build_env_state_vector
from contextlib import ExitStack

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


class ACTRealRunner:
    """Owns Student ServoBus + NativeCameraPair + ACTPolicy on MPS."""

    INFER_HZ = 20.0
    HOME_STEP_TICKS = 22        # ~40 deg/s smooth glide to Home at 20Hz
    MAX_ARM_STEP_TICKS = 95     # ~8.3 deg per 50ms max step speed guard
    MAX_ARM_LEAD_TICKS = 360    # prevent excessive windup if obstructed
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

        self.state = "disconnected"  # disconnected | preview | homing | ready_at_home | running | paused
        self.torque_enabled = False
        self.student_pos: list[int] | None = None
        self.cmd_pos: list[int] | None = None
        self.raw_pred_pos: list[int] | None = None
        self.frames: dict = {}

        self.replan_interval = 10      # Execute 10-step (0.5s) coherent sub-chunks to eliminate frame-to-frame jitter
        self.crossfade_steps = 4       # Smooth 4-step cosine blend across chunk replanning boundaries
        self.gripper_extra_squeeze = -10  # Only applied when actively closing tight (< 2095)
        self._active_chunk: tuple[int, np.ndarray] | None = None
        self._prev_chunk: tuple[int, np.ndarray] | None = None
        self._state_history: deque[np.ndarray] = deque(maxlen=25)
        self.detected_xy: dict[str, tuple[float, float] | None] = {"workspace": None, "wrist": None}
        self._step_counter = 0
        self._run_start_time = 0.0
        self.run_elapsed_s = 0.0
        self.max_run_seconds = 45.0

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

        obs = {"observation.state": s_norm}
        resized_bgrs = {}
        for cname in CAMERAS:
            raw = np.frombuffer(frames[cname]["bytes"], dtype=np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            resized = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
            resized_bgrs[cname] = resized
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
            img_t = torch.from_numpy(chw).unsqueeze(0).to(self.device, dtype=torch.float32) / 255.0
            obs[f"observation.images.{cname}"] = (img_t - self._imagenet_mean) / self._imagenet_std

        # Compute sub-pixel red block coordinates + causal motion history
        p5 = self._state_history[-6] if len(self._state_history) >= 6 else s_arr
        p15 = self._state_history[-16] if len(self._state_history) >= 16 else (
            self._state_history[0] if len(self._state_history) > 0 else s_arr
        )
        env_raw, det_pts = build_env_state_vector(resized_bgrs["workspace"], resized_bgrs["wrist"], s_arr, p5, p15)
        self.detected_xy = {"workspace": det_pts["workspace_xy"], "wrist": det_pts["wrist_xy"]}

        if self.bundle.get("use_visual_env_state"):
            e_mean = np.asarray(stats["env_state"]["mean"], dtype=np.float32)
            e_std = np.asarray(stats["env_state"]["std"], dtype=np.float32)
            e_norm = torch.from_numpy((env_raw - e_mean) / e_std).unsqueeze(0).to(self.device)
            obs["observation.environment_state"] = e_norm

        with torch.no_grad():
            pred_norm = self.policy.predict_action_chunk(obs)[0].cpu().numpy()  # (chunk_size, 6)

        a_mean = np.asarray(stats["action"]["mean"], dtype=np.float32)
        a_std = np.asarray(stats["action"]["std"], dtype=np.float32)
        pred_ticks = pred_norm * a_std + a_mean
        self.infer_ms = (time.perf_counter() - t0) * 1000.0
        return pred_ticks

    def _step_policy(self, step_idx: int, s_pos: list[int], frames: dict) -> list[int]:
        self._state_history.append(np.asarray(s_pos, dtype=np.float32))

        # Monotonic, jitter-free receding-horizon chunk execution (replan every 10 steps = 0.5s)
        need_replan = self._active_chunk is None or (step_idx - self._active_chunk[0] >= self.replan_interval)
        if need_replan:
            self._prev_chunk = self._active_chunk
            new_chunk = self._predict_chunk_ticks(s_pos, frames)
            self._active_chunk = (step_idx, new_chunk)

        act_origin, act_chunk = self._active_chunk
        act_off = min(len(act_chunk) - 1, max(0, step_idx - act_origin))
        target_vec = act_chunk[act_off].astype(np.float64).copy()

        # Smooth 4-step cosine cross-fade from previous chunk into new chunk (zero boundary jump!)
        if self._prev_chunk is not None and act_off < self.crossfade_steps:
            prev_origin, prev_chunk = self._prev_chunk
            prev_off = step_idx - prev_origin
            if 0 <= prev_off < len(prev_chunk):
                alpha = (act_off + 1.0) / (self.crossfade_steps + 1.0)  # 0.2, 0.4, 0.6, 0.8
                target_vec = alpha * target_vec + (1.0 - alpha) * prev_chunk[prev_off].astype(np.float64)

        # Gentle low-pass damping on 5 arm joints to eliminate 3D-printed link micro-vibration
        if self.cmd_pos is not None:
            for j_idx in range(5):
                target_vec[j_idx] = 0.72 * target_vec[j_idx] + 0.28 * float(self.cmd_pos[j_idx])

        # Only add extra closing squeeze when actively commanding tight grasp (<2095)
        if target_vec[5] < 2095:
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
                    raise RuntimeError(f"相机帧延迟过高 ({max_age_ms:.0f}ms)，已自动暂停保持")

                ensembled = self._step_policy(self._step_counter, s_pos, frames)
                self.raw_pred_pos = ensembled
                self._step_counter += 1

                safe_cmd = []
                for idx, (j, cur_s, prev_c, target) in enumerate(
                    zip(self.robot_cfg["joints"], s_pos, self.cmd_pos, ensembled)
                ):
                    lo, hi = j["student_range"]
                    t = max(lo, min(hi, target))
                    if idx < 5:
                        # Rate limit per 50ms step + lead limit vs actual servo position
                        step = max(-self.MAX_ARM_STEP_TICKS, min(self.MAX_ARM_STEP_TICKS, t - prev_c))
                        t = prev_c + step
                        lead = max(-self.MAX_ARM_LEAD_TICKS, min(self.MAX_ARM_LEAD_TICKS, t - cur_s))
                        t = cur_s + lead
                    else:
                        # Gripper allows firm closing squeeze
                        step = max(-160, min(160, t - prev_c))
                        t = prev_c + step
                    t = max(lo, min(hi, int(round(t))))
                    safe_cmd.append(t)

                self.student.sync_write_goals(safe_cmd, speed=1100, acc=65)
                self.cmd_pos = safe_cmd

                if self.run_elapsed_s >= self.max_run_seconds:
                    self.state = "paused"

            # Staggered temperature & voltage monitor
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
                    raise RuntimeError(f"ID {axis_id} 温度达 {temp}℃，已暂停动作保持")

    def snapshot(self) -> dict:
        ep = self.bundle.get("epoch") if self.bundle else None
        return {
            "connected": self.connected,
            "state": self.state,
            "torque_enabled": self.torque_enabled,
            "checkpoint": str(self.checkpoint_dir),
            "model_epoch": ep,
            "student_pos": self.student_pos,
            "cmd_pos": self.cmd_pos,
            "raw_pred_pos": self.raw_pred_pos,
            "frames": dict(self.frames),
            "infer_ms": round(self.infer_ms, 1),
            "loop_hz": round(self.loop_hz, 1),
            "run_elapsed_s": round(self.run_elapsed_s, 1),
            "max_temp_c": self.max_temp_c,
            "student_temps": list(self.student_temps),
            "min_voltage_v": self.min_voltage_v,
            "detected_xy": dict(self.detected_xy),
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


class InferWorker:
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
        runner = ACTRealRunner(self.checkpoint_dir)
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
                                mae = runner.bundle.get("validation", {}).get("mae_deg")
                                self.events.put(("info", f"已加载 ACT 模型 (Epoch {ep}, 验证MAE={mae}°) 并连接黑臂与双相机"))
                            elif cmd == "disconnect":
                                runner.disconnect()
                                self.events.put(("info", "已安全卸力并断开连接"))
                            elif cmd == "home":
                                runner.go_home()
                                self.events.put(("info", "正在平缓回到 Home 起始姿态…"))
                            elif cmd == "start":
                                runner.start_inference()
                                self.events.put(("info", "▶ 开始 ACT 20Hz 闭环自动抓放！"))
                            elif cmd == "pause":
                                runner.pause_inference()
                                self.events.put(("info", "⏸ 已暂停动作并保持当前位置"))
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


class ACTRealApp:
    def __init__(self, root: tk.Tk, checkpoint_dir: Path):
        self.root = root
        self.checkpoint_dir = checkpoint_dir
        self.root.title("ACT 实机闭环自动抓放控制台 (20Hz + 时间集成平滑)")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(1320, max(960, sw - 60)), min(860, max(640, sh - 90))
        root.geometry(f"{w}x{h}+30+30")

        self.worker = InferWorker(checkpoint_dir)
        self.busy = False
        self.photos: dict[str, tk.PhotoImage] = {}
        self.rendered_keys: dict[str, tuple] = {}
        self.latest: dict = {}

        self.robot_cfg_var = tk.StringVar(value=str(ROOT / "configs/robot.teleop.local.json"))
        self.cam_cfg_var = tk.StringVar(value=str(ROOT / "configs/cameras.teleop.local.json"))

        self.banner_var = tk.StringVar(value="第 1 步：点击【1. 加载模型并连接】")
        self.telemetry_var = tk.StringVar(value="闭环频率: — Hz  |  模型推理: — ms  |  最高温度: — ℃  |  电压: — V")
        self.joint_vars = [tk.StringVar(value=f"{name}: —") for name in JOINT_NAMES]

        self._build_ui()
        self.root.bind("<space>", self._on_space)
        self.root.bind("h", lambda e: self.on_home())
        self.root.bind("H", lambda e: self.on_home())
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(50, self.refresh)

    def _build_ui(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f8fafc")
        style.configure("TLabel", background="#f8fafc", foreground="#0f172a", font=("Helvetica", 12))
        style.configure("Header.TLabel", font=("Helvetica", 20, "bold"))
        style.configure("TButton", font=("Helvetica", 12, "bold"), padding=(12, 8))

        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(3, weight=1)

        top = ttk.Frame(main)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        top.columnconfigure(0, weight=1)
        ttk.Label(top, text="ACT 实机闭环推理 · 自动抓取红块放入圆盘", style="Header.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(top, text=f"权重: {self.checkpoint_dir.parent.parent.name}/{self.checkpoint_dir.name}", foreground="#334155").grid(row=0, column=1, sticky="e")

        self.banner = tk.Label(
            main, textvariable=self.banner_var, bg="#e2e8f0", fg="#0f172a", font=("Helvetica", 15, "bold"), anchor="w", padx=14, pady=8
        )
        self.banner.grid(row=1, column=0, sticky="ew", pady=(0, 8))

        bar = ttk.Frame(main)
        bar.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        self.btn_connect = ttk.Button(bar, text="1. 加载模型并连接", command=self.on_connect)
        self.btn_connect.pack(side="left", padx=(0, 6))

        self.btn_home = ttk.Button(bar, text="2. 回到 Home 起点 [H]", command=self.on_home)
        self.btn_home.pack(side="left", padx=6)

        self.btn_run = ttk.Button(bar, text="▶ 3. 开始自动抓放 [空格]", command=self.on_toggle_run)
        self.btn_run.pack(side="left", padx=12)

        self.btn_relax = ttk.Button(bar, text="放稳后卸力", command=self.on_relax)
        self.btn_relax.pack(side="right", padx=4)

        self.btn_disconnect = ttk.Button(bar, text="断开", command=self.on_disconnect)
        self.btn_disconnect.pack(side="right", padx=4)

        cam_area = ttk.Frame(main)
        cam_area.grid(row=3, column=0, sticky="nsew", pady=(0, 8))
        cam_area.columnconfigure(0, weight=1)
        cam_area.columnconfigure(1, weight=1)
        cam_area.rowconfigure(0, weight=1)

        self.canvases: dict[str, tk.Canvas] = {}
        self.img_items: dict[str, int] = {}
        self.txt_items: dict[str, int] = {}
        titles = {"workspace": "手外全局相机 (Workspace)", "wrist": "黑臂腕部相机 (Wrist)"}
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

        bottom = ttk.Frame(main)
        bottom.grid(row=4, column=0, sticky="ew")
        bottom.columnconfigure(0, weight=1)

        ttk.Label(bottom, textvariable=self.telemetry_var, font=("Helvetica", 12, "bold"), foreground="#1e293b").grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )

        joints_row = ttk.Frame(bottom)
        joints_row.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        for idx, jvar in enumerate(self.joint_vars):
            joints_row.columnconfigure(idx, weight=1)
            lbl = tk.Label(
                joints_row, textvariable=jvar, bg="#ffffff", fg="#0f172a", font=("Menlo", 11), relief="solid", bd=1, padx=6, pady=4
            )
            lbl.grid(row=0, column=idx, sticky="ew", padx=2)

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

    def on_toggle_run(self):
        st = self.latest.get("state")
        if st == "running":
            self._send("pause")
        elif st in ("ready_at_home", "paused"):
            self._send("start")
        elif st == "preview":
            self.log_msg("提示：请先点【2. 回到 Home 起点】，摆好红块后再按空格开始自动抓放")

    def _on_space(self, event):
        self.on_toggle_run()
        return "break"

    def on_relax(self):
        if self.latest.get("torque_enabled"):
            if not messagebox.askokcancel("卸力提醒", "即将关闭黑臂六轴扭矩，请先用手托稳或把黑臂放回桌面！"):
                return
        self._send("relax")

    def on_disconnect(self):
        if self.latest.get("torque_enabled"):
            if not messagebox.askokcancel("断开提醒", "黑臂当前带有力矩，请先托稳机械臂再点击确定卸力断开。"):
                return
        self._send("disconnect")

    def _render_camera(self, name: str, frame: dict):
        cv = self.canvases[name]
        cw, ch = max(1, cv.winfo_width() - 8), max(1, cv.winfo_height() - 8)
        det = self.latest.get("detected_xy", {}).get(name)
        key = (frame["sequence"], cw, ch, det)
        if self.rendered_keys.get(name) == key:
            return
        arr = np.frombuffer(frame["bytes"], dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return
        tw, th = fit_size(bgr.shape[1], bgr.shape[0], cw, ch)
        resized = cv2.resize(bgr, (tw, th))
        if det is not None:
            px, py = int(det[0] * tw), int(det[1] * th)
            cv2.drawMarker(resized, (px, py), (0, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2)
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

        if st == "disconnected":
            self.banner_var.set("未连接 · 请先关闭采集窗口，再点【1. 加载模型并连接】")
            self.banner.configure(bg="#e2e8f0", fg="#0f172a")
        elif st == "preview":
            self.banner_var.set("已连接（黑臂未上力矩）· 清空臂身周围障碍后，点击【2. 回到 Home 起点】")
            self.banner.configure(bg="#fef3c7", fg="#92400e")
        elif st == "homing":
            self.banner_var.set("⏳ 正在平缓回到 Home 准备姿态…")
            self.banner.configure(bg="#dbeafe", fg="#1e40af")
        elif st == "ready_at_home":
            self.banner_var.set("✓ 已就位 Home 起点 · 摆好红块后，按【空格 Space】启动 ACT 自动抓放！")
            self.banner.configure(bg="#dcfce7", fg="#166534")
        elif st == "running":
            el = snap.get("run_elapsed_s", 0.0)
            self.banner_var.set(f"🤖 ACT 正在自动抓放 ({el:.1f}s) · 完成后或需急停请按【空格 Space】暂停")
            self.banner.configure(bg="#bbf7d0", fg="#14532d")
        elif st == "paused":
            self.banner_var.set("⏸ 已暂停保持 · 换位置再测请按【H】回 Home，继续请按【空格】，结束请点【放稳后卸力】")
            self.banner.configure(bg="#fef08a", fg="#854d0e")

        if snap.get("error"):
            self.banner_var.set(f"⚠️ {snap['error']}")
            self.banner.configure(bg="#fecaca", fg="#7f1d1d")

        self.telemetry_var.set(
            f"闭环频率: {snap.get('loop_hz', 0.0):.1f} Hz  |  "
            f"MPS推理耗时: {snap.get('infer_ms', 0.0):.1f} ms  |  "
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
        self.btn_run.configure(text="⏸ 暂停保持 [空格]" if st == "running" else "▶ 3. 开始自动抓放 [空格]")
        set_btn(self.btn_relax, connected and tq and st != "running")

        self.root.after(45, self.refresh)

    def on_close(self):
        if self.latest.get("torque_enabled"):
            if not messagebox.askokcancel("退出前卸力提醒", "黑臂当前带有力矩！请先用手托稳或把黑臂放回桌面，再点击确定卸力退出。"):
                return
        self.worker.send("close")
        self.worker.done.wait(timeout=5.0)
        self.root.destroy()


def main():
    default_v3 = ROOT / "runs/teleop_act_50ep_v3_hybrid/checkpoints/latest"
    default_v2 = ROOT / "runs/teleop_act_50ep_v2_exact/checkpoints/best"
    default_v1 = ROOT / "runs/teleop_act_50ep_v1_polished/checkpoints/best"
    chosen = default_v3 if default_v3.exists() else (default_v2 if default_v2.exists() else default_v1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=chosen)
    args = parser.parse_args()
    root = tk.Tk()
    ACTRealApp(root, checkpoint_dir=args.checkpoint)
    root.mainloop()


if __name__ == "__main__":
    main()
