#!/usr/bin/env python3
"""End-to-End SmolVLA Natural-Language Real-Robot Closed-Loop GUI (Zero YOLO / Zero HSV Rules).

Feeds raw dual-camera RGB images (workspace + wrist) + current 6-DOF joint state + natural language
instruction directly into our fine-tuned SmolVLA Flow-Matching policy on Apple Silicon MPS.
"""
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
from tkinter import messagebox

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "collection"))
sys.path.insert(0, str(ROOT / "scripts" / "training"))
sys.path.append(str(ROOT / ".venv" / "lib" / "python3.12" / "site-packages"))

from teleop_session import IDS, ServoBus, resolve_native_camera_config
from native_camera_pair import NativeCameraPair

JOINT_NAMES = ("1 底座", "2 肩部", "3 肘部", "4 腕俯仰", "5 腕旋转", "6 夹爪")
DEFAULT_HOME_TICKS = [2121, 2184, 1980, 2116, 2033, 2022]
# Mid-approach start pose (past the static home start/end pause trap)
DEFAULT_APPROACH_START_TICKS = [2110, 1980, 2500, 2240, 2030, 2022]

QUICK_PROMPTS = [
    ("🔴 红小方块", "Pick up the red cube and place it on the tray.", "#dc2626"),
    ("🔴 红圆柱", "Pick up the red cylinder and place it on the tray.", "#ef4444"),
    ("🟡 黄小方块", "Pick up the yellow cube and place it on the tray.", "#d97706"),
    ("🟤 棕小方块", "Pick up the brown cube and place it on the tray.", "#57534e"),
    ("🔵 蓝大方块", "Pick up the light blue cube and place it on the tray.", "#0284c7"),
    ("🟦 蓝长方体", "Pick up the long blue rectangular bar and place it on the tray.", "#0369a1"),
]


def setup_hf_cache():
    cache = ROOT / ".cache-act"
    os.environ["HF_HOME"] = str(cache / "huggingface")
    os.environ["HF_DATASETS_CACHE"] = str(cache / "datasets")
    os.environ["TORCH_HOME"] = str(cache / "torch")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def normalize_user_prompt(text: str) -> str:
    """Pass English instructions directly to SmolVLA; translate Chinese shorthand cleanly."""
    t = text.strip()
    if not t:
        return "Pick up the red cube and place it on the tray."
    if all(ord(c) < 128 for c in t):
        return t
    low = t.lower()
    if any(k in low for k in ("黄", "yellow")):
        return "Pick up the yellow cube and place it on the tray."
    if any(k in low for k in ("棕", "黑", "褐", "brown")):
        return "Pick up the brown cube and place it on the tray."
    if any(k in low for k in ("蓝", "青", "blue")):
        if any(k in low for k in ("长", "条", "bar")):
            return "Pick up the long blue rectangular bar and place it on the tray."
        return "Pick up the light blue cube and place it on the tray."
    if any(k in low for k in ("圆", "柱", "cyl")):
        return "Pick up the red cylinder and place it on the tray."
    return "Pick up the red cube and place it on the tray."


def fit_size(w: int, h: int, avail_w: int, avail_h: int) -> tuple[int, int]:
    if min(w, h, avail_w, avail_h) <= 0:
        return 480, 360
    scale = min(avail_w / w, avail_h / h)
    return max(1, int(w * scale)), max(1, int(h * scale))


class SmolVLARunner:
    INFER_HZ = 20.0
    HOME_STEP_TICKS = 24
    MAX_ARM_STEP_TICKS = 95
    MAX_ARM_LEAD_TICKS = 360
    TEMP_STOP_C = 63

    def __init__(self, checkpoint_dir: Path):
        self.checkpoint_dir = Path(checkpoint_dir).resolve()
        self.policy = None
        self.tokenizer = None
        self.stats: dict | None = None
        self.meta: dict | None = None
        self.device = "mps"
        self._torch = None

        self.stack: ExitStack | None = None
        self.student: ServoBus | None = None
        self.pair: NativeCameraPair | None = None
        self.robot_cfg: dict | None = None

        self.state = "disconnected"
        self.torque_enabled = False
        self.student_pos: list[int] | None = None
        self.cmd_pos: list[int] | None = None
        self.frames: dict = {}

        self.prompt_text = "Pick up the yellow cube and place it on the tray."
        self._lang_tokens = None
        self._lang_mask = None

        # SmolVLA predicts 50-step (2.5s) chunks; execute 42 steps (2.1s) per chunk so it
        # cleanly commits past any initial home hesitation before replanning!
        self.replan_interval = 42
        self.crossfade_steps = 5
        self.gripper_extra_squeeze = -10
        self._active_chunk: tuple[int, np.ndarray] | None = None
        self._prev_chunk: tuple[int, np.ndarray] | None = None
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
        self.status_note = "初始化中..."
        self.error: str | None = None

    @property
    def connected(self) -> bool:
        return self.student is not None and self.pair is not None and self.policy is not None

    def load_model(self):
        if self.policy is not None:
            return
        setup_hf_cache()
        import torch
        from transformers import AutoTokenizer
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        stats_p = self.checkpoint_dir / "normalization_stats.json"
        meta_p = self.checkpoint_dir / "smolvla_meta.json"
        if not stats_p.exists() or not meta_p.exists():
            raise RuntimeError(f"未找到 SmolVLA 权重元数据: {self.checkpoint_dir}")
        self.stats = json.loads(stats_p.read_text())
        self.meta = json.loads(meta_p.read_text())
        self._torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.policy = SmolVLAPolicy.from_pretrained(str(self.checkpoint_dir)).to(self.device)
        self.policy.config.empty_cameras = max(1, int(getattr(self.policy.config, "empty_cameras", 0)))
        self.policy.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(self.meta["vlm_model_name"])
        self.set_prompt(self.prompt_text)

    def set_prompt(self, text: str):
        self.prompt_text = normalize_user_prompt(text)
        if self.tokenizer is not None and self._torch is not None:
            enc = self.tokenizer(
                self.prompt_text + "\n",
                max_length=int(self.meta["max_lang_len"]),
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            self._lang_tokens = enc["input_ids"].long().to(self.device)
            self._lang_mask = enc["attention_mask"].bool().to(self.device)
        self.status_note = f"自然语言指令：{self.prompt_text}"

    def connect(self, robot_cfg_path: str, cam_cfg_path: str):
        if self.connected:
            return
        self.status_note = "正在加载 SmolVLA (500M) 到 MPS..."
        self.load_model()
        self.robot_cfg = json.loads(Path(robot_cfg_path).read_text())
        cam_cfg = resolve_native_camera_config(Path(cam_cfg_path))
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
            self.pair = NativeCameraPair(cam_cfg, duration=1800)
            self.torque_enabled = False
            self.state = "preview"
            self.status_note = f"SmolVLA 已就绪（{self.device}）！输入指令后先回 Home 再按 Space 运行"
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
            raise RuntimeError("请先连接设备")
        self._ensure_torque_on()
        self._active_chunk = None
        self._prev_chunk = None
        self.state = "homing"
        self.status_note = "回 Home 姿态中..."
        self.error = None

    def go_approach_start(self):
        if not self.connected:
            raise RuntimeError("请先连接设备")
        self._ensure_torque_on()
        self._active_chunk = None
        self._prev_chunk = None
        self.state = "goto_approach"
        self.status_note = "前往俯视起手位（跳过 Home 静态停顿区）..."
        self.error = None

    def start_running(self):
        if not self.connected:
            raise RuntimeError("请先连接设备")
        self._ensure_torque_on()
        self._active_chunk = None
        self._prev_chunk = None
        self._step_counter = 0
        self._run_start_time = time.monotonic()
        self.run_elapsed_s = 0.0
        self.state = "running"
        self.status_note = f"SmolVLA 端到端运行中：{self.prompt_text}"
        self.error = None

    def pause(self):
        if self.state in ("running", "homing", "goto_approach"):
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
        self._active_chunk = None
        self._prev_chunk = None
        if self.connected:
            self.state = "preview"
            self.status_note = "已卸力（预览模式）"

    def _predict_chunk(self, s_pos: list[int], frames: dict) -> np.ndarray:
        torch = self._torch
        t0 = time.perf_counter()

        s_arr = np.asarray(s_pos, dtype=np.float32)
        s_mean = np.asarray(self.stats["state"]["mean"], dtype=np.float32)
        s_std = np.asarray(self.stats["state"]["std"], dtype=np.float32)
        s_norm = torch.from_numpy((s_arr - s_mean) / s_std).unsqueeze(0).to(self.device)

        ws_bgr = cv2.imdecode(np.frombuffer(frames["workspace"]["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        wr_bgr = cv2.imdecode(np.frombuffer(frames["wrist"]["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        ws_320 = cv2.resize(ws_bgr, (320, 240), interpolation=cv2.INTER_AREA)
        wr_320 = cv2.resize(wr_bgr, (320, 240), interpolation=cv2.INTER_AREA)

        obs = {
            "observation.state": s_norm,
            "observation.language.tokens": self._lang_tokens,
            "observation.language.attention_mask": self._lang_mask,
        }
        for key, bgr in ((self.meta["ws_key"], ws_320), (self.meta["wr_key"], wr_320)):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
            obs[key] = torch.from_numpy(chw).unsqueeze(0).to(self.device, dtype=torch.float32) / 255.0

        with torch.no_grad():
            pred_norm = self.policy.predict_action_chunk(obs)[0].detach().cpu().numpy()

        a_mean = np.asarray(self.stats["action"]["mean"], dtype=np.float32)
        a_std = np.asarray(self.stats["action"]["std"], dtype=np.float32)
        pred_ticks = pred_norm * a_std + a_mean
        self.infer_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"[SmolVLA replan] infer={self.infer_ms:.0f}ms cur={s_pos} | "
            f"p0={pred_ticks[0].astype(int).tolist()} p25={pred_ticks[25].astype(int).tolist()} p45={pred_ticks[45].astype(int).tolist()}",
            flush=True,
        )
        return pred_ticks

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

    def tick(self):
        if not self.connected:
            return
        now = time.monotonic()
        if self._last_tick is not None and now > self._last_tick:
            inst_hz = 1.0 / (now - self._last_tick)
            self.loop_hz = inst_hz if self.loop_hz == 0.0 else (0.85 * self.loop_hz + 0.15 * inst_hz)
        self._last_tick = now

        s_pos = self.student.positions()
        frames = self.pair.latest()
        self.student_pos = s_pos
        self.frames = frames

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

        if self.state in ("homing", "goto_approach"):
            target_pose = (
                self._clamp_pose(self.meta.get("median_start_home_ticks") or DEFAULT_HOME_TICKS)
                if self.state == "homing"
                else self._clamp_pose(DEFAULT_APPROACH_START_TICKS)
            )
            cur = list(self.cmd_pos or s_pos)
            nxt, done = [], True
            for c, h in zip(cur, target_pose):
                d = h - c
                if abs(d) > self.HOME_STEP_TICKS:
                    nxt.append(c + (self.HOME_STEP_TICKS if d > 0 else -self.HOME_STEP_TICKS))
                    done = False
                else:
                    nxt.append(h)
            self._safe_write(nxt, s_pos, speed=750, acc=45)
            if done:
                was_home = self.state == "homing"
                self.state = "paused"
                self.status_note = "已回 Home 姿态，按 Space 启动 SmolVLA！" if was_home else "已到达俯视起手位，按 Space 启动 SmolVLA！"
        elif self.state == "running":
            self.run_elapsed_s = now - self._run_start_time
            if self.run_elapsed_s >= self.max_run_seconds:
                self.state = "paused"
                self.status_note = f"已运行 {self.max_run_seconds:.0f}s 自动暂停"
                return
            step_idx = self._step_counter
            need_replan = self._active_chunk is None or (step_idx - self._active_chunk[0] >= self.replan_interval)
            if need_replan:
                self._prev_chunk = self._active_chunk
                self._active_chunk = (step_idx, self._predict_chunk(s_pos, frames))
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
            self._step_counter += 1
            self._safe_write([int(round(x)) for x in target_vec], s_pos, speed=1100, acc=65)

    def disconnect(self):
        if self.student is not None:
            for i in IDS:
                try:
                    self.student.set_torque(i, False)
                except Exception:
                    pass
        if self.pair is not None:
            try:
                self.pair.close()
            except Exception:
                pass
        if self.stack is not None:
            try:
                self.stack.close()
            except Exception:
                pass
        self.student = None
        self.pair = None
        self.stack = None
        self.torque_enabled = False
        self.state = "disconnected"


class SmolVLAApp:
    def __init__(self, root: tk.Tk, ckpt: Path, robot_cfg: Path, cam_cfg: Path):
        self.root = root
        self.root.title("SmolVLA 端到端自然语言实机控制台（无 YOLO / 纯 VLM + Flow Matching）")
        self.root.geometry("1360x760")
        self.root.configure(bg="#111827")

        self.runner = SmolVLARunner(ckpt)
        self.robot_cfg_path = str(robot_cfg)
        self.cam_cfg_path = str(cam_cfg)
        self.cmd_q: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self._photo_ws = None
        self._photo_wr = None

        self._build_ui()
        self.root.bind("<space>", self._on_space)
        self.root.bind("<Escape>", lambda e: self.cmd_q.put(("pause", None)))
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.worker = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker.start()
        self._schedule_refresh()
        self.cmd_q.put(("connect", None))

    def _build_ui(self):
        top = tk.Frame(self.root, bg="#1f2937", padx=12, pady=8)
        top.pack(fill=tk.X)
        tk.Label(
            top,
            text="SmolVLA 端到端自然语言实机控制台（SmolVLM2-500M + Flow Matching）",
            fg="#f9fafb",
            bg="#1f2937",
            font=("PingFang SC", 14, "bold"),
        ).pack(side=tk.LEFT)
        self.lbl_state = tk.Label(top, text="加载模型中...", fg="#34d399", bg="#1f2937", font=("PingFang SC", 13, "bold"))
        self.lbl_state.pack(side=tk.RIGHT)

        main = tk.Frame(self.root, bg="#111827", padx=10, pady=8)
        main.pack(fill=tk.BOTH, expand=True)

        views = tk.Frame(main, bg="#111827")
        views.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        left = tk.Frame(views, bg="#0b1220", bd=1, relief=tk.SOLID)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        tk.Label(left, text="手外原始 RGB 画面（直接输入 SmolVLM2）", fg="#fde68a", bg="#0b1220", font=("PingFang SC", 11), pady=4).pack(fill=tk.X)
        self.ws_canvas = tk.Canvas(left, bg="#030712", highlightthickness=0)
        self.ws_canvas.pack(fill=tk.BOTH, expand=True)

        mid = tk.Frame(views, bg="#0b1220", bd=1, relief=tk.SOLID)
        mid.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(6, 0))
        tk.Label(mid, text="手腕原始 RGB 画面（直接输入 SmolVLM2）", fg="#93c5fd", bg="#0b1220", font=("PingFang SC", 11), pady=4).pack(fill=tk.X)
        self.wr_canvas = tk.Canvas(mid, bg="#030712", highlightthickness=0)
        self.wr_canvas.pack(fill=tk.BOTH, expand=True)

        right = tk.Frame(main, bg="#1f2937", width=360, padx=12, pady=10)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        tk.Label(right, text="1. 自然语言任务指令（中/英均可）", fg="#f3f4f6", bg="#1f2937", font=("PingFang SC", 12, "bold")).pack(
            anchor=tk.W, pady=(0, 6)
        )
        self.entry_prompt = tk.Entry(right, bg="#111827", fg="#f9fafb", insertbackground="#ffffff", font=("PingFang SC", 11))
        self.entry_prompt.pack(fill=tk.X, pady=(0, 6))
        self.entry_prompt.insert(0, "Pick up the yellow cube and place it on the tray.")
        self.entry_prompt.bind("<Return>", lambda e: self._apply_prompt(start=True))

        btn_grid = tk.Frame(right, bg="#1f2937")
        btn_grid.pack(fill=tk.X, pady=(0, 10))
        for idx, (zh, en, col) in enumerate(QUICK_PROMPTS):
            tk.Button(
                btn_grid,
                text=zh,
                bg=col,
                fg="#111827",
                font=("PingFang SC", 11, "bold"),
                relief=tk.FLAT,
                pady=5,
                command=lambda p=en: self._set_quick_prompt(p),
            ).grid(row=idx // 2, column=idx % 2, sticky="ew", padx=3, pady=3)
        btn_grid.columnconfigure(0, weight=1)
        btn_grid.columnconfigure(1, weight=1)

        tk.Label(right, text="2. 实机控制", fg="#f3f4f6", bg="#1f2937", font=("PingFang SC", 12, "bold")).pack(
            anchor=tk.W, pady=(4, 6)
        )
        tk.Button(
            right,
            text="开始 SmolVLA 端到端执行 (Space)",
            bg="#10b981",
            fg="#052e16",
            font=("PingFang SC", 13, "bold"),
            relief=tk.FLAT,
            pady=10,
            command=lambda: self._apply_prompt(start=True),
        ).pack(fill=tk.X, pady=(0, 6))

        row2 = tk.Frame(right, bg="#1f2937")
        row2.pack(fill=tk.X, pady=(0, 6))
        tk.Button(
            row2,
            text="俯视起手位(推荐)",
            bg="#0ea5e9",
            fg="#111827",
            font=("PingFang SC", 11, "bold"),
            relief=tk.FLAT,
            pady=6,
            command=lambda: self.cmd_q.put(("go_approach", None)),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(
            row2,
            text="回 Home",
            bg="#6b7280",
            fg="#111827",
            font=("PingFang SC", 11, "bold"),
            relief=tk.FLAT,
            pady=6,
            command=lambda: self.cmd_q.put(("go_home", None)),
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        row2b = tk.Frame(right, bg="#1f2937")
        row2b.pack(fill=tk.X, pady=(0, 6))
        tk.Button(
            row2b,
            text="暂停保持 (Esc)",
            bg="#f59e0b",
            fg="#111827",
            font=("PingFang SC", 11, "bold"),
            relief=tk.FLAT,
            pady=6,
            command=lambda: self.cmd_q.put(("pause", None)),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(
            row2b,
            text="安全卸力（托住臂）",
            bg="#dc2626",
            fg="#b91c1c",
            font=("PingFang SC", 11, "bold"),
            relief=tk.FLAT,
            pady=6,
            command=self._confirm_relax,
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        tk.Label(right, text="3. 实时状态", fg="#f3f4f6", bg="#1f2937", font=("PingFang SC", 12, "bold")).pack(
            anchor=tk.W, pady=(2, 4)
        )
        self.lbl_note = tk.Label(
            right,
            text="正在加载 SmolVLA...",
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
            text="Loop: -- Hz | SmolVLA: -- ms\nTemp: -- °C | Volt: -- V",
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

    def _set_quick_prompt(self, prompt: str):
        self.entry_prompt.delete(0, tk.END)
        self.entry_prompt.insert(0, prompt)
        self.cmd_q.put(("set_prompt", prompt))

    def _apply_prompt(self, start: bool = False):
        text = self.entry_prompt.get().strip()
        self.cmd_q.put(("set_prompt", text))
        if start:
            self.cmd_q.put(("start", None))

    def _on_space(self, event):
        if self.root.focus_get() == self.entry_prompt:
            return
        if self.runner.state == "running":
            self.cmd_q.put(("pause", None))
        else:
            self._apply_prompt(start=True)

    def _confirm_relax(self):
        if messagebox.askyesno("安全卸力确认", "请先用手托住黑臂或让其平稳落在桌面上，再确认卸力！"):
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
                    elif cmd == "set_prompt":
                        self.runner.set_prompt(arg)
                    elif cmd == "go_home":
                        self.runner.go_home()
                    elif cmd == "go_approach":
                        self.runner.go_approach_start()
                    elif cmd == "start":
                        self.runner.start_running()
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

    def _schedule_refresh(self):
        if self.stop_event.is_set():
            return
        self._refresh()
        self.root.after(50, self._schedule_refresh)

    def _draw_frame(self, canvas: tk.Canvas, frame: dict, attr: str):
        bgr = cv2.imdecode(np.frombuffer(frame["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return
        h, w = bgr.shape[:2]
        aw, ah = max(240, canvas.winfo_width()), max(180, canvas.winfo_height())
        dw, dh = fit_size(w, h, aw, ah)
        disp = cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA)
        ok, ppm = cv2.imencode(".ppm", disp)
        if ok:
            photo = tk.PhotoImage(data=ppm.tobytes())
            setattr(self, attr, photo)
            canvas.delete("all")
            canvas.create_image(aw // 2, ah // 2, image=photo, anchor=tk.CENTER)

    def _refresh(self):
        r = self.runner
        st_map = {
            "disconnected": ("连接/加载中...", "#9ca3af"),
            "preview": ("预览模式（未上力）", "#60a5fa"),
            "homing": ("回 Home 中...", "#fbbf24"),
            "goto_approach": ("前往俯视起手位...", "#38bdf8"),
            "running": (f"SmolVLA 运行中 ({r.run_elapsed_s:.1f}s)", "#34d399"),
            "paused": ("已暂停（保持力矩）", "#fbbf24"),
        }
        txt, col = st_map.get(r.state, (r.state, "#ffffff"))
        self.lbl_state.configure(text=txt, fg=col)
        note = r.error if r.error else r.status_note
        self.lbl_note.configure(text=note, fg="#fca5a5" if r.error else "#fde68a")
        self.lbl_metrics.configure(
            text=f"Loop: {r.loop_hz:4.1f} Hz | SmolVLA: {r.infer_ms:5.1f} ms\n"
            f"Max Temp: {r.max_temp_c:2d} °C | Min Volt: {r.min_voltage_v:3.1f} V"
        )
        if r.student_pos:
            self.lbl_joints.configure(text="\n".join(f"{n}: {v:4d}" for n, v in zip(JOINT_NAMES, r.student_pos)))
        if "workspace" in r.frames:
            self._draw_frame(self.ws_canvas, r.frames["workspace"], "_photo_ws")
        if "wrist" in r.frames:
            self._draw_frame(self.wr_canvas, r.frames["wrist"], "_photo_wr")

    def _on_close(self):
        if self.runner.torque_enabled:
            if not messagebox.askyesno("退出确认", "黑臂当前仍带力矩，退出会自动卸力。请先托住机械臂，确认退出？"):
                return
        self.stop_event.set()
        if self.worker is not None:
            self.worker.join(timeout=2.0)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="End-to-End SmolVLA Real-Robot GUI.")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/smolvla_multi_object/checkpoints/best")
    parser.add_argument("--robot-config", type=Path, default=ROOT / "configs/robot.teleop.local.json")
    parser.add_argument("--camera-config", type=Path, default=ROOT / "configs/cameras.teleop.local.json")
    args = parser.parse_args()
    root = tk.Tk()
    SmolVLAApp(root, args.checkpoint, args.robot_config, args.camera_config)
    root.mainloop()


if __name__ == "__main__":
    main()
