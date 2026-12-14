#!/usr/bin/env python3
"""Desktop GUI for SO-100 / Feetech Leader-Follower Teleoperation & 20Hz Dual-Camera ACT Data Collection."""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts" / "training"))
from teleop_session import CAMERAS, TeleopSession
from multi_object_tracker import (
    OBJECT_LABELS_ZH,
    detect_objects,
    pick_object_by_label,
    pick_object_near_point,
)

JOINT_NAMES = ("1 底座", "2 肩部", "3 肘部", "4 腕俯仰", "5 腕旋转", "6 夹爪")


def fit_size(w: int, h: int, avail_w: int, avail_h: int) -> tuple[int, int]:
    if min(w, h, avail_w, avail_h) <= 0:
        return 320, 240
    scale = min(avail_w / w, avail_h / h)
    return max(1, int(w * scale)), max(1, int(h * scale))


class SessionWorker:
    def __init__(self):
        self.cmds: queue.Queue = queue.Queue()
        self.events: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.snap: dict = {"connected": False, "state": "disconnected", "frames": {}, "success_count": 0}
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def send(self, cmd: str, *args):
        self.cmds.put((cmd, args))

    def snapshot(self) -> dict:
        with self.lock:
            return dict(self.snap)

    def _loop(self):
        session = TeleopSession()
        closing = False
        try:
            while not closing:
                t0 = time.monotonic()
                try:
                    while True:
                        cmd, args = self.cmds.get_nowait()
                        try:
                            if cmd == "close":
                                session.disconnect()
                                closing = True
                            elif cmd == "connect":
                                session.connect(*args)
                                self.events.put(("info", "双臂与双相机连接成功（当前为只读预览，黑臂未上力矩）"))
                            elif cmd == "disconnect":
                                session.disconnect()
                                self.events.put(("info", "已安全卸力并断开设备"))
                            elif cmd == "enable_teleop":
                                session.enable_teleop()
                                self.events.put(("info", "黑臂已上力矩，正在平缓对齐白臂姿态…"))
                            elif cmd == "disable_teleop":
                                session.disable_teleop()
                                self.events.put(("info", "已关闭黑臂六轴力矩（请确认黑臂已放稳）"))
                            elif cmd == "set_home":
                                session.set_home_pose()
                                self.events.put(("info", f"已保存当前黑臂姿态为起始 Home: {session.home_student_ticks}"))
                            elif cmd == "gripper_offset":
                                session.set_gripper_offset(*args)
                                self.events.put(("info", f"夹爪紧度偏移已更新为 {session.gripper_offset_ticks} 刻度"))
                            elif cmd == "start_rec":
                                session.start_recording(*args)
                                self.events.put(("beep", "start"))
                            elif cmd == "stop_rec":
                                session.stop_recording()
                                self.events.put(("beep", "stop"))
                            elif cmd == "label":
                                saved = session.label_recording(*args)
                                tag = "✓ 成功保存" if args[0] == "success" else "✗ 已丢弃"
                                self.events.put(("info", f"{tag}: {Path(saved).name} (累计成功 {session.success_count} 条)"))
                        except Exception as exc:
                            session.error = str(exc)
                            self.events.put(("error", str(exc)))
                        finally:
                            self.events.put(("cmd_done", cmd))
                except queue.Empty:
                    pass

                if not closing and session.connected:
                    try:
                        session.tick()
                    except Exception as exc:
                        session.error = str(exc)
                        self.events.put(("error", str(exc)))

                with self.lock:
                    self.snap = session.snapshot()

                if not closing:
                    target_hz = session.CONTROL_HZ if session.motion_enabled else 20.0
                    dt = time.monotonic() - t0
                    time.sleep(max(0.001, (1.0 / target_hz) - dt))
        finally:
            try:
                session.disconnect()
            except Exception:
                pass
            self.done.set()


class TeleopCollectionApp:
    def __init__(self, root: tk.Tk, target_episodes: int = 50, multi_object: bool = False, output_dir: str | None = None):
        self.root = root
        self.target_episodes = target_episodes
        self.multi_object = multi_object
        title = "多物体点选 · 主从遥操作示教采集 (ACT v4)" if multi_object else "主从遥操作与双视角示教采集 (SO-100 / ACT)"
        self.root.title(title)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(1360, max(980, sw - 60)), min(900, max(700, sh - 80))
        root.geometry(f"{w}x{h}+25+25")
        root.minsize(960, 680)

        self.worker = SessionWorker()
        self.busy = False
        self.photos: dict[str, tk.PhotoImage] = {}
        self.rendered_keys: dict[str, tuple] = {}
        self.latest: dict = {}
        self.detected_ws_objects: list[dict] = []
        self.selected_target: dict | None = None
        self._ws_render_rect: tuple[int, int, int, int] = (0, 0, 1, 1)  # (x0, y0, tw, th) on workspace canvas

        default_out = ROOT / ("data/teleop_multi_object" if multi_object else "data/teleop_demonstrations")
        self.robot_cfg_var = tk.StringVar(value=str(ROOT / "configs/robot.teleop.local.json"))
        self.cam_cfg_var = tk.StringVar(value=str(ROOT / "configs/cameras.teleop.local.json"))
        self.output_dir_var = tk.StringVar(value=str(output_dir or default_out))
        self.task_var = tk.StringVar(value="pick_selected_object_to_plate" if multi_object else "pick_red_cube_to_plate")

        self.banner_var = tk.StringVar(value="第 1 步：点击【1. 连接双臂与相机】查看实时画面")
        self.progress_var = tk.StringVar(value=f"成功示教：0 / {self.target_episodes} 条")
        self.target_var = tk.StringVar(value="当前目标：未选中（请在左侧画面用鼠标点一下要抓的物体）")
        self.per_obj_var = tk.StringVar(value="各物体进度：红圆:0 黄:0 棕:0 大蓝:0 长蓝:0 红块:0")
        self.home_var = tk.StringVar(value="起始姿态(Home)：未设置（开启跟随后摆好准备姿态点【设为Home】）")
        self.telemetry_var = tk.StringVar(value="控制频率: — Hz  |  最高温度: — ℃  |  电压: — V")
        self.offset_var = tk.StringVar(value="夹爪偏移: 0")
        self.joint_vars = [tk.StringVar(value=f"{name}: —") for name in JOINT_NAMES]

        self._build_ui()
        self._bind_keys()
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

        # Row 0: Header + Progress
        top = ttk.Frame(main)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        top.columnconfigure(0, weight=1)
        ttk.Label(top, text="白臂控黑臂 · 主从遥操作与 ACT 示教采集", style="Header.TLabel").grid(row=0, column=0, sticky="w")
        prog_frame = ttk.Frame(top)
        prog_frame.grid(row=0, column=1, sticky="e")
        ttk.Label(prog_frame, textvariable=self.progress_var, font=("Helvetica", 15, "bold"), foreground="#1d4ed8").pack(side="left", padx=(0, 10))
        self.pbar = ttk.Progressbar(prog_frame, orient="horizontal", length=200, mode="determinate", maximum=self.target_episodes)
        self.pbar.pack(side="left")

        # Row 1: Big status banner
        self.banner = tk.Label(
            main,
            textvariable=self.banner_var,
            bg="#e2e8f0",
            fg="#0f172a",
            font=("Helvetica", 15, "bold"),
            anchor="w",
            padx=14,
            pady=8,
        )
        self.banner.grid(row=1, column=0, sticky="ew", pady=(0, 8))

        # Row 2: Control Toolbar
        bar = ttk.Frame(main)
        bar.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        self.btn_connect = ttk.Button(bar, text="1. 连接双臂与相机", command=self.on_connect)
        self.btn_connect.pack(side="left", padx=(0, 6))

        self.btn_teleop = ttk.Button(bar, text="2. 开启主从跟随", command=self.on_enable_teleop)
        self.btn_teleop.pack(side="left", padx=6)

        self.btn_home = ttk.Button(bar, text="设为Home姿态", command=self.on_set_home)
        self.btn_home.pack(side="left", padx=6)

        self.btn_rec = ttk.Button(bar, text="● 开始录制 [空格]", command=self.on_toggle_record)
        self.btn_rec.pack(side="left", padx=12)

        self.btn_save = ttk.Button(bar, text="✓ 保存成功 [回车/S]", command=lambda: self.on_label("success"))
        self.btn_save.pack(side="left", padx=4)

        self.btn_discard = ttk.Button(bar, text="✗ 丢弃重录 [D]", command=lambda: self.on_label("discard"))
        self.btn_discard.pack(side="left", padx=4)

        self.btn_relax = ttk.Button(bar, text="放稳后卸力", command=self.on_disable_teleop)
        self.btn_relax.pack(side="right", padx=4)

        self.btn_disconnect = ttk.Button(bar, text="断开", command=self.on_disconnect)
        self.btn_disconnect.pack(side="right", padx=4)

        # Row 3: Multi-object target selector bar (shown in multi_object mode)
        if self.multi_object:
            main.rowconfigure(4, weight=1)
            sel_bar = ttk.Frame(main)
            sel_bar.grid(row=3, column=0, sticky="ew", pady=(0, 6))
            self.target_lbl = tk.Label(
                sel_bar, textvariable=self.target_var, bg="#fef3c7", fg="#92400e",
                font=("Helvetica", 12, "bold"), padx=10, pady=4
            )
            self.target_lbl.pack(side="left", padx=(0, 10))
            for lbl_key, short_zh in (
                ("red_cylinder", "红圆柱"),
                ("yellow_cube", "黄方块"),
                ("brown_cube", "棕方块"),
                ("blue_cube", "大蓝块"),
                ("blue_bar", "蓝长条"),
                ("red_cube", "红方块"),
            ):
                ttk.Button(sel_bar, text=short_zh, command=lambda k=lbl_key: self.on_select_by_label(k)).pack(side="left", padx=2)
            ttk.Label(sel_bar, textvariable=self.per_obj_var, foreground="#1e40af", font=("Helvetica", 11, "bold")).pack(side="right")
            cam_row, bot_row = 4, 5
        else:
            main.rowconfigure(3, weight=1)
            cam_row, bot_row = 3, 4

        # Dual camera canvases
        cam_area = ttk.Frame(main)
        cam_area.grid(row=cam_row, column=0, sticky="nsew", pady=(0, 8))
        cam_area.columnconfigure(0, weight=1)
        cam_area.columnconfigure(1, weight=1)
        cam_area.rowconfigure(0, weight=1)

        self.canvases: dict[str, tk.Canvas] = {}
        self.img_items: dict[str, int] = {}
        self.txt_items: dict[str, int] = {}
        self.cam_info_vars: dict[str, tk.StringVar] = {}

        titles = {"workspace": "手外全局相机 (Workspace - 确认无白臂/人手入镜)", "wrist": "黑臂腕部相机 (Wrist - 对准双指与红块)"}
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
            if cname == "workspace" and self.multi_object:
                cv.bind("<Button-1>", self.on_workspace_click)
            ivar = tk.StringVar(value="未连接")
            self.cam_info_vars[cname] = ivar
            ttk.Label(card, textvariable=ivar, foreground="#475569").grid(row=2, column=0, sticky="w")

        # Bottom: Home status + Gripper fine-tune + Joint readouts
        bottom = ttk.Frame(main)
        bottom.grid(row=bot_row, column=0, sticky="ew")
        bottom.columnconfigure(0, weight=1)

        info_row = ttk.Frame(bottom)
        info_row.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.home_label = tk.Label(
            info_row,
            textvariable=self.home_var,
            bg="#e2e8f0",
            fg="#1e293b",
            font=("Helvetica", 12, "bold"),
            padx=10,
            pady=4,
        )
        self.home_label.pack(side="left")

        grip_box = ttk.Frame(info_row)
        grip_box.pack(side="left", padx=18)
        ttk.Label(grip_box, textvariable=self.offset_var, font=("Helvetica", 12, "bold")).pack(side="left", padx=(0, 6))
        ttk.Button(grip_box, text="更紧 (-15)", command=lambda: self.on_adjust_gripper(-15)).pack(side="left", padx=2)
        ttk.Button(grip_box, text="归零", command=lambda: self.on_adjust_gripper(0, reset=True)).pack(side="left", padx=2)
        ttk.Button(grip_box, text="更松 (+15)", command=lambda: self.on_adjust_gripper(15)).pack(side="left", padx=2)

        ttk.Label(info_row, textvariable=self.telemetry_var, foreground="#334155").pack(side="right")

        joints_row = ttk.Frame(bottom)
        joints_row.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        for idx, jvar in enumerate(self.joint_vars):
            joints_row.columnconfigure(idx, weight=1)
            lbl = tk.Label(
                joints_row,
                textvariable=jvar,
                bg="#ffffff",
                fg="#0f172a",
                font=("Menlo", 11),
                relief="solid",
                bd=1,
                padx=6,
                pady=4,
            )
            lbl.grid(row=0, column=idx, sticky="ew", padx=2)

        self.log = tk.Text(bottom, height=3, bg="#0f172a", fg="#e2e8f0", font=("Menlo", 11), state="disabled")
        self.log.grid(row=2, column=0, sticky="ew")

    def _center_canvas(self, name: str):
        cv = self.canvases[name]
        w, h = max(1, cv.winfo_width()), max(1, cv.winfo_height())
        cv.coords(self.img_items[name], w // 2, h // 2)
        cv.coords(self.txt_items[name], w // 2, h // 2)

    def _bind_keys(self):
        self.root.bind("<space>", self._key_space)
        self.root.bind("<Return>", self._key_save)
        self.root.bind("s", self._key_save)
        self.root.bind("S", self._key_save)
        self.root.bind("d", self._key_discard)
        self.root.bind("D", self._key_discard)
        self.root.bind("<Escape>", lambda e: self.on_stop_only())

    def _is_typing(self, event) -> bool:
        return isinstance(event.widget, (tk.Entry, ttk.Entry, tk.Text))

    def _key_space(self, event):
        if self._is_typing(event):
            return
        self.on_toggle_record()
        return "break"

    def _key_save(self, event):
        if self._is_typing(event):
            return
        if self.latest.get("state") == "review":
            self.on_label("success")
        return "break"

    def _key_discard(self, event):
        if self._is_typing(event):
            return
        if self.latest.get("state") == "review":
            self.on_label("discard")
        return "break"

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
        self._send("connect", self.robot_cfg_var.get(), self.cam_cfg_var.get(), self.output_dir_var.get())

    def on_disconnect(self):
        if self.latest.get("motion_enabled"):
            if not messagebox.askokcancel("断开前卸力提醒", "黑臂当前带有力矩！请先用手扶稳或把黑臂放到桌面安全位置，再点击确定卸力断开。"):
                return
        self._send("disconnect")

    def on_enable_teleop(self):
        self._send("enable_teleop")

    def on_disable_teleop(self):
        if self.latest.get("motion_enabled"):
            if not messagebox.askokcancel("卸力提醒", "即将关闭黑臂六轴扭矩，请确认黑臂已放回桌面或用手托稳，防止下落。"):
                return
        self._send("disable_teleop")

    def on_set_home(self):
        self._send("set_home")

    def on_adjust_gripper(self, delta: int, reset: bool = False):
        cur = 0 if reset else int(self.latest.get("gripper_offset_ticks", 0)) + delta
        self._send("gripper_offset", cur)

    def on_workspace_click(self, event):
        if not self.multi_object or self.latest.get("state") == "recording":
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
            self.log_msg(f"点击 ({nx:.2f}, {ny:.2f}) 附近未识别到物体，请直接点物体中心")
            return
        self._set_selected_target(obj)

    def on_select_by_label(self, label: str):
        if self.latest.get("state") == "recording":
            return
        obj = pick_object_by_label(self.detected_ws_objects, label)
        if obj is None:
            self.log_msg(f"当前画面未检测到 {OBJECT_LABELS_ZH.get(label, label)}，请检查摆放或直接用鼠标点击")
            return
        self._set_selected_target(obj)

    def _set_selected_target(self, obj: dict):
        self.selected_target = {
            "label": obj["label"],
            "label_zh": obj["label_zh"],
            "color": obj["color"],
            "init_ws_xy": [round(obj["cx"], 4), round(obj["cy"], 4)],
            "init_lin_size": round(obj["lin_size"], 4),
            "init_aspect": round(obj["aspect"], 3),
        }
        self.target_var.set(f"★ 已锁定目标：{obj['label_zh']} ({obj['cx']:.2f}, {obj['cy']:.2f})")
        if hasattr(self, "target_lbl"):
            self.target_lbl.configure(bg="#bbf7d0", fg="#14532d")
        self.rendered_keys.pop("workspace", None)
        self.root.focus_set()

    def on_toggle_record(self):
        st = self.latest.get("state")
        if st == "recording":
            self._send("stop_rec")
        elif st == "following":
            if self.multi_object and self.selected_target is None:
                self.log_msg("⚠️ 请先在左侧画面上鼠标点一下这次要抓的目标物体，再按空格开录！")
                self.root.bell()
                return
            self._send("start_rec", self.task_var.get(), 45.0, self.selected_target)
        elif st == "review":
            self.log_msg("提示：请先按【回车/S】保存上一条，或按【D】丢弃，再按空格录下一条")
        else:
            self.log_msg("提示：请先连接并点击【2. 开启主从跟随】，再按空格开始录制")

    def on_stop_only(self):
        if self.latest.get("state") == "recording":
            self._send("stop_rec")

    def on_label(self, label: str):
        if self.latest.get("state") == "review":
            self._send("label", label)
            if self.multi_object:
                self.selected_target = None
                self.target_var.set("当前目标：未选中（请先在左侧画面点一下下一条要抓的物体）")
                if hasattr(self, "target_lbl"):
                    self.target_lbl.configure(bg="#fef3c7", fg="#92400e")

    def _render_camera(self, name: str, frame: dict):
        cv = self.canvases[name]
        cw, ch = max(1, cv.winfo_width() - 8), max(1, cv.winfo_height() - 8)
        sel_key = tuple(self.selected_target["init_ws_xy"]) if (name == "workspace" and self.selected_target) else None
        key = (frame["sequence"], cw, ch, sel_key)
        if self.rendered_keys.get(name) == key:
            return
        arr = np.frombuffer(frame["bytes"], dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return
        if name == "workspace" and self.multi_object:
            objs = detect_objects(bgr, is_workspace=True)
            self.detected_ws_objects = objs
            for o in objs:
                x, y, bw, bh = o["bbox_px"]
                cv2.rectangle(bgr, (x, y), (x + bw, y + bh), (255, 220, 0), 1)
                cv2.putText(bgr, o["label"], (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 1)
            if self.selected_target is not None:
                sx, sy = self.selected_target["init_ws_xy"]
                px, py = int(sx * bgr.shape[1]), int(sy * bgr.shape[0])
                cv2.circle(bgr, (px, py), 24, (0, 255, 0), 3)
                cv2.drawMarker(bgr, (px, py), (0, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=24, thickness=2)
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
                elif kind == "beep":
                    self.root.bell()
        except queue.Empty:
            pass

        snap = self.worker.snapshot()
        self.latest = snap
        st = snap.get("state", "disconnected")
        connected = snap.get("connected", False)
        motion = snap.get("motion_enabled", False)

        # Progress bar
        sc = snap.get("success_count", 0)
        self.progress_var.set(f"成功示教：{sc} / {self.target_episodes} 条")
        self.pbar["value"] = min(sc, self.target_episodes)
        if self.multi_object:
            plc = snap.get("per_label_counts", {})
            self.per_obj_var.set(
                f"红圆:{plc.get('red_cylinder',0)} 黄:{plc.get('yellow_cube',0)} "
                f"棕:{plc.get('brown_cube',0)} 大蓝:{plc.get('blue_cube',0)} "
                f"长蓝:{plc.get('blue_bar',0)} 红块:{plc.get('red_cube',0)}"
            )

        # Banner state
        if st == "disconnected":
            self.banner_var.set("未连接 · 点击【1. 连接双臂与相机】开始只读预览")
            self.banner.configure(bg="#e2e8f0", fg="#0f172a")
        elif st == "preview":
            self.banner_var.set("预览就绪（黑臂未上力矩）· 扶好白臂，点击【2. 开启主从跟随】平缓启动遥操作")
            self.banner.configure(bg="#fef3c7", fg="#92400e")
        elif st == "aligning":
            self.banner_var.set("⏳ 正在平缓对齐黑臂与白臂姿态，请保持白臂稳定 1～2 秒…")
            self.banner.configure(bg="#dbeafe", fg="#1e40af")
        elif st == "following":
            self.banner_var.set(
                "● 主从跟随中 · 先自由试抓确认手感；就绪后按【空格 Space】开始录制一条示教"
            )
            self.banner.configure(bg="#dcfce7", fg="#166534")
        elif st == "recording":
            fc = snap.get("frame_count", 0)
            el = snap.get("record_elapsed", 0.0)
            self.banner_var.set(f"🔴 正在录制 ({el:.1f}s | {fc} 帧) · 抓起红块放入圆盘并回Home后，按【空格 Space】停止")
            self.banner.configure(bg="#fee2e2", fg="#991b1b")
        elif st == "review":
            fc = snap.get("frame_count", 0)
            el = snap.get("record_elapsed", 0.0)
            self.banner_var.set(f"⏸ 录制已停止 ({el:.1f}s | {fc} 帧) · 按【回车 / S】保存为成功，失误请按【D】丢弃重录")
            self.banner.configure(bg="#fef08a", fg="#854d0e")

        if snap.get("error"):
            self.banner_var.set(f"⚠️ {snap['error']}")
            self.banner.configure(bg="#fecaca", fg="#7f1d1d")

        # Home indicator
        hdiff = snap.get("home_diff_deg")
        if hdiff is None:
            self.home_var.set("起始姿态(Home)：未设置（首次录制会自动记录，也可手动点【设为Home姿态】）")
            self.home_label.configure(bg="#e2e8f0", fg="#334155")
        elif hdiff <= 12.0:
            self.home_var.set(f"✓ 已对齐 Home 起始姿态 (最大关节差 {hdiff:.1f}°)")
            self.home_label.configure(bg="#bbf7d0", fg="#14532d")
        else:
            self.home_var.set(f"↺ 距 Home 起始姿态差 {hdiff:.1f}° (建议每次开录前与结束前回到 Home 附近)")
            self.home_label.configure(bg="#fed7aa", fg="#9a3412")

        # Gripper offset & telemetry
        off = snap.get("gripper_offset_ticks", 0)
        self.offset_var.set(f"夹爪偏移: {off:+d}")
        hz = snap.get("control_hz", 0.0)
        mt = snap.get("max_temp_c", 0)
        mv = snap.get("min_voltage_v", 0.0)
        self.telemetry_var.set(f"控制频率: {hz:.1f} Hz  |  最高温度: {mt} ℃  |  电压: {mv:.1f} V")

        # Cameras
        now_ns = time.monotonic_ns()
        for cname in CAMERAS:
            fr = snap.get("frames", {}).get(cname)
            if fr:
                self._render_camera(cname, fr)
                age_ms = (now_ns - fr["arrival_ns"]) / 1e6
                self.cam_info_vars[cname].set(f"帧 #{fr['sequence']}  |  延迟 {age_ms:.0f} ms")
            else:
                self.cam_info_vars[cname].set("未连接")

        # Joint readouts
        tp = snap.get("teacher_pos")
        sp = snap.get("student_pos")
        gp = snap.get("goal_pos")
        temps = snap.get("student_temps", [0] * 6)
        for i in range(6):
            if connected and tp and sp and gp:
                self.joint_vars[i].set(f"{JOINT_NAMES[i]}\n白:{tp[i]:4d} 黑:{sp[i]:4d}->{gp[i]:4d} ({temps[i]}℃)")
            else:
                self.joint_vars[i].set(f"{JOINT_NAMES[i]}\n—")

        # Button states
        def set_state(btn, ok: bool):
            btn.configure(state="normal" if (ok and not self.busy) else "disabled")

        set_state(self.btn_connect, not connected)
        set_state(self.btn_disconnect, connected and st != "recording")
        set_state(self.btn_teleop, connected and not motion and st != "review")
        set_state(self.btn_relax, connected and motion and st != "recording")
        set_state(self.btn_home, connected)
        set_state(self.btn_rec, st in ("following", "recording"))
        self.btn_rec.configure(text="■ 停止录制 [空格]" if st == "recording" else "● 开始录制 [空格]")
        set_state(self.btn_save, st == "review")
        set_state(self.btn_discard, st == "review")

        self.root.after(45, self.refresh)

    def on_close(self):
        if self.latest.get("motion_enabled"):
            if not messagebox.askokcancel("退出前卸力提醒", "黑臂当前带有力矩！请先将黑臂放稳在桌面或用手托住，再点击确定卸力并退出。"):
                return
        self.worker.send("close")
        self.worker.done.wait(timeout=5.0)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-episodes", type=int, default=50)
    parser.add_argument("--multi-object", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    root = tk.Tk()
    TeleopCollectionApp(root, target_episodes=args.target_episodes, multi_object=args.multi_object, output_dir=args.output_dir)
    root.mainloop()


if __name__ == "__main__":
    main()
