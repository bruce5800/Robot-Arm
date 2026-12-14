#!/usr/bin/env python3
"""Leader-Follower (Teacher->Student) smooth 40Hz teleoperation + 20Hz dual-camera episode recorder."""
from __future__ import annotations

import json
import math
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vendor" / "feetech_sdk"))
sys.path.insert(0, str(ROOT / "scripts" / "collection"))

import serial
from scservo_sdk import COMM_SUCCESS, GroupSyncRead, PortHandler, sms_sts
from native_camera_pair import NativeCameraPair

IDS = (1, 2, 3, 4, 5, 6)
CAMERAS = ("workspace", "wrist")
TICKS_TO_RAD = (2.0 * math.pi) / 4096.0
RAD_TO_DEG = 180.0 / math.pi


def atomic_json(path: Path, value: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def resolve_native_camera_config(cam_cfg_path: Path) -> dict:
    """Resolve current macOS AVFoundation unique_id by exact ID or distinct USB Vendor/Product model."""
    cfg = json.loads(Path(cam_cfg_path).read_text())
    cache = Path(tempfile.gettempdir()) / "robot_camera_swift_module_cache"
    script = Path(__file__).with_name("list_cameras.swift")
    res = subprocess.run(
        ["swift", "-module-cache-path", str(cache), str(script)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if res.returncode != 0:
        raise RuntimeError("相机枚举失败：" + res.stderr[-500:])
    inventory = json.loads(res.stdout)
    for cam in cfg["cameras"]:
        uid = cam.get("device_unique_id")
        usb_model = cam.get("usb_model")
        exact = [d for d in inventory if d.get("unique_id") == uid]
        if len(exact) == 1:
            cam["device_index"] = exact[0]["index"]
            continue
        if usb_model:
            by_model = [d for d in inventory if d.get("model") == usb_model]
            if len(by_model) == 1:
                cam["device_unique_id"] = by_model[0]["unique_id"]
                cam["device_index"] = by_model[0]["index"]
                continue
        raise RuntimeError(f"未找到相机 {cam.get('name')} (uid={uid}, model={usb_model})，请检查USB连接")
    return cfg


class ServoBus:
    def __init__(self, port_name: str, stack: ExitStack, baud: int = 1_000_000):
        self.port_name = port_name
        self.link = serial.Serial(port=None, baudrate=baud, timeout=0, write_timeout=0.1, exclusive=True)
        self.link.rts = self.link.dtr = False
        self.link.port = port_name
        self.link.open()
        stack.callback(self._safe_close)
        port = PortHandler(port_name)
        port.ser = self.link
        port.is_open = True
        port.tx_time_per_byte = 10000.0 / baud
        port.getCurrentTime = lambda: time.monotonic() * 1000.0
        self.sdk = sms_sts(port)
        self.reader = GroupSyncRead(self.sdk, 56, 2)
        for i in IDS:
            if not self.reader.addParam(i):
                raise RuntimeError(f"{port_name} GroupSyncRead addParam failed: ID {i}")
        self.use_sync_read = True

    def _safe_close(self):
        try:
            self.link.close()
        except Exception:
            pass

    def byte(self, i: int, addr: int) -> int:
        v, comm, err = self.sdk.read1ByteTxRx(i, addr)
        if comm != COMM_SUCCESS:
            raise RuntimeError(f"{self.port_name} ID {i} read1Byte({addr}) comm={comm}")
        return v

    def word(self, i: int, addr: int) -> int:
        v, comm, err = self.sdk.read2ByteTxRx(i, addr)
        if comm != COMM_SUCCESS:
            raise RuntimeError(f"{self.port_name} ID {i} read2Byte({addr}) comm={comm}")
        return v

    def inspect_preflight(self, expect_torque_off: bool = True) -> list[dict]:
        info = []
        for i in IDS:
            model, comm, err = self.sdk.ping(i)
            if comm != COMM_SUCCESS:
                raise RuntimeError(f"{self.port_name} ID {i} 无响应 (comm={comm})，请检查供电与接线")
            if model != 0x0309:
                raise RuntimeError(f"{self.port_name} ID {i} 型号异常: {model:#x}")
            mode = self.byte(i, 33)
            if mode != 0:
                raise RuntimeError(f"{self.port_name} ID {i} 不是位置模式 (mode={mode})")
            tq = self.byte(i, 40)
            if expect_torque_off and tq != 0:
                raise RuntimeError(f"{self.port_name} ID {i} 扭矩已开启，请先安全卸力")
            volt = self.byte(i, 62) / 10.0
            if not (6.0 <= volt <= 8.5):
                raise RuntimeError(f"{self.port_name} ID {i} 电压异常: {volt:.1f}V")
            temp = self.byte(i, 63)
            pos = self.read_pos_single(i)
            info.append({"id": i, "pos": pos, "torque": tq, "voltage_v": volt, "temp_c": temp})
        # Test sync read once
        try:
            self._sync_positions()
            self.use_sync_read = True
        except Exception:
            time.sleep(0.03)
            self.link.reset_input_buffer()
            self.sdk.portHandler.is_using = False
            self.use_sync_read = False
        return info

    def read_pos_single(self, i: int) -> int:
        pos, comm, _ = self.sdk.ReadPos(i)
        if comm != COMM_SUCCESS:
            raise RuntimeError(f"{self.port_name} ID {i} ReadPos 失败 comm={comm}")
        return int(pos)

    def _sync_positions(self) -> list[int]:
        res = self.reader.txRxPacket()
        if res != COMM_SUCCESS or not self.reader.last_result:
            raise RuntimeError(f"{self.port_name} 同步读失败 comm={res}")
        out = []
        for i in IDS:
            avail, _ = self.reader.isAvailable(i, 56, 2)
            if not avail:
                raise RuntimeError(f"{self.port_name} 同步读缺少 ID {i}")
            out.append(int(self.sdk.scs_tohost(self.reader.getData(i, 56, 2), 15)))
        return out

    def positions(self) -> list[int]:
        for attempt in range(2):
            try:
                if self.use_sync_read:
                    return self._sync_positions()
                return [self.read_pos_single(i) for i in IDS]
            except Exception:
                if attempt == 1:
                    raise
                time.sleep(0.005)
                self.link.reset_input_buffer()
                self.sdk.portHandler.is_using = False
        raise RuntimeError("读取关节位置失败")

    def write_single_pos(self, i: int, target: int, speed: int = 100, acc: int = 10):
        comm, _ = self.sdk.WritePosEx(i, int(target), int(speed), int(acc))
        if comm != COMM_SUCCESS:
            raise RuntimeError(f"{self.port_name} ID {i} 写入目标失败 comm={comm}")

    def set_torque(self, i: int, enabled: bool):
        val = 1 if enabled else 0
        comm, _ = self.sdk.write1ByteTxRx(i, 40, val)
        if comm != COMM_SUCCESS:
            raise RuntimeError(f"{self.port_name} ID {i} 写扭矩失败 comm={comm}")
        readback = self.byte(i, 40)
        if readback != val:
            raise RuntimeError(f"{self.port_name} ID {i} 扭矩状态未确认 (读回={readback})")

    def sync_write_goals(self, targets: list[int], speed: int = 1400, acc: int = 80):
        group = self.sdk.groupSyncWrite
        group.clearParam()
        try:
            for i, t in zip(IDS, targets):
                if not self.sdk.SyncWritePosEx(i, int(t), int(speed), int(acc)):
                    raise RuntimeError(f"SyncWritePosEx 参数失败 ID {i}")
            comm = group.txPacket()
            if comm != COMM_SUCCESS:
                raise RuntimeError(f"同步写入失败 comm={comm}")
        finally:
            group.clearParam()


class AsyncEpisodeRecorder:
    """Non-blocking background writer for 20Hz images + JSONL frames."""

    def __init__(self, output_root: Path, metadata: dict, robot_cfg: dict, cam_cfg: dict):
        output_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
        short_id = uuid.uuid4().hex[:8]
        self.building_path = output_root / f"{stamp}_{short_id}.partial"
        self.building_path.mkdir(parents=False)
        for cam in CAMERAS:
            (self.building_path / "images" / cam).mkdir(parents=True)
        self.metadata = dict(metadata, status="recording", created_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat())
        atomic_json(self.building_path / "metadata.json", self.metadata)
        atomic_json(self.building_path / "robot_config.json", robot_cfg)
        atomic_json(self.building_path / "cameras_config.json", cam_cfg)
        self.frames_fp = open(self.building_path / "frames.jsonl", "w", encoding="utf-8")
        self.q: queue.Queue = queue.Queue(maxsize=400)
        self.error: str | None = None
        self.count = 0
        self.closed = False
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def _run(self):
        try:
            while True:
                item = self.q.get()
                if item is None:
                    break
                row, img_bytes = item
                idx = row["frame_index"]
                for cam_name, raw in img_bytes.items():
                    (self.building_path / "images" / cam_name / f"{idx:06d}.jpg").write_bytes(raw)
                self.frames_fp.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception as exc:
            self.error = str(exc)
        finally:
            try:
                self.frames_fp.flush()
                self.frames_fp.close()
            except Exception:
                pass

    def submit(self, row: dict, frames: dict):
        if self.error:
            raise RuntimeError(f"写入线程异常: {self.error}")
        img_bytes = {c: frames[c]["bytes"] for c in CAMERAS}
        self.q.put_nowait((row, img_bytes))
        self.count += 1

    def stop(self, actual_duration_s: float, reason: str = "operator_stop", error: str | None = None):
        if self.closed:
            return
        self.closed = True
        self.q.put(None)
        self.worker.join(timeout=10.0)
        if self.error and not error:
            error = self.error
        self.metadata.update(
            status="aborted" if error else "stopped_pending_label",
            frame_count=self.count,
            actual_duration_s=round(actual_duration_s, 4),
            observed_hz=round(self.count / actual_duration_s, 2) if actual_duration_s > 0 else 0.0,
            termination_reason=reason,
            error=error,
        )
        atomic_json(self.building_path / "metadata.json", self.metadata)

    def finalize(self, label: str) -> Path:
        if not self.closed:
            raise RuntimeError("请先停止录制")
        if label == "discard":
            self.metadata.update(status="discarded", label="discard", success=False, training_eligible=False)
            atomic_json(self.building_path / "metadata.json", self.metadata)
            target = self.building_path.with_suffix(".discarded")
            self.building_path.rename(target)
            return target
        is_success = label == "success"
        self.metadata.update(
            status="complete",
            label=label,
            success=is_success,
            training_eligible=is_success and self.count >= 20 and self.metadata.get("error") is None,
        )
        atomic_json(self.building_path / "metadata.json", self.metadata)
        target = self.building_path.with_suffix(".episode")
        self.building_path.rename(target)
        return target


def count_existing_success_episodes(output_dir: Path) -> int:
    if not output_dir.exists():
        return 0
    total = 0
    for ep in output_dir.glob("*.episode"):
        meta_file = ep / "metadata.json"
        if meta_file.exists():
            try:
                m = json.loads(meta_file.read_text())
                if m.get("success") is True and m.get("record_kind") == "leader_follower_teleop":
                    total += 1
            except Exception:
                pass
    return total


def count_per_label_success_episodes(output_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not output_dir.exists():
        return counts
    for ep in output_dir.glob("*.episode"):
        meta_file = ep / "metadata.json"
        if meta_file.exists():
            try:
                m = json.loads(meta_file.read_text())
                if m.get("success") is True and m.get("record_kind") == "leader_follower_teleop":
                    tgt = m.get("target_object") or {}
                    lbl = tgt.get("label", "red_cube")
                    counts[lbl] = counts.get(lbl, 0) + 1
            except Exception:
                pass
    return counts


class TeleopSession:
    """Owns both arms + NativeCameraPair on a single worker thread."""

    CONTROL_HZ = 40.0
    RECORD_HZ = 20.0
    ALIGN_STEP_TICKS = 18       # ~63 deg/s gentle startup alignment
    TRACK_MAX_STEP_TICKS = 180  # ~15.8 deg per 25ms tick glitch guard
    TEMP_WARN_C = 55
    TEMP_STOP_C = 65

    def __init__(self):
        self.stack: ExitStack | None = None
        self.teacher: ServoBus | None = None
        self.student: ServoBus | None = None
        self.pair: NativeCameraPair | None = None
        self.pair_started_at: float = 0.0
        self.robot_cfg_path: Path | None = None
        self.cam_cfg_path: Path | None = None
        self.output_dir: Path = ROOT / "data" / "teleop_demonstrations"
        self.robot_cfg: dict | None = None
        self.cam_cfg: dict | None = None

        self.state = "disconnected"  # disconnected | preview | aligning | following | review
        self.motion_enabled = False
        self.gripper_offset_ticks = 0
        self.home_student_ticks: list[int] | None = None

        self.teacher_pos: list[int] | None = None
        self.student_pos: list[int] | None = None
        self.goal_pos: list[int] | None = None
        self.cmd_pos: list[int] | None = None
        self.frames: dict = {}

        self.max_temp_c = 0
        self.student_temps = [0] * 6
        self.min_voltage_v = 0.0
        self._health_idx = 0
        self._next_health_time = 0.0

        self.control_hz_measured = 0.0
        self._last_tick_time: float | None = None

        self.recorder: AsyncEpisodeRecorder | None = None
        self.record_start_time: float = 0.0
        self.next_record_time: float = 0.0
        self.record_max_duration: float = 45.0
        self.record_elapsed: float = 0.0
        self.success_count: int = 0
        self.per_label_counts: dict[str, int] = {}
        self.last_saved_path: str = ""
        self.error: str | None = None

    @property
    def connected(self) -> bool:
        return self.teacher is not None and self.student is not None and self.pair is not None

    @property
    def recording(self) -> bool:
        return self.recorder is not None and not self.recorder.closed

    def connect(self, robot_cfg_path: str, cam_cfg_path: str, output_dir: str):
        if self.connected:
            raise RuntimeError("设备已连接，请先断开")
        self.robot_cfg_path = Path(robot_cfg_path).resolve()
        self.cam_cfg_path = Path(cam_cfg_path).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.robot_cfg = json.loads(self.robot_cfg_path.read_text())
        self.gripper_offset_ticks = int(self.robot_cfg.get("gripper_offset_ticks", 0))
        self.home_student_ticks = self.robot_cfg.get("home_student_ticks")
        self.cam_cfg = resolve_native_camera_config(self.cam_cfg_path)
        self.success_count = count_existing_success_episodes(self.output_dir)
        self.per_label_counts = count_per_label_success_episodes(self.output_dir)

        self.stack = ExitStack()
        try:
            self.teacher = ServoBus(self.robot_cfg["teacher_port"], self.stack)
            self.student = ServoBus(self.robot_cfg["student_port"], self.stack)
            self.teacher.inspect_preflight(expect_torque_off=True)
            s_info = self.student.inspect_preflight(expect_torque_off=False)
            self.student_temps = [m["temp_c"] for m in s_info]
            self.max_temp_c = max(self.student_temps)
            self.min_voltage_v = min(m["voltage_v"] for m in s_info)
            # Ensure student starts torque-off in preview
            for i in IDS:
                if self.student.byte(i, 40) != 0:
                    self.student.set_torque(i, False)

            self.pair = NativeCameraPair(self.cam_cfg, duration=1800)
            self.pair_started_at = time.monotonic()
            self.motion_enabled = False
            self.state = "preview"
            self.error = None
            self._last_tick_time = None
            self.tick()
        except BaseException:
            self.disconnect()
            raise

    def set_gripper_offset(self, offset_ticks: int):
        offset_ticks = max(-150, min(150, int(offset_ticks)))
        self.gripper_offset_ticks = offset_ticks
        if self.robot_cfg is not None and self.robot_cfg_path is not None:
            self.robot_cfg["gripper_offset_ticks"] = offset_ticks
            atomic_json(self.robot_cfg_path, self.robot_cfg)

    def set_home_pose(self):
        if not self.connected or self.student_pos is None:
            raise RuntimeError("请先连接设备")
        self.home_student_ticks = list(self.student_pos)
        if self.robot_cfg is not None and self.robot_cfg_path is not None:
            self.robot_cfg["home_student_ticks"] = self.home_student_ticks
            atomic_json(self.robot_cfg_path, self.robot_cfg)

    def _compute_mapped_goals(self, teacher_ticks: list[int]) -> list[int]:
        goals = []
        for idx, (j, t) in enumerate(zip(self.robot_cfg["joints"], teacher_ticks)):
            raw_goal = round(
                j["student_zero"] + j["direction"] * j["scale"] * (t - j["teacher_zero"])
            )
            if j["id"] == 6:
                raw_goal += self.gripper_offset_ticks
            lo, hi = j["student_range"]
            clamped = max(lo, min(hi, raw_goal))
            goals.append(int(clamped))
        return goals

    def enable_teleop(self):
        if not self.connected:
            raise RuntimeError("请先连接双臂与相机")
        if self.motion_enabled:
            return
        if self.recorder is not None:
            raise RuntimeError("请先保存或丢弃待审核的录制")
        s_now = self.student.positions()
        t_now = self.teacher.positions()
        # Preload current student pose into goal registers before torque enable
        for i, p in zip(IDS, s_now):
            self.student.write_single_pos(i, p, speed=80, acc=10)
            rb = self.student.word(i, 42)
            if abs(rb - p) > 4:
                raise RuntimeError(f"ID {i} 预置目标读回不一致 ({rb} vs {p})")
        for i in IDS:
            self.student.set_torque(i, True)
        self.student_pos = s_now
        self.teacher_pos = t_now
        self.cmd_pos = list(s_now)
        self.goal_pos = self._compute_mapped_goals(t_now)
        self.motion_enabled = True
        self.state = "aligning"
        self.error = None

    def disable_teleop(self):
        if self.recording:
            self.stop_recording(reason="teleop_disabled")
        if self.student is not None:
            errors = []
            for i in IDS:
                try:
                    self.student.set_torque(i, False)
                except Exception as exc:
                    errors.append(f"ID{i}:{exc}")
            self.motion_enabled = False
            if self.connected:
                self.state = "review" if self.recorder is not None else "preview"
            if errors:
                raise RuntimeError("部分关节卸力未确认: " + ", ".join(errors))

    def start_recording(self, task: str = "pick_red_cube_to_plate", max_duration: float = 45.0, target_object: dict | None = None):
        if not self.connected or not self.motion_enabled:
            raise RuntimeError("请先开启【主从跟随】，再开始录制")
        if self.state == "aligning":
            raise RuntimeError("正在平缓对齐双臂，请等1～2秒进入跟随状态后再开始录制")
        if self.recorder is not None:
            raise RuntimeError("上一条录制尚未标记，请先按回车保存或按 D 丢弃")
        if self.home_student_ticks is None and self.student_pos is not None:
            # Auto-set first episode's start pose as Home reference if not set yet
            self.set_home_pose()

        meta = {
            "schema_version": 3,
            "record_kind": "leader_follower_teleop",
            "task": task.strip() or "pick_red_cube_to_plate",
            "fps": self.RECORD_HZ,
            "control_hz": self.CONTROL_HZ,
            "camera_names": list(CAMERAS),
            "joint_order": list(IDS),
            "joint_names": ["base", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "gripper"],
            "state_semantics": "student_present_position_ticks",
            "action_semantics": "student_commanded_goal_ticks",
            "gripper_offset_ticks": self.gripper_offset_ticks,
            "home_student_ticks": self.home_student_ticks,
            "target_object": target_object,
        }
        self.recorder = AsyncEpisodeRecorder(self.output_dir, meta, self.robot_cfg, self.cam_cfg)
        now = time.monotonic()
        self.record_start_time = now
        self.next_record_time = now
        self.record_max_duration = max(5.0, min(120.0, float(max_duration)))
        self.record_elapsed = 0.0
        self.error = None

    def stop_recording(self, reason: str = "operator_stop", error: str | None = None):
        if self.recorder is not None and not self.recorder.closed:
            elapsed = time.monotonic() - self.record_start_time
            self.record_elapsed = elapsed
            self.recorder.stop(elapsed, reason=reason, error=error)
            self.state = "review"

    def label_recording(self, label: str) -> str:
        if self.recorder is None or not self.recorder.closed:
            raise RuntimeError("没有待标记的录制")
        path = self.recorder.finalize(label)
        self.recorder = None
        self.last_saved_path = str(path)
        self.success_count = count_existing_success_episodes(self.output_dir)
        self.per_label_counts = count_per_label_success_episodes(self.output_dir)
        if self.connected:
            self.state = "following" if self.motion_enabled else "preview"
        return str(path)

    def _refresh_camera_stream_if_needed(self):
        # NativeCameraPair runs up to 1800s (30 min). Seamlessly renew at 25 min when NOT recording.
        if (
            self.pair is not None
            and not self.recording
            and (time.monotonic() - self.pair_started_at) > 1500
        ):
            old_pair = self.pair
            self.pair = None
            old_pair.close()
            self.pair = NativeCameraPair(self.cam_cfg, duration=1800)
            self.pair_started_at = time.monotonic()

    def tick(self):
        if not self.connected:
            return
        now = time.monotonic()
        if self._last_tick_time is not None:
            dt = now - self._last_tick_time
            if dt > 0:
                inst = 1.0 / dt
                self.control_hz_measured = (
                    0.85 * self.control_hz_measured + 0.15 * inst
                    if self.control_hz_measured > 0
                    else inst
                )
        self._last_tick_time = now

        self._refresh_camera_stream_if_needed()

        t_pos = self.teacher.positions()
        s_pos = self.student.positions()
        goals = self._compute_mapped_goals(t_pos)
        frames = self.pair.latest()

        self.teacher_pos = t_pos
        self.student_pos = s_pos
        self.goal_pos = goals
        self.frames = frames

        if self.motion_enabled:
            if self.state == "aligning":
                next_cmd = []
                max_rem = 0
                for c, g in zip(self.cmd_pos, goals):
                    diff = g - c
                    step = max(-self.ALIGN_STEP_TICKS, min(self.ALIGN_STEP_TICKS, diff))
                    nc = c + step
                    next_cmd.append(int(nc))
                    max_rem = max(max_rem, abs(g - nc))
                self.student.sync_write_goals(next_cmd, speed=800, acc=50)
                self.cmd_pos = next_cmd
                if max_rem <= 12:
                    self.state = "review" if self.recorder is not None else "following"
            else:
                next_cmd = []
                for c, g in zip(self.cmd_pos, goals):
                    diff = g - c
                    step = max(-self.TRACK_MAX_STEP_TICKS, min(self.TRACK_MAX_STEP_TICKS, diff))
                    next_cmd.append(int(c + step))
                self.student.sync_write_goals(next_cmd, speed=1500, acc=90)
                self.cmd_pos = next_cmd

            # Staggered 1-axis health check every 0.25s
            if now >= self._next_health_time:
                axis_id = IDS[self._health_idx]
                temp = self.student.byte(axis_id, 63)
                volt = self.student.byte(axis_id, 62) / 10.0
                self.student_temps[self._health_idx] = temp
                self.max_temp_c = max(self.student_temps)
                self.min_voltage_v = volt
                self._health_idx = (self._health_idx + 1) % len(IDS)
                self._next_health_time = now + 0.25
                if temp >= self.TEMP_STOP_C:
                    self.stop_recording(reason="overheat", error=f"ID {axis_id} 温度达 {temp}℃，已停止录制")
                    raise RuntimeError(f"学生端 ID {axis_id} 温度过高 ({temp}℃)！请先托稳机械臂再断开卸力")

        # 20Hz uniform frame recording
        if self.recording:
            self.record_elapsed = now - self.record_start_time
            if now >= self.next_record_time:
                now_ns = time.monotonic_ns()
                ws_age_ms = (now_ns - frames["workspace"]["arrival_ns"]) / 1e6
                wr_age_ms = (now_ns - frames["wrist"]["arrival_ns"]) / 1e6
                if max(ws_age_ms, wr_age_ms) > 600.0:
                    self.stop_recording(reason="camera_stall", error="相机画面停滞超过600ms")
                    raise RuntimeError("相机画面停滞超过600ms，已自动停止当前录制")

                zeros = [j["student_zero"] for j in self.robot_cfg["joints"]]
                dirs = [j["direction"] for j in self.robot_cfg["joints"]]
                state_rad = [
                    round((s - z) * d * TICKS_TO_RAD, 6)
                    for s, z, d in zip(s_pos, zeros, dirs)
                ]
                cmd = self.cmd_pos if self.cmd_pos is not None else goals
                action_rad = [
                    round((a - z) * d * TICKS_TO_RAD, 6)
                    for a, z, d in zip(cmd, zeros, dirs)
                ]
                idx = self.recorder.count
                row = {
                    "frame_index": idx,
                    "timestamp_s": round(now - self.record_start_time, 4),
                    "observation_state_ticks": list(s_pos),
                    "observation_state_rad": state_rad,
                    "action_goal_ticks": list(cmd),
                    "action_goal_rad": action_rad,
                    "teacher_raw_ticks": list(t_pos),
                    "workspace_seq": frames["workspace"]["sequence"],
                    "wrist_seq": frames["wrist"]["sequence"],
                    "workspace_age_ms": round(ws_age_ms, 1),
                    "wrist_age_ms": round(wr_age_ms, 1),
                }
                self.recorder.submit(row, frames)
                self.next_record_time += 1.0 / self.RECORD_HZ
                if now > self.next_record_time + (1.0 / self.RECORD_HZ):
                    self.next_record_time = now + (1.0 / self.RECORD_HZ)

            if self.record_elapsed >= self.record_max_duration:
                self.stop_recording(reason="duration_reached")

    def home_max_diff_deg(self) -> float | None:
        if self.home_student_ticks is None or self.student_pos is None:
            return None
        max_ticks = max(abs(a - b) for a, b in zip(self.student_pos, self.home_student_ticks))
        return round(max_ticks * 360.0 / 4096.0, 1)

    def snapshot(self) -> dict:
        ui_state = "recording" if self.recording else self.state
        return {
            "connected": self.connected,
            "state": ui_state,
            "motion_enabled": self.motion_enabled,
            "recording": self.recording,
            "teacher_pos": self.teacher_pos,
            "student_pos": self.student_pos,
            "goal_pos": self.goal_pos,
            "cmd_pos": self.cmd_pos,
            "frames": dict(self.frames),
            "gripper_offset_ticks": self.gripper_offset_ticks,
            "home_student_ticks": self.home_student_ticks,
            "home_diff_deg": self.home_max_diff_deg(),
            "max_temp_c": self.max_temp_c,
            "student_temps": list(self.student_temps),
            "min_voltage_v": self.min_voltage_v,
            "control_hz": round(self.control_hz_measured, 1),
            "frame_count": self.recorder.count if self.recorder is not None else 0,
            "record_elapsed": round(self.record_elapsed, 1),
            "success_count": self.success_count,
            "per_label_counts": dict(self.per_label_counts),
            "last_saved_path": self.last_saved_path,
            "error": self.error,
        }

    def disconnect(self):
        try:
            if self.recording:
                self.stop_recording(reason="disconnect")
        except Exception:
            pass
        if self.recorder is not None:
            try:
                self.recorder.finalize("discard")
            except Exception:
                pass
            self.recorder = None
        try:
            if self.motion_enabled:
                self.disable_teleop()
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
        self.teacher = None
        self.student = None
        self.motion_enabled = False
        self.state = "disconnected"
        self.frames = {}
