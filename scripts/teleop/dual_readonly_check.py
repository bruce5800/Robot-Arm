#!/usr/bin/env python3
"""Read-only dual-arm & dual-camera check before teleoperation. Never writes servo registers."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vendor" / "feetech_sdk"))
sys.path.insert(0, str(ROOT / "scripts" / "collection"))

import serial
from scservo_sdk import COMM_SUCCESS, PortHandler, sms_sts
from native_camera_pair import NativeCameraPair


def read_bus(port_name: str):
    ser = serial.Serial(port=None, baudrate=1_000_000, timeout=0, write_timeout=0.1, exclusive=True)
    ser.rts = ser.dtr = False
    ser.port = port_name
    ser.open()
    try:
        port = PortHandler(port_name)
        port.ser = ser
        port.is_open = True
        port.tx_time_per_byte = 0.01
        port.getCurrentTime = lambda: time.monotonic() * 1000
        sdk = sms_sts(port)
        motors = []
        for i in range(1, 7):
            model, comm, err = sdk.ping(i)
            if comm != COMM_SUCCESS or err != 0:
                raise RuntimeError(f"{port_name} ID {i} ping failed: comm={comm}, err={err}")
            pos, comm, err = sdk.ReadPos(i)
            if comm != COMM_SUCCESS or err != 0:
                raise RuntimeError(f"{port_name} ID {i} ReadPos failed: comm={comm}, err={err}")
            torque, _, _ = sdk.read1ByteTxRx(i, 40)
            volt, _, _ = sdk.read1ByteTxRx(i, 62)
            temp, _, _ = sdk.read1ByteTxRx(i, 63)
            p_gain, _, _ = sdk.read1ByteTxRx(i, 21)
            motors.append({
                "id": i,
                "model_hex": hex(model),
                "position_raw": pos,
                "torque": torque,
                "voltage_v": volt / 10.0,
                "temperature_c": temp,
                "P": p_gain,
            })
        return motors
    finally:
        ser.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-config", type=Path, default=ROOT / "configs/robot.teleop.local.json")
    parser.add_argument("--cameras-config", type=Path, default=ROOT / "configs/cameras.teleop.local.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    robot_cfg = json.loads(args.robot_config.read_text())
    cam_cfg = json.loads(args.cameras_config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)

    report = {
        "teacher_port": robot_cfg["teacher_port"],
        "student_port": robot_cfg["student_port"],
    }
    try:
        teacher_motors = read_bus(robot_cfg["teacher_port"])
        report["teacher_status"] = "ok"
        report["teacher_motors"] = teacher_motors
    except Exception as exc:
        teacher_motors = None
        report["teacher_status"] = f"error: {exc}"

    try:
        student_motors = read_bus(robot_cfg["student_port"])
        report["student_status"] = "ok"
        report["student_motors"] = student_motors
    except Exception as exc:
        student_motors = None
        report["student_status"] = f"error: {exc}"

    if teacher_motors and student_motors:
        comparison = []
        for j, tm, sm in zip(robot_cfg["joints"], teacher_motors, student_motors):
            goal = round(j["student_zero"] + j["direction"] * j["scale"] * (tm["position_raw"] - j["teacher_zero"]))
            lo, hi = j["student_range"]
            comparison.append({
                "id": j["id"],
                "name": j["name"],
                "teacher_raw": tm["position_raw"],
                "student_raw": sm["position_raw"],
                "mapped_goal_raw": goal,
                "diff_deg": round((goal - sm["position_raw"]) * 360.0 / 4096.0, 2),
                "goal_in_student_range": lo <= goal <= hi,
                "student_range": [lo, hi],
            })
        report["mapping_preview"] = comparison

    pair = NativeCameraPair(cam_cfg, duration=15)
    try:
        time.sleep(0.8)
        frames = pair.latest()
        for name, frame in frames.items():
            (args.output / f"{name}.jpg").write_bytes(frame["bytes"])
        report["cameras_status"] = "ok"
    finally:
        pair.close()

    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
