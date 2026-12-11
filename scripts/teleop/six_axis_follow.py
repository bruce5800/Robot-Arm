#!/usr/bin/env python3
"""六轴高频相对零位跟随；默认只读，保留限位、初始对齐与故障停止。"""
from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from contextlib import ExitStack
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "vendor" / "feetech_sdk"))
import serial
from scservo_sdk import COMM_SUCCESS, GroupSyncRead, PortHandler, sms_sts

IDS = tuple(range(1, 7))
TICKS_PER_DEG = 4096 / 360


def ensure(ok, message):
    if not ok:
        raise RuntimeError(message)


def value(reply):
    v, comm, error = reply
    ensure(comm == COMM_SUCCESS and error == 0,
           f"读取失败：通信码={comm}，舵机错误={error}")
    return v


def written(reply):
    comm, error = reply
    ensure(comm == COMM_SUCCESS and error == 0,
           f"写入失败：通信码={comm}，舵机错误={error}")


class Bus:
    def __init__(self, name, baud, stack):
        # 排他打开，不对 RTS/DTR 作上电复位；所有写操作均有超时。
        self.link = serial.Serial(port=None, baudrate=baud, timeout=0,
                                  write_timeout=0.1, exclusive=True)
        self.link.rts = self.link.dtr = False
        self.link.port = name
        self.link.open()
        stack.callback(self.link.close)
        port = PortHandler(name)
        port.ser, port.is_open = self.link, True
        port.tx_time_per_byte = 10000 / baud
        port.getCurrentTime = lambda: time.monotonic() * 1000
        self.sdk = sms_sts(port)
        self.reader = GroupSyncRead(self.sdk, 56, 2)
        for i in IDS:
            ensure(self.reader.addParam(i), f"同步读取参数失败：{i}")
        self.read_mode = "sequential"

    def byte(self, i, address):
        return value(self.sdk.read1ByteTxRx(i, address))

    def word(self, i, address):
        return value(self.sdk.read2ByteTxRx(i, address))

    def sync_positions(self):
        # SDK 的返回码可能只反映最后一轴；必须额外检查整组及每轴状态。
        result = self.reader.txRxPacket()
        ensure(result == COMM_SUCCESS and self.reader.last_result,
               f"同步读取不完整：通信码={result}")
        positions = []
        for i in IDS:
            available, error = self.reader.isAvailable(i, 56, 2)
            ensure(available and error == 0, f"同步读取 ID {i} 无效/舵机错误={error}")
            positions.append(self.sdk.scs_tohost(self.reader.getData(i, 56, 2), 15))
        return positions

    def configure_read(self, mode):
        if mode == "sequential":
            self.read_mode = mode
            return
        try:
            self.sync_positions()
            self.read_mode = "sync"
        except RuntimeError:
            if mode == "sync":
                raise
            # 仅在上扭矩前探测时回退，运行中通信故障不得静默降级。
            time.sleep(.06)
            self.link.reset_input_buffer()
            self.sdk.portHandler.is_using = False
            self.read_mode = "sequential"
            self.positions()
            print(f"警告：{self.link.port} 同步读不可用，回退逐轴读，实际频率可能较低。")

    def positions(self):
        if self.read_mode == "sync":
            return self.sync_positions()
        return [value(self.sdk.ReadPos(i)) for i in IDS]

    def command_all(self, targets, speed, acc):
        ensure(len(targets) == len(IDS), "同步目标必须包含六轴")
        group = self.sdk.groupSyncWrite
        group.clearParam()
        try:
            for i, target in zip(IDS, targets):
                ensure(self.sdk.SyncWritePosEx(i, int(target), speed, acc),
                       f"同步写入参数失败：ID {i}")
            result = group.txPacket()
            ensure(result == COMM_SUCCESS, f"同步发送失败：通信码={result}")
        finally:
            group.clearParam()

    def inspect(self):
        for i in IDS:
            model = value(self.sdk.ping(i))
            ensure(model == 0x0309, f"ID {i} 型号码变为 {model:#x}，请先核实硬件")
            ensure(self.byte(i, 33) == 0, f"ID {i} 不是位置模式")
            ensure(self.byte(i, 40) == 0, f"ID {i} 扭矩已开启：退出其他控制程序并安全卸力")
            ensure(self.byte(i, 66) == 0, f"ID {i} 正在运动")
            voltage = self.byte(i, 62) / 10
            ensure(6.5 <= voltage <= 8.0, f"ID {i} 电压 {voltage}V 不在本套设备测试范围")

    def command(self, i, target, speed):
        written(self.sdk.WritePosEx(i, int(target), speed, 5))

    def torque(self, i, enabled):
        written(self.sdk.write1ByteTxRx(i, 40, int(enabled)))
        ensure(self.byte(i, 40) == int(enabled), f"ID {i} 扭矩状态未确认")


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate(config, motion):
    ensure(isinstance(config, dict), "配置必须是 JSON 对象")
    ensure(len(config.get("joints", [])) == 6, "配置必须有六个关节")
    ensure([j.get("id") for j in config["joints"]] == list(IDS), "关节 ID 必须按 1–6 排列")
    for j in config["joints"]:
        if motion:
            ensure(j.get('rotation_mode', 'bounded') == 'bounded',
                   f"ID {j.get('id')} 为整圈轴；当前六轴执行器未接入展开角/绕线保护及跨零路径验证，拒绝使能")
        for key in ("teacher_zero", "student_zero"):
            ensure(type(j.get(key)) is int and 0 <= j[key] <= 4095, f"ID {j['id']} 请先采集零位")
        ensure(j.get("direction") in (-1, 1), "direction 只能是 1 或 -1")
        ensure(finite(j.get("scale")) and 0 < j["scale"] <= 2, "scale 需在 (0,2] 内")
        if motion:
            ensure(j.get("verified") is True, f"ID {j['id']} 未确认方向/安全行程")
            for key in ("teacher_range", "student_range"):
                r = j.get(key)
                ensure(isinstance(r, list) and len(r) == 2 and
                       all(type(x) is int for x in r) and 0 <= r[0] < r[1] <= 4095,
                       f"ID {j['id']} 的 {key} 必须填写实际安全原始位置范围")
                zero = j['teacher_zero' if key == 'teacher_range' else 'student_zero']
                ensure(r[0] <= zero <= r[1], f"ID {j['id']} 零位不在安全范围内")


def in_range(joints, teacher, student):
    for j, t, s in zip(joints, teacher, student):
        for key, p in (("teacher_range", t), ("student_range", s)):
            lo, hi = j[key]
            ensure(lo <= p <= hi, f"ID {j['id']} {key} 越界：{p}")


def mapped(j, teacher):
    return round(j["student_zero"] + j["direction"] * j["scale"] *
                 (teacher - j["teacher_zero"]))


def main(argv=None, recorder=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "robot.local.json")
    parser.add_argument("--capture", action="store_true", help="两臂摆好参考姿态后只读采集六轴零位")
    parser.add_argument("--enable-motion", action="store_true", help="显式允许学生端六轴运动")
    parser.add_argument("--duration", type=float, default=15, help="运行秒数，默认15；0表示持续运行至Ctrl+C")
    parser.add_argument("--rate", type=float, default=50, help="目标频率，范围1–200Hz；不是实际频率保证")
    parser.add_argument("--read-mode", choices=("auto", "sync", "sequential"), default="auto",
                        help="上扭矩前探测同步读；auto失败回退，sync失败退出")
    parser.add_argument("--speed", type=int, default=600, help="舵机速度编码值1–32767，默认600；不使用0/无限速")
    parser.add_argument("--acc", type=int, default=50, help="舵机加速度编码值1–254，默认50")
    args = parser.parse_args(argv)
    ensure(not (args.capture and args.enable_motion), "采集与运动不能同时开启")
    ensure(math.isfinite(args.duration) and args.duration >= 0, "duration 必须为非负有限数")
    ensure(math.isfinite(args.rate) and 1 <= args.rate <= 200, "rate 需在 1–200 内")
    ensure(1 <= args.speed <= 32767 and 1 <= args.acc <= 254, "speed/acc 超出允许编码范围")
    config = json.loads(args.config.read_text())
    ensure(config["teacher_port"] != config["student_port"], "两端不能使用同一串口")
    if not args.capture:
        validate(config, args.enable_motion)
    with ExitStack() as stack:
        teacher = Bus(config["teacher_port"], 1000000, stack)
        student = Bus(config["student_port"], 1000000, stack)
        teacher.inspect()
        student.inspect()
        if args.capture:
            input("仅采集零位：两臂摆成对应参考姿态、保持不动后按回车。")
            t, s = teacher.positions(), student.positions()
            time.sleep(.15)
            t2, s2 = teacher.positions(), student.positions()
            ensure(all(abs(a-b) <= 2 for a,b in zip(t+s,t2+s2)), "姿态不稳定，未保存")
            ensure(len(config["joints"]) == 6, "配置需要六个关节")
            for i, j in enumerate(config["joints"]):
                ensure(j["id"] == i+1, "ID 顺序错误")
                j.update(teacher_zero=t[i], student_zero=s[i], verified=False)
            backup = args.config.with_name(args.config.name + f".{time.time_ns()}.bak")
            backup.write_text(args.config.read_text())
            args.config.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
            print(f"已保存软件零位；未改舵机内部标定。旧配置备份：{backup}")
            return

        teacher.configure_read(args.read_mode)
        student.configure_read(args.read_mode)
        print(f"读取：教师={teacher.read_mode} 学生={student.read_mode}；目标={args.rate:g}Hz；六轴广播同步写")
        joints = config["joints"]
        if recorder is not None:
            recorder.start(config, teacher, student)
        if args.enable_motion:
            input("六轴运动：确认底座固定、其他关节受支撑、无人靠近、可立即断DC电源。输入回车进入预检；Ctrl+C取消。")
        sent = student.positions()
        initial_teacher = teacher.positions()
        # if args.enable_motion:
        #     in_range(joints, initial_teacher, sent)
        #     ensure(all(abs(mapped(j,t)-s) <= 3*TICKS_PER_DEG
        #                for j,t,s in zip(joints,initial_teacher,sent)),
        #            "两臂初始目标相差超过3°，请先摆齐对应姿态")
        # touched = False
        try:
            if args.enable_motion:
                if recorder is not None:
                    recorder.before_enable()
                # 先将全部目标预置为当前位置，逐轴确认后再上扭矩。
                touched = True
                for i, p in zip(IDS, sent):
                    student.command(i, p, 55)
                    ensure(student.word(i,42) == p, f"ID {i} 初始目标未读回")
                current = student.positions()
                ensure(all(abs(a-b)<=2 for a,b in zip(current,sent)), "使能前姿态发生变化")
                for i in IDS:
                    student.torque(i, True)
            print("跟随中" if args.enable_motion else "只读预览（不会发动作）：t=教师原始位置，p=学生位置，goal=映射目标", flush=True)
            start = time.monotonic()
            deadline = start + args.duration if args.duration else math.inf
            report = start + 1
            next_tick = start
            health_due, health_axis = start, 0
            previous = initial_teacher
            lag_since = [None]*6
            stats_start, cycles, overruns = start, 0, 0
            max_work = 0.0
            period = 1 / args.rate
            while time.monotonic() < deadline:
                cycle = time.monotonic()
                teacher_start = time.monotonic_ns()
                t = teacher.positions()
                teacher_end = time.monotonic_ns()
                student_start = time.monotonic_ns()
                s = student.positions()
                student_end = time.monotonic_ns()
                goals = [mapped(j,p) for j,p in zip(joints,t)]
                if recorder is not None:
                    recorder.prepare(t, s, goals, {
                        "teacher_read_start_ns": teacher_start, "teacher_read_end_ns": teacher_end,
                        "student_read_start_ns": student_start, "student_read_end_ns": student_end,
                    })
                if args.enable_motion:
                    ensure(time.monotonic()-cycle < .25, "一轮采样超过250ms，停止跟随")
                    ensure(all(abs(a-b)<=25*TICKS_PER_DEG for a,b in zip(t,previous)), "教师端读数突跳/跨圈，停止")
                    in_range(joints,t,s)
                    for n,(j,p,g) in enumerate(zip(joints,s,goals)):
                        lo,hi = j["student_range"]
                        ensure(lo <= g <= hi, f"ID {j['id']} 映射目标超出学生端安全行程")
                        # 允许短时动态误差，但不能持续向失联/受阻轴发送目标。
                        if abs(sent[n]-p) > 30*TICKS_PER_DEG:
                            if lag_since[n] is None:
                                lag_since[n] = cycle
                            ensure(cycle-lag_since[n] < .5, f"ID {j['id']} 持续跟随误差超过30°")
                        else:
                            lag_since[n] = None
                    # 不再作4°/s软件爬坡或±22刻度目标钳制；一帧下发六轴最新目标。
                    send_start = time.monotonic_ns()
                    student.command_all(goals, args.speed, args.acc)
                    send_end = time.monotonic_ns()
                    sent = list(goals)
                    if recorder is not None:
                        recorder.commit(sent, send_start, send_end)

                    # 轮询分摊健康检查，避免每0.5秒集中24次事务。
                    if cycle >= health_due:
                        i = IDS[health_axis]
                        ensure(teacher.byte(i,40)==0, f"教师端 ID {i} 扭矩意外开启")
                        ensure(student.byte(i,40)==1 and student.word(i,42)==sent[i-1],
                               f"学生端 ID {i} 状态/目标改变")
                        ensure(65<=student.byte(i,62)<=80, f"学生端 ID {i} 电压异常")
                        health_axis = (health_axis + 1) % len(IDS)
                        health_due = time.monotonic() + .1
                    ensure(time.monotonic()-cycle < .25, "控制周期超过250ms，停止跟随")
                if recorder is not None and not args.enable_motion:
                    recorder.commit(None, None, None)
                previous = t
                work = time.monotonic()-cycle
                cycles += 1
                max_work = max(max_work, work)
                next_tick += period
                now = time.monotonic()
                if now > next_tick:
                    overruns += 1
                    # 丢弃过期时隙，不突发补发旧目标。
                    next_tick = now
                if now >= report:
                    print(f"{now-start:5.1f}s 实测={cycles/(now-stats_start):.1f}Hz "
                          f"最大工作耗时={max_work*1000:.1f}ms 超周期={overruns} "
                          f"t={t} p={s} goal={goals}", flush=True)
                    report = now + 1
                    stats_start, cycles, overruns, max_work = now, 0, 0, 0.0
                time.sleep(max(0, next_tick-time.monotonic()))
        finally:
            if touched:
                # 即使某一轴失联，也继续尝试释放其余所有轴。
                failed=[]
                for i in IDS:
                    ok=False
                    for _ in range(2):
                        try:
                            student.torque(i,False)
                            ok=True
                            break
                        except Exception as e:
                            print(f"卸力 ID {i} 重试：{e}",file=sys.stderr)
                    if not ok:
                        failed.append(i)
                if failed:
                    print(f"紧急：{failed} 扭矩关闭未确认，请立即切断学生端DC电源！",file=sys.stderr)
                    raise RuntimeError(f"卸力未确认：{failed}，请立即切断学生端DC电源")
                else:
                    print("已确认学生端六轴扭矩全部关闭。请支撑机械臂防止下落。",flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    try:
        main()
    except KeyboardInterrupt:
        print("用户停止。")
    except Exception as exc:
        print(f"停止：{exc}",file=sys.stderr)
        sys.exit(1)
