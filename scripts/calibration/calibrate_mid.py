#!/usr/bin/env python
"""
STS3215 / SMS&STS 系列舵机 中位标定 + P参数调节工具 (GUI 版)
============================================================
功能：
  1. 中位标定 — 将所有已标号舵机当前物理位置记录为中位值
  2. P参数调节 — 单独向选中舵机写入 P 参数，也可全部统一写入

使用方法：
  1. 机械臂所有舵机已通过 calibrate_id.py 完成 ID 标定
  2. 所有舵机通过 URT-1 串联接入电脑
  3. 选择串口 → 打开串口 → 扫描舵机
  4. 需要中位标定时，将机械臂摆到中位姿态，点击"中位标定"
  5. 在列表中选中一个舵机，输入目标值，点击"写入选中舵机"
     需要统一调节时，点击"全部统一写入"
     扫描时读取每个舵机的当前 P 值；写入后显示新值并标记为未读回
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import serial
import serial.tools.list_ports
import time

# ======================== 协议常量 ========================
BROADCAST_ID = 0xFE
INST_PING = 1
INST_READ = 2
INST_WRITE = 3
INST_OFSCAL = 11        # 中位标定指令
SMS_STS_MODEL_L = 3
POS_P_GAIN = 21          # 位置环 P 参数 (EEPROM)

LATENCY_TIMER = 16
PKT_HEADER0 = 0
PKT_HEADER1 = 1
PKT_ID = 2
PKT_LENGTH = 3
PKT_INSTRUCTION = 4
PKT_ERROR = 4
PKT_PARAMETER0 = 5

MODEL_NAMES = {
    0x0806: "STS3215", 0x0805: "STS3020", 0x0804: "STS3032",
    0x0807: "STS3046", 0x0803: "STS3009", 0x0801: "STS2000",
    0x0504: "SM40BL",  0x0505: "SM60CL",  0x0506: "SM85CL",
    0x0503: "SM30BL",  0x0808: "STS3215(新)", 0x0309: "STS3009",
}

BAUDRATE_MAP = {
    "1M (默认)": 1000000,
    "500K": 500000,
    "250K": 250000,
    "115200": 115200,
}


# ======================== 协议函数 (参照官方 SDK) ========================

LATENCY_TIMER = 50          # ms, 串口 USB 延迟（官方值 50）

# 全局计时变量
tx_time_per_byte = 0.0
packet_start_time = 0.0
packet_timeout_val = 0.0


def _get_time_ms():
    return round(time.time() * 1000000000) / 1000000.0


def _set_packet_timeout(packet_length):
    global packet_start_time, packet_timeout_val
    packet_start_time = _get_time_ms()
    packet_timeout_val = (tx_time_per_byte * packet_length) + (tx_time_per_byte * 3.0) + LATENCY_TIMER


def _is_packet_timeout():
    if (_get_time_ms() - packet_start_time) > packet_timeout_val:
        return True
    return False


def _read_port(ser, length):
    """直接调用 ser.read，不检查 in_waiting"""
    data = ser.read(length)
    if isinstance(data, bytes):
        return data
    return bytes(data)


def _tx_packet(ser, txpacket):
    total_len = txpacket[PKT_LENGTH] + 4
    txpacket[PKT_HEADER0] = 0xFF
    txpacket[PKT_HEADER1] = 0xFF
    chk = 0
    for i in range(2, total_len - 1):
        chk += txpacket[i]
    txpacket[total_len - 1] = (~chk) & 0xFF
    ser.flush()
    ser.reset_input_buffer()
    written = ser.write(txpacket[:total_len])
    return written == total_len


def _rx_packet(ser):
    """读取响应包（完全参照官方 SDK rxPacket 逻辑）"""
    rxpacket = []
    rx_length = 0
    wait_length = 6
    result = -2

    while True:
        chunk = _read_port(ser, wait_length - rx_length)
        if chunk:
            rxpacket.extend(chunk)
        rx_length = len(rxpacket)

        if rx_length >= wait_length:
            idx = 0
            for i in range(rx_length - 1):
                if rxpacket[i] == 0xFF and rxpacket[i+1] == 0xFF:
                    idx = i
                    break

            if idx == 0:
                if rxpacket[PKT_ID] > 0xFD or rxpacket[PKT_LENGTH] > 250 or rxpacket[PKT_ERROR] > 0x7F:
                    del rxpacket[0]
                    rx_length -= 1
                    continue

                new_wait = rxpacket[PKT_LENGTH] + PKT_LENGTH + 1
                if wait_length != new_wait:
                    wait_length = new_wait
                    continue

                if rx_length < wait_length:
                    if _is_packet_timeout():
                        result = -6 if rx_length == 0 else -7
                        break
                    continue

                chk = 0
                for i in range(2, wait_length - 1):
                    chk += rxpacket[i]
                chk = (~chk) & 0xFF
                if rxpacket[wait_length - 1] == chk:
                    result = 0
                else:
                    result = -7
                break
            else:
                del rxpacket[:idx]
                rx_length -= idx
        else:
            if _is_packet_timeout():
                result = -6 if rx_length == 0 else -7
                break

    return bytes(rxpacket), result


def tx_rx_packet(ser, txpacket):
    if not _tx_packet(ser, txpacket):
        return None, -2
    if txpacket[PKT_ID] == BROADCAST_ID:
        return None, 0
    _set_packet_timeout(6)
    while True:
        rxpacket, result = _rx_packet(ser)
        if result != 0 or rxpacket[PKT_ID] == txpacket[PKT_ID]:
            break
    return rxpacket, result


def ping_servo(ser, servo_id):
    global tx_time_per_byte
    tx_time_per_byte = (1000.0 / ser.baudrate) * 10.0

    txpacket = [0] * 6
    txpacket[PKT_ID] = servo_id
    txpacket[PKT_LENGTH] = 2
    txpacket[PKT_INSTRUCTION] = INST_PING
    rxpacket, result = tx_rx_packet(ser, txpacket)

    if result == 0:
        txpacket2 = [0] * 8
        txpacket2[PKT_ID] = servo_id
        txpacket2[PKT_LENGTH] = 4
        txpacket2[PKT_INSTRUCTION] = INST_READ
        txpacket2[PKT_PARAMETER0] = SMS_STS_MODEL_L
        txpacket2[PKT_PARAMETER0 + 1] = 2
        rx2, result2 = tx_rx_packet(ser, txpacket2)
        model = 0
        if result2 == 0 and len(rx2) >= 8:
            model = rx2[5] | (rx2[6] << 8)
        return True, model
    return False, 0


def read_p_gain(ser, servo_id):
    """读取位置环 P 寄存器；通信、设备状态或响应格式异常时返回 None。"""
    txpacket = [0] * 8
    txpacket[PKT_ID] = servo_id
    txpacket[PKT_LENGTH] = 4
    txpacket[PKT_INSTRUCTION] = INST_READ
    txpacket[PKT_PARAMETER0] = POS_P_GAIN
    txpacket[PKT_PARAMETER0 + 1] = 1
    rxpacket, result = tx_rx_packet(ser, txpacket)
    if (result != 0 or rxpacket is None or len(rxpacket) != 7
            or rxpacket[PKT_ID] != servo_id or rxpacket[PKT_LENGTH] != 3
            or rxpacket[PKT_ERROR] != 0):
        return None
    return rxpacket[PKT_PARAMETER0]


def write_1byte(ser, servo_id, address, value):
    txpacket = [0] * 8
    txpacket[PKT_ID] = servo_id
    txpacket[PKT_LENGTH] = 4
    txpacket[PKT_INSTRUCTION] = INST_WRITE
    txpacket[PKT_PARAMETER0] = address
    txpacket[PKT_PARAMETER0 + 1] = value
    _, result = tx_rx_packet(ser, txpacket)
    return result == 0


def servo_ofscal(ser, servo_id, mid_pos=2048):
    txpacket = [0] * 8
    txpacket[PKT_ID] = servo_id
    txpacket[PKT_LENGTH] = 4
    txpacket[PKT_INSTRUCTION] = INST_OFSCAL
    txpacket[PKT_PARAMETER0] = mid_pos & 0xFF
    txpacket[PKT_PARAMETER0 + 1] = (mid_pos >> 8) & 0xFF
    _, result = tx_rx_packet(ser, txpacket)
    return result == 0


def write_p_gain(ser, servo_id, p_value):
    if not write_1byte(ser, servo_id, 55, 0):
        return False
    time.sleep(0.05)
    return write_1byte(ser, servo_id, POS_P_GAIN, p_value)


def get_model_name(model_num):
    return MODEL_NAMES.get(model_num, f"未知型号(0x{model_num:04X})")


# ======================== GUI 主界面 ========================

class MidCalibrateApp:
    def __init__(self, root):
        self.root = root
        self.root.title("舵机中位标定 + P参数调节工具")
        self.root.geometry("700x740")
        self.root.resizable(False, False)

        self.ser = None
        self.running = False
        self.servo_list = []  # [(id, model_name), ...]
        self.mid_value = tk.IntVar(value=2048)
        self.p_value = tk.StringVar(value="10")
        self.p_values = {}  # 最近扫描读取或成功写入的值；来源显示在列表中
        self.p_target = tk.StringVar(value="请在下方列表选择一个舵机")

        self.baudrate_var = tk.StringVar(value="1M (默认)")
        self.port_var = tk.StringVar()

        self._build_ui()
        self._refresh_ports()

    def _build_ui(self):
        title_frame = ttk.Frame(self.root, padding=10)
        title_frame.pack(fill=tk.X)
        ttk.Label(title_frame, text="SMS&STS 舵机 中位标定 + P参数调节",
                  font=("微软雅黑", 14, "bold")).pack()

        # ---- 串口设置 ----
        comm_frame = ttk.LabelFrame(self.root, text="串口设置", padding=8)
        comm_frame.pack(fill=tk.X, padx=10, pady=5)

        row1 = ttk.Frame(comm_frame)
        row1.pack(fill=tk.X, pady=2)
        ttk.Label(row1, text="串口：", width=8).pack(side=tk.LEFT)
        self.port_combo = ttk.Combobox(row1, textvariable=self.port_var, state="readonly", width=22)
        self.port_combo.pack(side=tk.LEFT, padx=5)
        ttk.Button(row1, text="刷新", command=self._refresh_ports, width=6).pack(side=tk.LEFT)

        ttk.Label(row1, text="波特率：", width=8).pack(side=tk.LEFT, padx=(20, 0))
        self.baud_combo = ttk.Combobox(
            row1, textvariable=self.baudrate_var, values=list(BAUDRATE_MAP.keys()),
            state="readonly", width=14)
        self.baud_combo.pack(side=tk.LEFT, padx=5)

        # ---- 舵机扫描 ----
        scan_frame = ttk.LabelFrame(self.root, text="舵机扫描", padding=8)
        scan_frame.pack(fill=tk.X, padx=10, pady=5)

        btn_row = ttk.Frame(scan_frame)
        btn_row.pack(fill=tk.X)
        self.open_btn = ttk.Button(btn_row, text="打开串口", command=self._open_port)
        self.open_btn.pack(side=tk.LEFT, padx=5)
        self.close_btn = ttk.Button(btn_row, text="关闭串口", command=self._close_port, state=tk.DISABLED)
        self.close_btn.pack(side=tk.LEFT, padx=5)
        self.scan_btn = ttk.Button(btn_row, text="扫描舵机", command=self._scan_servos, state=tk.DISABLED)
        self.scan_btn.pack(side=tk.LEFT, padx=5)

        # ---- 中位标定 ----
        mid_frame = ttk.LabelFrame(self.root, text="中位标定", padding=8)
        mid_frame.pack(fill=tk.X, padx=10, pady=5)

        mid_row = ttk.Frame(mid_frame)
        mid_row.pack(fill=tk.X, pady=2)
        ttk.Label(mid_row, text="中位值：", width=8).pack(side=tk.LEFT)
        ttk.Spinbox(mid_row, from_=0, to=4095, textvariable=self.mid_value, width=8).pack(side=tk.LEFT, padx=5)
        ttk.Label(mid_row, text="(默认 2048，范围 0~4095)", foreground="gray").pack(side=tk.LEFT)
        ttk.Label(mid_row, text="将舵机当前物理位置记录为此值", foreground="gray").pack(side=tk.LEFT, padx=(10, 0))

        mid_btn_row = ttk.Frame(mid_frame)
        mid_btn_row.pack(fill=tk.X, pady=(6, 0))
        self.cal_btn = ttk.Button(mid_btn_row, text="▶ 中位标定", command=self._start_mid_cal, state=tk.DISABLED)
        self.cal_btn.pack(side=tk.LEFT, padx=5)
        self.stop_btn = ttk.Button(mid_btn_row, text="■ 停止", command=self._stop_calibrate, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=5)

        # ---- P 参数调节 ----
        p_frame = ttk.LabelFrame(self.root, text="P 参数调节（位置环比例增益）", padding=8)
        p_frame.pack(fill=tk.X, padx=10, pady=5)

        p_row = ttk.Frame(p_frame)
        p_row.pack(fill=tk.X, pady=2)
        ttk.Label(p_row, text="P 值：", width=8).pack(side=tk.LEFT)
        ttk.Spinbox(p_row, from_=0, to=255, textvariable=self.p_value, width=8).pack(side=tk.LEFT, padx=5)
        ttk.Label(p_row, text="(范围 0~255，默认 10)", foreground="gray").pack(side=tk.LEFT)
        ttk.Label(p_frame, textvariable=self.p_target).pack(anchor=tk.W, pady=2)

        p_btn_row = ttk.Frame(p_frame)
        p_btn_row.pack(fill=tk.X, pady=(6, 0))
        self.p_btn = ttk.Button(p_btn_row, text="▶ 写入选中舵机", command=self._start_p_adjust, state=tk.DISABLED)
        self.p_btn.pack(side=tk.LEFT, padx=5)
        self.p_all_btn = ttk.Button(
            p_btn_row, text="全部统一写入", command=lambda: self._start_p_adjust(all_servos=True),
            state=tk.DISABLED)
        self.p_all_btn.pack(side=tk.LEFT, padx=5)

        # ---- 舵机列表 ----
        list_frame = ttk.LabelFrame(self.root, text="已发现舵机", padding=5)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        columns = ("ID", "型号", "P", "来源")
        self.tree = ttk.Treeview(list_frame, columns=columns, show="headings", height=7,
                                 selectmode="browse")
        self.tree.heading("ID", text="ID")
        self.tree.heading("型号", text="型号")
        self.tree.column("ID", width=80, anchor="center")
        self.tree.column("型号", width=200, anchor="center")
        self.tree.heading("P", text="P 值")
        self.tree.column("P", width=100, anchor="center")
        self.tree.heading("来源", text="P 值来源 / 状态")
        self.tree.column("来源", width=190, anchor="center")
        self.tree.bind("<<TreeviewSelect>>", self._on_servo_selected)
        tree_scroll = ttk.Scrollbar(list_frame, command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_scroll.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # ---- 进度 ----
        self.progress = ttk.Progressbar(self.root, mode="determinate")
        self.progress.pack(fill=tk.X, padx=10, pady=2)
        self.progress_label = ttk.Label(self.root, text="", font=("微软雅黑", 9))
        self.progress_label.pack()

        # ---- 日志 ----
        log_frame = ttk.LabelFrame(self.root, text="运行日志", padding=5)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        self.log_text = tk.Text(log_frame, height=6, width=52, state=tk.DISABLED,
                                font=("Consolas", 9), wrap=tk.WORD)
        self.log_text.pack(fill=tk.BOTH, expand=True)

        # 状态栏
        self.status_var = tk.StringVar(value="就绪 — 请选择串口后点击\"打开串口\"")
        ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN,
                  anchor=tk.W, padding=4, font=("微软雅黑", 9)).pack(fill=tk.X)

    def _log(self, msg):
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)
        self.root.update_idletasks()

    def _set_status(self, msg):
        self.status_var.set(msg)

    def _refresh_ports(self):
        ports = [p.device for p in serial.tools.list_ports.comports()]
        self.port_combo["values"] = ports
        if ports:
            if self.port_var.get() not in ports:
                self.port_combo.current(0)

    # ---- 打开串口 ----
    def _open_port(self):
        port = self.port_var.get().strip()
        if not port:
            messagebox.showwarning("提示", "请先选择串口！")
            return
        baudrate = BAUDRATE_MAP.get(self.baudrate_var.get(), 1000000)
        try:
            self.ser = serial.Serial(port=port, baudrate=baudrate,
                                     bytesize=serial.EIGHTBITS, timeout=0)
        except Exception as e:
            messagebox.showerror("串口错误", f"无法打开串口 {port}:\n{e}")
            return

        self._log(f"[串口] {port} 已打开 (波特率 {baudrate})")
        self.open_btn.configure(state=tk.DISABLED)
        self.close_btn.configure(state=tk.NORMAL)
        self.scan_btn.configure(state=tk.NORMAL)
        self._set_status("串口已打开 — 请点击\"扫描舵机\"")

    # ---- 关闭串口 ----
    def _close_port(self):
        self.running = False
        if self.ser:
            self.ser.close()
            self.ser = None
        self.servo_list.clear()
        self.p_values.clear()
        self.p_target.set("请在下方列表选择一个舵机")
        self.tree.delete(*self.tree.get_children())
        self._log("[串口] 已关闭")
        self.open_btn.configure(state=tk.NORMAL)
        self.close_btn.configure(state=tk.DISABLED)
        self.scan_btn.configure(state=tk.DISABLED)
        self.cal_btn.configure(state=tk.DISABLED)
        self.p_btn.configure(state=tk.DISABLED)
        self.p_all_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.DISABLED)
        self._set_status("串口已关闭")

    # ---- 扫描舵机 ----
    def _scan_servos(self):
        self.scan_btn.configure(state=tk.DISABLED)
        self.close_btn.configure(state=tk.DISABLED)
        self.cal_btn.configure(state=tk.DISABLED)
        self.p_btn.configure(state=tk.DISABLED)
        self.p_all_btn.configure(state=tk.DISABLED)
        self.p_target.set("请在下方列表选择一个舵机")
        self._set_status("正在扫描舵机...")
        self._log("[扫描] 开始扫描 ID 1~10...")
        self.tree.delete(*self.tree.get_children())
        self.servo_list.clear()

        thread = threading.Thread(target=self._scan_thread, daemon=True)
        thread.start()

    def _scan_thread(self):
        found = []
        # 每次重新读取，不将上次写入值当成本次设备读回值。
        p_values = {}
        for scan_id in range(1, 11):
            ok, model = ping_servo(self.ser, scan_id)
            if ok:
                name = get_model_name(model)
                found.append((scan_id, name))
                self._log(f"  [发现] ID={scan_id}, 型号={name}")
                try:
                    p_val = read_p_gain(self.ser, scan_id)
                except serial.SerialException as exc:
                    p_val = None
                    self._log(f"  [读取异常] ID={scan_id}: {exc}")
                if p_val is None:
                    self._log(f"  [读取失败] ID={scan_id} P 值读取失败，可重新扫描重试")
                else:
                    p_values[scan_id] = p_val
                    self._log(f"  [读取] ID={scan_id}, P={p_val}")

        self.servo_list = found
        self.p_values = p_values
        self.root.after(0, self._scan_done)

    def _scan_done(self):
        for sid, name in self.servo_list:
            self.tree.insert("", tk.END, iid=str(sid),
                             values=(sid, name, self.p_values.get(sid, "未知"),
                                     "扫描读取" if sid in self.p_values else "读取失败"))
        count = len(self.servo_list)
        self._log(f"[扫描] 完成，共发现 {count} 个舵机")

        if count > 0:
            self.cal_btn.configure(state=tk.NORMAL)
            self.p_btn.configure(state=tk.NORMAL)
            self.p_all_btn.configure(state=tk.NORMAL)
            self._set_status(f"发现 {count} 个舵机 — 可使用\"中位标定\"或\"写入 P 参数\"")
        else:
            self._set_status("未发现任何舵机 — 请检查接线")
        self.scan_btn.configure(state=tk.NORMAL)
        self.close_btn.configure(state=tk.NORMAL)

    # ---- 停止 ----
    def _stop_calibrate(self):
        self.running = False

    # ---- 中位标定 ----
    def _start_mid_cal(self):
        if not self.servo_list:
            messagebox.showwarning("提示", "请先扫描舵机！")
            return
        if not messagebox.askyesno("确认", "请确认机械臂已摆到中位/零点姿态！\n\n点击\"是\"开始标定。"):
            return

        self._run_operation("中位标定", self._mid_cal_thread, self.cal_btn)

    def _mid_cal_thread(self, sid, _name):
        mid_pos = self.mid_value.get()
        ok = servo_ofscal(self.ser, sid, mid_pos)
        return ok, "中位标定完成" if ok else "中位标定未响应"

    # ---- P 参数调节 ----
    def _on_servo_selected(self, _event=None):
        selected = self.tree.selection()
        if not selected:
            self.p_target.set("请在下方列表选择一个舵机")
            return
        sid = int(selected[0])
        self.p_target.set(f"当前目标：舵机 ID={sid}（单独写入不会修改其他舵机）")
        self.p_value.set(self.p_values.get(sid, 10))

    def _record_p_write(self, sid, p_val):
        self.p_values[sid] = p_val
        if self.tree.exists(str(sid)):
            self.tree.set(str(sid), "P", p_val)
            self.tree.set(str(sid), "来源", "已写入（未读回）")

    def _start_p_adjust(self, all_servos=False):
        if not self.servo_list:
            messagebox.showwarning("提示", "请先扫描舵机！")
            return
        if all_servos:
            targets = list(self.servo_list)
        else:
            selected = self.tree.selection()
            targets = [(sid, name) for sid, name in self.servo_list if str(sid) in selected]
            if len(targets) != 1:
                messagebox.showwarning("提示", "请先在列表中选择一个舵机！")
                return
        try:
            p_val = int(self.p_value.get())
        except (tk.TclError, ValueError):
            messagebox.showwarning("提示", "P 值必须是 0~255 的整数！")
            return
        if not 0 <= p_val <= 255:
            messagebox.showwarning("提示", "P 值必须是 0~255 的整数！")
            return
        target_ids = ", ".join(str(sid) for sid, _ in targets)
        if not messagebox.askyesno("确认", f"将向舵机 ID={target_ids} 写入 P={p_val}。\n"
                                   "此操作会写入 EEPROM。\n\n是否继续？"):
            return

        # 在 GUI 线程冻结目标和值，运行期间切换选择或修改输入不会改变任务。
        def worker(sid, _name):
            ok = write_p_gain(self.ser, sid, p_val)
            if ok:
                self.root.after(0, lambda: self._record_p_write(sid, p_val))
            return ok, f"P={p_val} 写入完成" if ok else f"P={p_val} 写入失败"

        self._run_operation("P 参数写入", worker, self.p_btn, targets=targets)

    # ---- 通用操作框架 ----
    def _run_operation(self, op_name, worker_fn, btn, targets=None):
        self.running = True
        btn.configure(state=tk.DISABLED)
        self.cal_btn.configure(state=tk.DISABLED)
        self.p_btn.configure(state=tk.DISABLED)
        self.p_all_btn.configure(state=tk.DISABLED)
        self.close_btn.configure(state=tk.DISABLED)
        self.scan_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)

        thread = threading.Thread(
            target=self._generic_thread,
            args=(op_name, worker_fn, list(self.servo_list) if targets is None else list(targets)),
            daemon=True)
        thread.start()

    def _generic_thread(self, op_name, worker_fn, targets):
        total = len(targets)
        self.root.after(0, lambda: self.progress.configure(maximum=total, value=0))
        self._log(f"[{op_name}] 开始，共 {total} 个舵机")

        success = 0
        for i, (sid, name) in enumerate(targets):
            if not self.running:
                self._log(f"[中断] 用户停止了操作")
                break

            self._log(f"  ── 舵机 ID={sid} ({name}) — 正在执行...")
            self.root.after(0, lambda idx=i: self.progress.configure(value=idx))
            self.root.after(0, lambda s=sid: self._set_status(f"正在处理 ID={s}..."))

            try:
                ok, msg = worker_fn(sid, name)
            except Exception as exc:
                ok, msg = False, f"操作异常: {exc}"
            if ok:
                self._log(f"  [成功] ID={sid} {msg}")
                success += 1
            else:
                self._log(f"  [失败] ID={sid} {msg}")

        self.root.after(0, lambda: self._op_done(total))
        self._log(f"[完成] {op_name}结束！成功: {success}/{total}")

    def _op_done(self, total):
        self.running = False
        self.progress.configure(value=total)
        self.cal_btn.configure(state=tk.NORMAL)
        self.p_btn.configure(state=tk.NORMAL)
        self.p_all_btn.configure(state=tk.NORMAL)
        self.close_btn.configure(state=tk.NORMAL)
        self.scan_btn.configure(state=tk.NORMAL)
        self.stop_btn.configure(state=tk.DISABLED)
        self._set_status("操作完成")
        messagebox.showinfo("完成", f"操作完成！")


def main():
    root = tk.Tk()
    app = MidCalibrateApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
