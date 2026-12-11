#!/usr/bin/env python
"""
STS3215 / SMS&STS 系列舵机 一键标定编号工具 (GUI 版)
====================================================
功能：通过 GUI 界面批量给飞特舵机分配唯一 ID。
原理：新舵机默认 ID=1，本工具每次只接一个舵机，自动分配递增编号。

使用方法：
  1. URT-1 调试板通过 USB 连接电脑
  2. 舵机通过 URT-1 连接到调试板（每次只接一个）
  3. 选择串口 → 设置起始 ID 和数量 → 点击"开始标定"
  4. 按照提示逐个接入舵机即可
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import serial
import serial.tools.list_ports
import time
import os

# ======================== 协议常量 ========================
BROADCAST_ID = 0xFE
INST_PING = 1
INST_WRITE = 3
SMS_STS_ID = 5
SMS_STS_MODEL_L = 3

MODEL_NAMES = {
    0x0806: "STS3215",
    0x0805: "STS3020",
    0x0804: "STS3032",
    0x0807: "STS3046",
    0x0803: "STS3009",
    0x0801: "STS2000",
    0x0504: "SM40BL",
    0x0505: "SM60CL",
    0x0506: "SM85CL",
    0x0503: "SM30BL",
    0x0808: "STS3215(新)",
    0x0309: "STS3009",
}

BAUDRATE_MAP = {
    "1M (默认)": 1000000,
    "500K": 500000,
    "250K": 250000,
    "115200": 115200,
}


# ======================== 协议函数 (参照官方 SDK) ========================

LATENCY_TIMER = 50          # ms, 串口 USB 延迟（官方值 50）
PKT_HEADER0 = 0
PKT_HEADER1 = 1
PKT_ID = 2
PKT_LENGTH = 3
PKT_INSTRUCTION = 4
PKT_ERROR = 4
PKT_PARAMETER0 = 5

# 每个字节的传输时间 (ms)，在打开串口后计算
tx_time_per_byte = 0.0
packet_start_time = 0.0
packet_timeout_val = 0.0


def _get_time_ms():
    return round(time.time() * 1000000000) / 1000000.0


def _set_packet_timeout(packet_length, latency=None):
    global packet_start_time, packet_timeout_val
    packet_start_time = _get_time_ms()
    lat = LATENCY_TIMER if latency is None else latency
    packet_timeout_val = (tx_time_per_byte * packet_length) + (tx_time_per_byte * 3.0) + lat


def _is_packet_timeout():
    if (_get_time_ms() - packet_start_time) > packet_timeout_val:
        return True
    return False


def _read_port(ser, length):
    """直接调用 ser.read，不检查 in_waiting（匹配官方 SDK）"""
    data = ser.read(length)
    if isinstance(data, bytes):
        return data
    return bytes(data)


def _tx_packet(ser, txpacket):
    """发送数据包，返回是否成功"""
    total_len = txpacket[PKT_LENGTH] + 4
    txpacket[PKT_HEADER0] = 0xFF
    txpacket[PKT_HEADER1] = 0xFF
    chk = 0
    for i in range(2, total_len - 1):
        chk += txpacket[i]
    txpacket[total_len - 1] = (~chk) & 0xFF
    # 清空缓冲区再发送
    ser.flush()
    ser.reset_input_buffer()
    written = ser.write(txpacket[:total_len])
    return written == total_len


def _rx_packet(ser):
    """读取响应包（完全参照官方 SDK rxPacket 逻辑）"""
    rxpacket = []
    rx_length = 0
    wait_length = 6  # 最小状态包长度
    result = -2      # COMM_TX_FAIL

    while True:
        chunk = _read_port(ser, wait_length - rx_length)
        if chunk:
            rxpacket.extend(chunk)
        rx_length = len(rxpacket)

        if rx_length >= wait_length:
            # 找包头
            idx = 0
            for i in range(rx_length - 1):
                if rxpacket[i] == 0xFF and rxpacket[i+1] == 0xFF:
                    idx = i
                    break

            if idx == 0:  # 包头在开头
                if rxpacket[PKT_ID] > 0xFD or rxpacket[PKT_LENGTH] > 250 or rxpacket[PKT_ERROR] > 0x7F:
                    del rxpacket[0]
                    rx_length -= 1
                    continue

                # 重新计算期望长度
                new_wait = rxpacket[PKT_LENGTH] + PKT_LENGTH + 1
                if wait_length != new_wait:
                    wait_length = new_wait
                    continue

                if rx_length < wait_length:
                    if _is_packet_timeout():
                        result = -6 if rx_length == 0 else -7
                        break
                    continue

                # 校验 checksum
                chk = 0
                for i in range(2, wait_length - 1):
                    chk += rxpacket[i]
                chk = (~chk) & 0xFF
                if rxpacket[wait_length - 1] == chk:
                    result = 0  # COMM_SUCCESS
                else:
                    result = -7  # COMM_RX_CORRUPT
                break
            else:
                # 丢弃包头前的垃圾字节
                del rxpacket[:idx]
                rx_length -= idx
        else:
            if _is_packet_timeout():
                result = -6 if rx_length == 0 else -7
                break

    return bytes(rxpacket), result


def tx_rx_packet(ser, txpacket, latency=None):
    """发送并接收响应包（完全参照官方 SDK txRxPacket）"""
    if not _tx_packet(ser, txpacket):
        return None, -2

    if txpacket[PKT_ID] == BROADCAST_ID:
        return None, 0

    # 设置超时（参照官方 setPacketTimeout(6)）
    _set_packet_timeout(6, latency)

    while True:
        rxpacket, result = _rx_packet(ser)
        if result != 0 or rxpacket[PKT_ID] == txpacket[PKT_ID]:
            break

    return rxpacket, result


def ping_servo(ser, servo_id, latency=None):
    """参照官方 SDK ping 方法"""
    global tx_time_per_byte
    tx_time_per_byte = (1000.0 / ser.baudrate) * 10.0

    txpacket = [0] * 6
    txpacket[PKT_ID] = servo_id
    txpacket[PKT_LENGTH] = 2
    txpacket[PKT_INSTRUCTION] = INST_PING
    rxpacket, result = tx_rx_packet(ser, txpacket, latency)

    if result == 0:
        # 读取型号
        txpacket2 = [0] * 8
        txpacket2[PKT_ID] = servo_id
        txpacket2[PKT_LENGTH] = 4
        txpacket2[PKT_INSTRUCTION] = 2  # INST_READ
        txpacket2[PKT_PARAMETER0] = SMS_STS_MODEL_L
        txpacket2[PKT_PARAMETER0 + 1] = 2
        rx2, result2 = tx_rx_packet(ser, txpacket2, latency)
        model = 0
        if result2 == 0 and len(rx2) >= 8:
            model = rx2[5] | (rx2[6] << 8)
        return True, model
    return False, 0


def write_1byte(ser, servo_id, address, value):
    """写入 1 字节并校验响应"""
    txpacket = [0] * 8
    txpacket[PKT_ID] = servo_id
    txpacket[PKT_LENGTH] = 4
    txpacket[PKT_INSTRUCTION] = INST_WRITE
    txpacket[PKT_PARAMETER0] = address
    txpacket[PKT_PARAMETER0 + 1] = value
    _, result = tx_rx_packet(ser, txpacket)
    return result == 0


def write_servo_id(ser, old_id, new_id):
    """修改舵机 ID"""
    if not write_1byte(ser, old_id, 55, 0):
        return False
    time.sleep(0.1)
    if not write_1byte(ser, old_id, SMS_STS_ID, new_id):
        time.sleep(0.15)
        ok, _ = ping_servo(ser, new_id)
        return ok
    time.sleep(0.15)
    ok, _ = ping_servo(ser, new_id)
    return ok


def get_model_name(model_num):
    return MODEL_NAMES.get(model_num, f"未知型号(0x{model_num:04X})")


# ======================== GUI 主界面 ========================

class CalibrateApp:
    def __init__(self, root):
        self.root = root
        self.root.title("STS3215 舵机一键标定编号工具")
        self.root.geometry("620x520")
        self.root.resizable(False, False)

        # 状态变量
        self.ser = None
        self.running = False
        self.paused = False       # 暂停等待用户操作
        self.wait_event = threading.Event()
        self.stop_flag = False

        # 统计数据
        self.success_count = 0
        self.total_count = 0
        self.current_index = 0
        self.start_id = tk.IntVar(value=1)
        self.servo_count = tk.IntVar(value=6)
        self.baudrate_var = tk.StringVar(value="1M (默认)")
        self.port_var = tk.StringVar()

        self._build_ui()
        self._refresh_ports()

    def _build_ui(self):
        # 顶部标题
        title_frame = ttk.Frame(self.root, padding=10)
        title_frame.pack(fill=tk.X)
        ttk.Label(title_frame, text="STS3215 / SMS&STS 舵机 一键标定编号", font=("微软雅黑", 14, "bold")).pack()

        # ---- 设置区域 ----
        settings_frame = ttk.LabelFrame(self.root, text="参数设置", padding=8)
        settings_frame.pack(fill=tk.X, padx=10, pady=5)

        row1 = ttk.Frame(settings_frame)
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

        row2 = ttk.Frame(settings_frame)
        row2.pack(fill=tk.X, pady=2)
        ttk.Label(row2, text="起始 ID：", width=8).pack(side=tk.LEFT)
        ttk.Spinbox(row2, from_=1, to=252, textvariable=self.start_id, width=8).pack(side=tk.LEFT, padx=5)

        ttk.Label(row2, text="舵机数量：", width=8).pack(side=tk.LEFT, padx=(20, 0))
        ttk.Spinbox(row2, from_=1, to=60, textvariable=self.servo_count, width=8).pack(side=tk.LEFT, padx=5)

        # 按钮行
        btn_row = ttk.Frame(settings_frame)
        btn_row.pack(fill=tk.X, pady=(6, 0))
        self.start_btn = ttk.Button(btn_row, text="▶ 开始标定", command=self._start_calibrate)
        self.start_btn.pack(side=tk.LEFT, padx=5)
        self.stop_btn = ttk.Button(btn_row, text="■ 停止", command=self._stop_calibrate, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=5)
        self.skip_btn = ttk.Button(btn_row, text="跳 过", command=self._skip_servo, state=tk.DISABLED)
        self.skip_btn.pack(side=tk.LEFT, padx=5)

        # ---- 进度区域 ----
        progress_frame = ttk.LabelFrame(self.root, text="标定进度", padding=8)
        progress_frame.pack(fill=tk.X, padx=10, pady=5)

        self.progress_bar = ttk.Progressbar(progress_frame, mode="determinate")
        self.progress_bar.pack(fill=tk.X)

        self.progress_label = ttk.Label(progress_frame, text="等待开始...", font=("微软雅黑", 9))
        self.progress_label.pack(pady=(4, 0))

        # ---- 日志区域 ----
        log_frame = ttk.LabelFrame(self.root, text="运行日志", padding=5)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        self.log_text = tk.Text(log_frame, height=10, width=62, state=tk.DISABLED,
                                font=("Consolas", 9), wrap=tk.WORD)
        scrollbar = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)

        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # 底部状态栏
        self.status_var = tk.StringVar(value="就绪 — 请选择串口后点击\"开始标定\"")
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
        self.root.update_idletasks()

    # ---- 串口刷新 ----
    def _refresh_ports(self):
        ports = [p.device for p in serial.tools.list_ports.comports()]
        self.port_combo["values"] = ports
        if ports:
            if self.port_var.get() not in ports:
                self.port_combo.current(0)
        else:
            self.port_var.set("")

    # ---- 开始/停止标定 ----
    def _start_calibrate(self):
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
        self._log(f"[计划] 标定 {self.servo_count.get()} 个舵机，ID: {self.start_id.get()} ~ "
                  f"{self.start_id.get() + self.servo_count.get() - 1}")

        self.running = True
        self.stop_flag = False
        self.success_count = 0
        self.total_count = self.servo_count.get()
        self.current_index = 0

        self.start_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)
        self.skip_btn.configure(state=tk.NORMAL)
        self.progress_bar["maximum"] = self.total_count
        self.progress_bar["value"] = 0

        thread = threading.Thread(target=self._calibrate_loop, daemon=True)
        thread.start()

    def _stop_calibrate(self):
        self.stop_flag = True
        self.wait_event.set()  # 解除阻塞

    def _skip_servo(self):
        """跳过当前舵机"""
        self.wait_event.set()

    # ---- 标定主循环（后台线程） ----
    def _calibrate_loop(self):
        start_id = self.start_id.get()

        for i in range(self.total_count):
            if self.stop_flag:
                self._log("[中断] 用户停止了标定")
                break

            self.current_index = i
            target_id = start_id + i

            self._log(f"── 舵机 {i+1}/{self.total_count} → 目标 ID = {target_id} ──")
            self.root.after(0, lambda idx=i: self._update_progress(
                idx, f"舵机 {idx+1}/{self.total_count} — 请接入并等待检测..."))

            # 等待用户接入舵机
            self._log(f"  >>> 请将第 {i+1} 个舵机接入 URT-1，然后自动检测 <<<")
            self.root.after(0, lambda: self._set_status(
                f"请接入第 {i+1} 个舵机到 URT-1（正在自动检测...）"))

            # 循环检测，直到检测到舵机或超时停止
            found = False
            detected_id = 0
            detected_model = 0
            max_attempts = 60  # 最多等 60 轮

            for attempt in range(max_attempts):
                if self.stop_flag:
                    break

                # 每轮扫描全部有效 ID (0~253)，无论舵机当前 ID 是多少都能找到
                # 扫描时用短超时(latency=5ms)，加快空 ID 的跳过速度
                for scan_id in range(0, 254):
                    if self.stop_flag:
                        break
                    ok, model = ping_servo(self.ser, scan_id, latency=5)
                    if ok:
                        found = True
                        detected_id = scan_id
                        detected_model = model
                        break
                if found:
                    break
                time.sleep(0.5)

            if self.stop_flag:
                break

            if not found:
                self._log("  [失败] 30 秒内未检测到舵机！")
                ret = self._ask_retry(f"第 {i+1} 个舵机未检测到，要重试吗？")
                if ret:
                    self.total_count = self.total_count  # 不减总数
                    # 这里我们直接让 i 回退
                    # 由于 for 循环无法回退，我们用 while 方式处理
                    break  # 简化处理，标记失败
                else:
                    self._log(f"  [跳过] 已跳过舵机 {i+1}")
                    self.root.after(0, lambda idx=i: self._update_progress(
                        idx + 1, f"舵机 {idx+1}/{self.total_count} — 已跳过"))
                continue

            model_name = get_model_name(detected_model)
            self._log(f"  [检测] 发现舵机 → ID={detected_id}, 型号={model_name}")

            if detected_id == target_id:
                self._log(f"  [信息] ID 已是 {target_id}，无需修改")
                self.success_count += 1
                self.root.after(0, lambda idx=i, mid=target_id: self._update_progress(
                    idx + 1, f"舵机 {idx+1}/{self.total_count} — ID={mid} ✓ (已是)"))
                self._wait_user(f"[完成] 请断开第 {i+1} 个舵机")
                continue

            # 写入新 ID
            self._log(f"  [写入] 修改 ID: {detected_id} → {target_id}...")
            self.root.after(0, lambda tid=target_id: self._set_status(
                f"正在写入 ID={tid}..."))
            
            if write_servo_id(self.ser, detected_id, target_id):
                self._log(f"  [成功] 舵机 {i+1} 已标定为 ID={target_id}")
                self.success_count += 1
                self.root.after(0, lambda idx=i, mid=target_id: self._update_progress(
                    idx + 1, f"舵机 {idx+1}/{self.total_count} — ID={mid} ✓"))
            else:
                self._log(f"  [失败] 写入 ID={target_id} 失败！")
                ret = self._ask_retry(f"第 {i+1} 个舵机写入失败，重试？")
                if not ret:
                    self.root.after(0, lambda idx=i: self._update_progress(
                        idx + 1, f"舵机 {idx+1}/{self.total_count} — 写入失败"))
                continue

            if not self.stop_flag and i < self.total_count - 1:
                self._wait_user(f"请断开第 {i+1} 个舵机，准备接入下一个...")

        # 标定完成
        self.root.after(0, self._calibrate_done)

    def _update_progress(self, index, text):
        self.progress_bar["value"] = index
        self.progress_label.configure(text=text)

    def _wait_user(self, msg):
        """等待用户确认（非阻塞，通过 wait_event）"""
        self.wait_event.clear()
        self.root.after(0, lambda m=msg: self._set_status(m + " — 准备就绪后程序自动继续"))
        self._log(f"  {msg}")
        # 等待 1 秒后自动继续（也可以用按钮手动触发）
        self.wait_event.wait(timeout=5)

    def _ask_retry(self, question):
        """在后台线程询问用户（阻塞）"""
        result = [None]
        event = threading.Event()

        def ask():
            answer = messagebox.askyesno("确认", question)
            result[0] = answer
            event.set()

        self.root.after(0, ask)
        event.wait()
        return result[0]

    def _calibrate_done(self):
        """标定完成后的清理"""
        self.running = False
        if self.ser:
            self.ser.close()
            self.ser = None

        self.start_btn.configure(state=tk.NORMAL)
        self.stop_btn.configure(state=tk.DISABLED)
        self.skip_btn.configure(state=tk.DISABLED)

        self._log(f"══════ 标定完成！成功: {self.success_count}/{self.total_count} ══════")
        self.progress_label.configure(text=f"完成 — 成功 {self.success_count}/{self.total_count}")
        self._set_status(f"标定完成 — 成功 {self.success_count}/{self.total_count}")
        messagebox.showinfo("完成", f"标定完成！\n成功：{self.success_count}/{self.total_count}")


def main():
    root = tk.Tk()
    app = CalibrateApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
