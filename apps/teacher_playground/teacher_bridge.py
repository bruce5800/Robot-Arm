#!/usr/bin/env python3
"""Local read-only Feetech bridge. No torque/goal/calibration write commands."""
import argparse
import json
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'vendor' / 'feetech_sdk'))
import serial
from scservo_sdk import COMM_SUCCESS, PortHandler, sms_sts

lock = threading.Lock()
state = {'connected': False, 'error': '等待串口连接', 'positions': None,
         'timestamp': 0, 'port': None, 'torque': None}
stop = threading.Event()


def checked(reply):
    v, result, error = reply
    if result != COMM_SUCCESS or error:
        raise RuntimeError(f'通信失败 result={result}, error={error}')
    return v


def poll(name):
    while not stop.is_set():
        link = None
        try:
            link = serial.Serial(port=None, baudrate=1000000, timeout=0,
                                 write_timeout=.1, exclusive=True)
            link.rts = link.dtr = False
            link.port = name
            link.open()
            port = PortHandler(name)
            port.ser, port.is_open, port.tx_time_per_byte = link, True, .01
            bus = sms_sts(port)
            for i in range(1, 7):
                model = checked(bus.ping(i))
                if model != 0x0309:
                    raise RuntimeError(f'ID {i} 型号 {model:#x} 与已测试硬件不同')
            last_check = 0
            torque = None
            while not stop.is_set():
                begun = time.monotonic()
                if begun - last_check > 1:
                    torque = [checked(bus.read1ByteTxRx(i, 40)) for i in range(1,7)]
                    if any(torque):
                        raise RuntimeError('教师端有舵机扭矩开启，请先安全关闭；桥接器不会写入扭矩状态')
                    last_check = begun
                positions = [checked(bus.ReadPos(i)) for i in range(1,7)]
                if any(not 0 <= p <= 4095 for p in positions):
                    raise RuntimeError('编码器超出单圈范围')
                with lock:
                    state.update(connected=True, positions=positions, timestamp=time.time(),
                                 error=None, port=name, torque=torque)
                stop.wait(max(0, .1-(time.monotonic()-begun)))
        except Exception as exc:
            with lock:
                state.update(connected=False, positions=None, error=str(exc), port=name)
        finally:
            if link is not None:
                link.close()
        stop.wait(1)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != '/state':
            self.send_error(404)
            return
        with lock:
            snapshot = dict(state)
        snapshot['age_ms'] = round((time.time()-snapshot['timestamp'])*1000) if snapshot['timestamp'] else None
        payload = json.dumps(snapshot, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_):
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', default='/dev/cu.usbmodem5C630500881')
    p.add_argument('--http-port', type=int, default=8766)
    args = p.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.http_port), Handler)
    worker = threading.Thread(target=poll, args=(args.port,), daemon=True)
    worker.start()
    print(f'只读教师端桥接：{args.port} → http://127.0.0.1:{args.http_port}/state', flush=True)
    try:
        server.serve_forever()
    finally:
        stop.set()
        server.server_close()
        worker.join(timeout=3)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        main()
    except KeyboardInterrupt:
        pass
