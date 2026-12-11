#!/usr/bin/env python3
"""学生端读回+受限单轴键盘控制。默认只读，不自动使能或修改EEPROM。"""
import argparse
import json
import queue
import secrets
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'vendor' / 'feetech_sdk'))
import serial
from scservo_sdk import COMM_SUCCESS, PortHandler, sms_sts

TICKS = 4096 / 360
ALLOWED_ORIGINS = {'http://127.0.0.1:5174', 'http://localhost:5174'}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def result(reply):
    v, status, error = reply
    require(status == COMM_SUCCESS and not error, f'通信错误 {status=} {error=}')
    return v


def written(reply):
    status, error = reply
    require(status == COMM_SUCCESS and not error, f'写入错误 {status=} {error=}')


def load_config(path):
    c = json.loads(path.read_text())
    require(c['student_port'] != c['teacher_port'], '学生端与教师端端口相同')
    require([j['id'] for j in c['joints']] == list(range(1, 7)), '关节ID需为1–6')
    for j in c['joints']:
        r = j.get('student_range')
        require(j.get('verified') is True and isinstance(r, list) and len(r) == 2
                and all(type(x) is int for x in r) and 0 <= r[0] < r[1] <= 4095,
                f'ID {j["id"]} 学生端安全行程未核实')
        require(type(j.get('student_zero')) is int and r[0] <= j['student_zero'] <= r[1],
                f'ID {j["id"]} 零位无效')
    return c


class SerialBus:
    def __init__(self, name):
        self.link = serial.Serial(port=None, baudrate=1000000, timeout=0,
                                  write_timeout=.1, exclusive=True)
        self.link.rts = self.link.dtr = False
        self.link.port = name
        self.link.open()
        port = PortHandler(name)
        port.ser, port.is_open, port.tx_time_per_byte = self.link, True, .01
        self.sdk = sms_sts(port)

    def byte(self, i, a):
        return result(self.sdk.read1ByteTxRx(i, a))

    def word(self, i, a):
        return result(self.sdk.read2ByteTxRx(i, a))

    def position(self, i):
        return result(self.sdk.ReadPos(i))

    def inspect(self):
        for i in range(1, 7):
            require(result(self.sdk.ping(i)) == 0x0309, f'ID {i} 型号与本套已验证硬件不符')
            require(self.byte(i, 33) == 0, f'ID {i} 不是位置模式')

    def snapshot(self):
        positions = [self.position(i) for i in range(1, 7)]
        torque = [self.byte(i, 40) for i in range(1, 7)]
        voltages = [self.byte(i, 62) / 10 for i in range(1, 7)]
        return positions, torque, voltages

    def command(self, i, p):
        written(self.sdk.WritePosEx(i, p, 55, 5))
        require(self.word(i, 42) == p, f'ID {i} 目标读回不一致')

    def torque(self, i, enable):
        written(self.sdk.write1ByteTxRx(i, 40, int(enable)))
        require(self.byte(i, 40) == int(enable), f'ID {i} 扭矩状态未确认')

    def close(self):
        self.link.close()


class Controller:
    """所有硬件I/O由一个工作线程串行执行；HTTP线程只投递请求。"""
    def __init__(self, config, bus_factory=SerialBus):
        self.config, self.factory = config, bus_factory
        self.token = secrets.token_urlsafe(32)
        self.requests = queue.Queue(maxsize=8)
        self.lock = threading.Lock()
        self.shutdown = threading.Event()
        self.bus = None
        self.axis = None
        self.lease = None
        self.heartbeat = self.last_jog = 0
        self.goal = self.origin = None
        self.envelope = None
        self.motion_started = self.stall_start = None
        self.stall_anchor = None
        self.state = dict(connected=False, positions=None, torque=None, voltages=None,
                          timestamp=0, error='等待学生端串口', notice='只读模式', armed_axis=None)

    def publish(self, **values):
        with self.lock:
            self.state.update(values)

    def snapshot(self):
        with self.lock:
            s = dict(self.state)
        s.update(token=self.token, config=self.config['joints'],
                 port=self.config['student_port'], armed_axis=self.axis,
                 goal=self.goal, envelope=self.envelope)
        s['age_ms'] = int((time.time()-s['timestamp'])*1000) if s['timestamp'] else None
        return s

    def release(self, reason):
        if self.axis is None:
            self.publish(notice=reason)
            return
        axis = self.axis
        # 未确认关闭时保留所有权，禁止重新解锁或切换轴。
        for _ in range(2):
            try:
                self.bus.torque(axis, False)
                self.axis = self.lease = self.goal = self.envelope = None
                self.publish(notice=reason + '；已确认所控轴扭矩关闭', armed_axis=None)
                return
            except Exception:
                pass
        raise RuntimeError(f'紧急：ID {axis} 扭矩关闭未确认！请立即断学生端DC电源')

    def execute(self, data):
        action = data.get('action')
        if action == 'stop':
            self.release('用户停止（卸力时请支撑臂身）')
            return {}
        require(self.bus is not None and self.state['connected'], '学生端未连接')
        now = time.monotonic()
        if action == 'diagnose':
            require(self.axis is None, '先停止键盘控制再诊断；诊断不主动改变扭矩')
            i = 2
            return {'diagnostic': {
                'id': i,
                'position_raw': self.bus.position(i),
                'goal_position_raw': self.bus.word(i,42),
                'p_gain_raw': self.bus.byte(i,21),
                'torque_enable': self.bus.byte(i,40),
                'torque_limit_raw': self.bus.word(i,48),
                'voltage_v': self.bus.byte(i,62)/10,
                'temperature_raw': self.bus.byte(i,63),
                'current_raw': self.bus.word(i,69),
                'note': '静态只读；电流与扭矩限制均为原始值，不能直接当作力或N·m'
            }}
        if action == 'arm':
            require(self.axis is None, '先停止当前单轴控制')
            i = data.get('id')
            require(type(i) is int and 1 <= i <= 6, '非法关节ID')
            require(self.config['joints'][i-1].get('rotation_mode', 'bounded') == 'bounded',
                    '所选轴为整圈轴；当前键盘执行器未接入绕线保护与跨零路径验证，拒绝使能')
            require(data.get('confirmed') is True, '需要确认安全条件')
            positions, torque, voltage = self.bus.snapshot()
            require(not any(torque), '已有舵机扭矩开启，请退出其他程序并先安全卸力')
            require(all(6.5 <= v <= 8.0 for v in voltage), '电压超出本套测试范围')
            require(self.bus.byte(i, 66) == 0, '所选轴正在运动')
            j = self.config['joints'][i-1]
            p = positions[i-1]
            lo, hi = j['student_range']
            require(lo <= p <= hi, '当前轴在配置安全行程之外')
            require(self.bus.word(i,9) <= p <= self.bus.word(i,11), '超出舵机硬件配置行程')
            require(abs(self.bus.position(i)-p) <= 2, '使能前姿态在变化')
            self.origin = self.goal = p
            self.envelope = [max(lo,self.bus.word(i,9)), min(hi,self.bus.word(i,11))]
            self.axis = i  # 预置目标也可能在某些固件上使能，先记录卸力责任。
            try:
                self.bus.command(i,p)
                require(abs(self.bus.position(i)-p)<=3, '初始目标引起意外位移')
                self.bus.torque(i,True)
            except BaseException:
                self.release('解锁失败')
                raise
            self.lease = secrets.token_urlsafe(18)
            self.heartbeat, self.last_jog = time.monotonic(), 0
            self.motion_started = self.stall_start = None
            self.publish(notice=f'ID {i} 已解锁（无固定时限）；仅该轴上扭矩，其余轴需支撑')
            return {'lease': self.lease}
        require(self.axis is not None and data.get('lease') == self.lease, '控制已停止/授权失效，请重新解锁')
        require(now-self.heartbeat < .5, '页面心跳超时，请重新解锁')
        self.heartbeat = now
        if action == 'heartbeat':
            return {}
        require(action == 'jog', '未知操作')
        direction = data.get('direction')
        require(type(direction) is int and direction in (-1,1), '方向只能为±1')
        if now-self.last_jog < .08:
            return {}
        i = self.axis
        p = self.bus.position(i)
        require(self.envelope[0] <= p <= self.envelope[1], '轴位置离开已配置安全行程')
        next_goal = max(self.envelope[0], min(self.envelope[1], self.goal + direction*2))
        # 保留小误差保护，不在受阻时反复累加大目标。
        require(abs(next_goal-p) <= 22, '目标与实际偏差过大，停止；请排查阻力/供电/P参数')
        self.bus.command(i,next_goal)
        self.goal, self.last_jog = next_goal, now
        return {}

    def request(self, data):
        event, output = threading.Event(), {}
        self.requests.put_nowait((data,event,output,time.monotonic()+.7))
        require(event.wait(1.5), '控制服务未响应；请确认停止，必要时断DC电源')
        if 'error' in output:
            raise RuntimeError(output['error'])
        return output

    def tick(self):
        begun = time.monotonic()
        if self.axis is not None:
            if begun-self.heartbeat >= .5:
                self.release('页面心跳中断')
        positions, torque, voltages = self.bus.snapshot()
        require(all(0 <= p <= 4095 for p in positions), '单圈位置异常')
        if self.axis is not None:
            i = self.axis
            require(all(v==int(n==i-1) for n,v in enumerate(torque)), '扭矩状态被其他程序改变')
            require(all(6.5 <= v <= 8.0 for v in voltages), '电压异常')
            require(self.envelope[0]-3 <= positions[i-1] <= self.envelope[1]+3, '实测位置超出已配置行程')
            require(self.bus.word(i,42) == self.goal, '目标被外部改变')
            if abs(positions[i-1]-self.goal) > 16:
                if self.stall_start is None or abs(positions[i-1]-self.stall_anchor)>=3:
                    self.stall_start,self.stall_anchor=begun,positions[i-1]
                require(begun-self.stall_start<1.5, '持续滞后/受阻')
            else:
                self.stall_start=None
            require(time.monotonic()-begun < .3, '采样过慢，已停止控制')
        self.publish(connected=True, positions=positions, torque=torque, voltages=voltages,
                     timestamp=time.time(), error=None)

    def run(self):
        try:
            while not self.shutdown.is_set():
                try:
                    if self.bus is None:
                        self.bus = self.factory(self.config['student_port'])
                        self.bus.inspect()
                    self.tick()
                    try:
                        data,event,output,expires = self.requests.get(timeout=.04)
                    except queue.Empty:
                        continue
                    try:
                        require(time.monotonic()<expires, '已丢弃过期请求')
                        output.update(self.execute(data))
                    except Exception as exc:
                        output['error']=str(exc)
                        try:
                            self.release('请求异常停止')
                        except Exception as fatal:
                            output['error']=str(fatal)
                        self.publish(notice=output['error'])
                    finally:
                        event.set()
                except Exception as exc:
                    message=str(exc)
                    try:
                        self.release('通信异常停止')
                    except Exception as fatal:
                        message=str(fatal)
                    self.publish(connected=False, error=message, positions=None)
                    # 未确认卸力时不重新连接/重新解锁，保留红色警告。
                    if self.axis is not None:
                        self.shutdown.wait(.2)
                    else:
                        if self.bus is not None:
                            self.bus.close()
                        self.bus=None
                        self.shutdown.wait(.7)
        finally:
            try:
                self.release('服务退出')
            except Exception as exc:
                print(str(exc), file=sys.stderr, flush=True)
            if self.bus:
                self.bus.close()


class Handler(BaseHTTPRequestHandler):
    controller = None

    def send_json(self, status, data):
        body=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != '/state':
            self.send_error(404)
            return
        self.send_json(200,self.controller.snapshot())

    def do_POST(self):
        try:
            require(self.path=='/command', '未知接口')
            require(self.headers.get('Origin') in ALLOWED_ORIGINS, '拒绝跨站控制请求')
            require(self.headers.get('X-Control-Token')==self.controller.token,'控制令牌无效')
            length=int(self.headers.get('Content-Length','0'))
            require(0<length<=2048,'请求大小无效')
            require(self.headers.get('Content-Type','').split(';')[0]=='application/json','需要JSON')
            data=json.loads(self.rfile.read(length))
            require(isinstance(data,dict),'需要JSON对象')
            self.send_json(200,self.controller.request(data))
        except Exception as exc:
            self.send_json(400,{'error':str(exc)})

    def log_message(self,*_):
        pass


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[2]/'configs'/'robot.local.json')
    args=parser.parse_args()
    controller=Controller(load_config(args.config))
    Handler.controller=controller
    server=ThreadingHTTPServer(('127.0.0.1',8767),Handler)
    thread=threading.Thread(target=controller.run,daemon=True)
    thread.start()
    print('学生端只读启动：127.0.0.1:8767；运动需页面单独解锁。',flush=True)
    try:
        server.serve_forever()
    finally:
        controller.shutdown.set()
        server.server_close()
        thread.join(timeout=5)
        if thread.is_alive():
            print('紧急：串口线程未退出，请确认学生端DC电源已断开',file=sys.stderr)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(0))
    try:
        main()
    except KeyboardInterrupt:
        pass
