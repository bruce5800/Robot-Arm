# ARCHIVED HARDWARE EXPERIMENT: not an offline test or a supported production entry point.
import sys as _archive_sys
if __name__ != "__main__" or "--allow-archived-hardware" not in _archive_sys.argv:
    raise SystemExit("历史硬件试验已归档；禁止导入/自动发现。人工审查后才可显式使用 --allow-archived-hardware。")
_archive_sys.argv.remove("--allow-archived-hardware")
#!/usr/bin/env python3
"""Bounded physical test: student shoulder only, P=24 then 28; retain P=24 and torque off."""
import importlib.util
import json
import signal
import sys
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('follow', ROOT / 'scripts/teleop/six_axis_follow.py')
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)


def main():
    config = json.loads((ROOT / 'configs/robot.local.json').read_text())
    joint = config['joints'][1]
    f.validate(config, True)
    path = Path(__file__).with_name('shoulder_p24_28_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.jsonl')
    with path.open('x') as log, ExitStack() as stack:
        def emit(row):
            line = json.dumps(row, ensure_ascii=False)
            log.write(line + '\n'); log.flush()
            print(line, flush=True)
        bus = f.Bus(config['student_port'], 1000000, stack)
        bus.inspect()  # all six idle, correct model, torque off and acceptable supply
        original = {a: bus.byte(2,a) for a in (21,22,23,55)}
        f.ensure(original[21] in (20,24), 'P不是20或24，停止，重新确认基线')
        positions = bus.positions()
        target = positions[1]
        lo, hi = joint['student_range']
        emit({'event':'precheck','shoulder_position':target,'safe_range':[lo,hi],
              'test_start_range':[lo+61,hi-61],'P':original[21]})
        if '--check' in sys.argv:
            return
        f.ensure(lo + 60 < target < hi - 60, '肩部接近限位，拒绝试验')
        emit({'event':'baseline','port':config['student_port'], 'id':2,
              'original':dict(original),'restore_P':24,'positions':positions,'fixed_target':target,
              'note':'current is raw; no model-specific amp conversion assumed'})
        changed = False
        touched = False
        try:
            # User explicitly requested retaining P=24 after this comparison.
            original[21] = 24
            for gain in (24,28):
                # Remain at the same reference pose. Never chase a sagged position.
                current = f.value(bus.sdk.ReadPos(2))
                f.ensure(abs(current-target) <= 3*f.TICKS_PER_DEG,
                         '两档之间肩部偏离参考超过3°，停止；请支撑并重新摆齐')
                if bus.byte(2,21) != gain:
                    changed = True
                    f.written(bus.sdk.write1ByteTxRx(2,55,0))
                    f.written(bus.sdk.write1ByteTxRx(2,21,gain))
                    f.ensure(bus.byte(2,21)==gain, 'P写入未确认')
                    f.written(bus.sdk.write1ByteTxRx(2,55,1))
                bus.command(2,target,55)
                f.ensure(bus.word(2,42)==target,'固定目标读回失败')
                touched = True
                bus.torque(2,True)
                start = time.monotonic()
                high_load = None
                samples=[]
                emit({'event':'stage_start','P':gain,'duration_s':5})
                while time.monotonic()-start < 5:
                    tick=time.monotonic()
                    data, comm, error = bus.sdk.readTxRx(2,56,15)
                    f.ensure(comm==f.COMM_SUCCESS and error==0 and len(data)==15,
                             f'反馈失败 comm={comm} error={error}')
                    pos=bus.sdk.scs_tohost(bus.sdk.scs_makeword(data[0],data[1]),15)
                    load=bus.sdk.scs_tohost(bus.sdk.scs_makeword(data[4],data[5]),10)
                    current_raw=bus.sdk.scs_tohost(bus.sdk.scs_makeword(data[13],data[14]),15)
                    voltage, temp = data[6]/10, data[7]
                    err=(target-pos)/f.TICKS_PER_DEG
                    row={'event':'sample','P':gain,'t':round(tick-start,3),
                         'target':target,'position':pos,'error_deg':round(err,3),
                         'load_raw':load,'current_raw':current_raw,
                         'voltage':voltage,'temperature':temp}
                    emit(row); samples.append(row)
                    f.ensure(lo<=pos<=hi and abs(err)<=5,'肩部偏差超过5°或越界，停止试验')
                    f.ensure(6.5<=voltage<=7.6,'试验电压异常')
                    f.ensure(temp < 45,'温度达到45℃，停止试验')
                    if abs(load)>700:
                        if high_load is None: high_load=tick
                        f.ensure(tick-high_load < .3,'高负载持续超过0.3秒，停止试验')
                    else: high_load=None
                    f.ensure(bus.byte(2,40)==1 and bus.word(2,42)==target,
                             '扭矩或目标改变，停止试验')
                    f.ensure(time.monotonic()-tick<.25,'采样工作超过250ms，停止试验')
                    time.sleep(max(0,.1-(time.monotonic()-tick)))
                emit({'event':'summary','P':gain,'samples':len(samples),
                      'mean_abs_error_deg':sum(abs(r['error_deg']) for r in samples)/len(samples),
                      'max_abs_error_deg':max(abs(r['error_deg']) for r in samples),
                      'max_temperature':max(r['temperature'] for r in samples),
                      'max_abs_current_raw':max(abs(r['current_raw']) for r in samples)})
                bus.torque(2,False)
        finally:
            # Independent cleanup attempts: a torque error must not skip P restoration.
            failures=[]
            if touched:
                try: bus.torque(2,False)
                except Exception as exc: failures.append(f'卸力未确认：{exc}')
            if changed:
                try:
                    f.written(bus.sdk.write1ByteTxRx(2,55,0))
                    f.written(bus.sdk.write1ByteTxRx(2,21,original[21]))
                    f.ensure(bus.byte(2,21)==original[21],'P恢复读回失败')
                except Exception as exc: failures.append(f'P恢复未确认：{exc}')
                try:
                    f.written(bus.sdk.write1ByteTxRx(2,55,original[55]))
                    f.ensure(bus.byte(2,55)==original[55],'锁状态恢复失败')
                except Exception as exc: failures.append(f'锁恢复未确认：{exc}')
            emit({'event':'cleanup','failures':failures,'log':str(path)})
            f.ensure(not failures, '请保持机械支撑，必要时断电！'+'；'.join(failures))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(SystemExit('terminated')))
    main()
