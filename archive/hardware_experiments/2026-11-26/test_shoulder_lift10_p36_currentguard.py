# ARCHIVED HARDWARE EXPERIMENT: not an offline test or a supported production entry point.
import sys as _archive_sys
if __name__ != "__main__" or "--allow-archived-hardware" not in _archive_sys.argv:
    raise SystemExit("历史硬件试验已归档；禁止导入/自动发现。人工审查后才可显式使用 --allow-archived-hardware。")
_archive_sys.argv.remove("--allow-archived-hardware")
#!/usr/bin/env python3
"""One bounded lift: shoulder P24/P28, negative 114 ticks (~10deg), hold 3s, return.
Only IDs 1-5 enabled. No calibration/limit changes; optional P28 trial retains P28.
"""
import argparse
import importlib.util
import json
import signal
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('follow',ROOT/'scripts/teleop/six_axis_follow.py')
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
ACTIVE=(1,2,3,4,5)


def main():
    parser=argparse.ArgumentParser(description='Bounded 10 degree lift, P24 or P28; retain P28.')
    parser.add_argument('--gain',type=int,choices=(36,),required=True)
    args=parser.parse_args()
    gain=args.gain
    offset=114
    config=json.loads((ROOT/'configs/robot.local.json').read_text())
    f.validate(config,True)
    path=Path(__file__).with_name(f'shoulder_lift10_currentguard_elbow28_p{gain}_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.jsonl')
    with path.open('x') as log, ExitStack() as stack:
        def emit(row):
            line=json.dumps(row,ensure_ascii=False)
            log.write(line+'\n');log.flush();print(line,flush=True)
        bus=f.Bus(config['student_port'],1000000,stack)
        bus.inspect()
        f.ensure(bus.byte(2,21)==gain-4,'肩部P不是本档前一档，拒绝动作')
        f.ensure(bus.byte(3,21)==28,'肘部P不是28，拒绝动作')
        initial=bus.positions()
        initial2=bus.positions()
        f.ensure(all(abs(a-b)<=2 for a,b in zip(initial,initial2)),'初始姿态在移动，拒绝动作')
        for j,p in zip(config['joints'],initial):
            lo,hi=j['student_range']
            f.ensure(lo<=p<=hi,f"ID {j['id']} 初始越界")
        f.ensure(initial[1]-offset>=config['joints'][1]['student_range'][0]+30,'抬升目标接近限位')
        emit({'event':'precheck','initial':initial,'shoulder_P_before':bus.byte(2,21),'elbow_P':28,'sample_current_stop_mA':500,'test_P':gain,
              'shoulder_lift_target':initial[1]-offset,'active_ids':ACTIVE,
              'direction':'negative position lifts (user verified)'})
        touched=False
        gain_touched=False
        original_lock=bus.byte(2,55)
        high_since={i:None for i in ACTIVE}
        samples=[]
        target=list(initial)
        def sample(stage):
            tick=time.monotonic()
            rows=[]
            for i in ACTIVE:
                data,comm,error=bus.sdk.readTxRx(i,56,15)
                f.ensure(comm==f.COMM_SUCCESS and error==0 and len(data)==15,
                         f'ID {i} 反馈失败 comm={comm} error={error}')
                pos=bus.sdk.scs_tohost(bus.sdk.scs_makeword(data[0],data[1]),15)
                load=bus.sdk.scs_tohost(bus.sdk.scs_makeword(data[4],data[5]),10)
                current=bus.sdk.scs_tohost(bus.sdk.scs_makeword(data[13],data[14]),15)
                v,temp=data[6]/10,data[7]
                lo,hi=config['joints'][i-1]['student_range']
                err=(target[i-1]-pos)/f.TICKS_PER_DEG
                rows.append({'id':i,'position':pos,'target':target[i-1],
                             'error_deg':round(err,3),'load_raw':load,
                             'current_raw':current,'current_mA_estimate':abs(current)*6.5,'voltage':v,'temperature':temp})
                if abs(current)*6.5 >= 500:
                    emit({'event':'fault','stage':stage,'joint':rows[-1],'reason':'sample_current_ge_500mA'})
                f.ensure(abs(current)*6.5 < 500,f'ID {i} 采样电流达到0.5A试验门槛')
                f.ensure(lo<=pos<=hi and abs(pos-initial[i-1]) <= (136 if i==2 else 34),
                         f'ID {i} 偏离初始姿态过大/越界')
                if abs(err)>3:
                    emit({'event':'fault','stage':stage,'joint':rows[-1],'reason':'tracking_error_gt_3deg'})
                f.ensure(abs(err)<=3,f'ID {i} 跟随误差超过3°')
                f.ensure(6.5<=v<=7.6 and temp<45,f'ID {i} 电压/温度异常')
                if abs(load)>700:
                    if high_since[i] is None: high_since[i]=tick
                    f.ensure(tick-high_since[i]<.3,f'ID {i} 持续高负载')
                else: high_since[i]=None
                f.ensure(bus.byte(i,40)==1,f'ID {i} 扭矩状态改变')
            emit({'event':'sample','stage':stage,'joints':rows})
            samples.append((stage,rows))
            f.ensure(time.monotonic()-tick<.25,'采样工作超过250ms')
            time.sleep(max(0,.1-(time.monotonic()-tick)))
        try:
            if bus.byte(2,21) != gain:
                gain_touched=True
                f.written(bus.sdk.write1ByteTxRx(2,55,0))
                f.written(bus.sdk.write1ByteTxRx(2,21,gain))
                f.ensure(bus.byte(2,21)==gain,'P写入未确认')
                f.written(bus.sdk.write1ByteTxRx(2,55,1))
            # Preload present-position goals before enabling any actuator.
            for i in ACTIVE:
                bus.command(i,initial[i-1],55)
                f.ensure(bus.word(i,42)==initial[i-1],f'ID {i} 初始目标不一致')
            f.ensure(all(abs(a-b)<=2 for a,b in zip(bus.positions(),initial)),
                     '预置目标时姿态变化，拒绝使能')
            touched=True
            for i in ACTIVE: bus.torque(i,True)
            for _ in range(10): sample('initial_hold')
            for step in range(1,61):
                target[1]=initial[1]-round(offset*step/60)
                bus.command(2,target[1],55)
                sample('lift')
            for _ in range(30): sample('lift_hold')
            for step in range(1,61):
                target[1]=initial[1]-offset+round(offset*step/60)
                bus.command(2,target[1],55)
                sample('return')
            for _ in range(10): sample('return_hold')
            final=bus.positions()
            f.ensure(all(abs(final[i-1]-initial[i-1])<=12 for i in ACTIVE),
                     '返回起始位置误差超过约1°')
            hold=[row for stage,rows in samples if stage=='lift_hold'
                  for row in rows if row['id']==2]
            emit({'event':'summary','shoulder_hold_mean_abs_error_deg':
                  sum(abs(r['error_deg']) for r in hold)/len(hold),
                  'shoulder_hold_max_abs_error_deg':max(abs(r['error_deg']) for r in hold),
                  'shoulder_hold_max_abs_current_raw':max(abs(r['current_raw']) for r in hold),
                  'final':final,'note':'Encoder feedback cannot establish physical table contact or actual clearance.'})
        finally:
            failures=[]
            if touched:
                # Bounded low lift over soft pad; do not issue blind recovery motion on faults.
                for i in reversed(ACTIVE):
                    try: bus.torque(i,False)
                    except Exception as exc: failures.append(f'ID {i}: {exc}')
            if gain_touched:
                try:
                    f.written(bus.sdk.write1ByteTxRx(2,55,0))
                    f.written(bus.sdk.write1ByteTxRx(2,21,gain))
                    f.ensure(bus.byte(2,21)==gain,'保留本档P未确认')
                except Exception as exc: failures.append(f'P恢复：{exc}')
                try:
                    f.written(bus.sdk.write1ByteTxRx(2,55,original_lock))
                    f.ensure(bus.byte(2,55)==original_lock,'锁状态恢复未确认')
                except Exception as exc: failures.append(f'锁恢复：{exc}')
            emit({'event':'cleanup' ,'failures':failures,'retained_shoulder_P':gain,'log':str(path)})
            f.ensure(not failures,'卸力未确认，请断开DC电源：'+str(failures))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(SystemExit('terminated')))
    main()
