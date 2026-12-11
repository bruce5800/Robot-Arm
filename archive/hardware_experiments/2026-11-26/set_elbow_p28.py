# ARCHIVED HARDWARE EXPERIMENT: not an offline test or a supported production entry point.
import sys as _archive_sys
if __name__ != "__main__" or "--allow-archived-hardware" not in _archive_sys.argv:
    raise SystemExit("历史硬件试验已归档；禁止导入/自动发现。人工审查后才可显式使用 --allow-archived-hardware。")
_archive_sys.argv.remove("--allow-archived-hardware")
#!/usr/bin/env python3
"""Set only student elbow EEPROM P=28, leave all torque off; preserve lock state."""
import importlib.util
import json
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('follow',ROOT/'scripts/teleop/six_axis_follow.py')
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
c=json.loads((ROOT/'configs/robot.local.json').read_text())
with ExitStack() as stack:
    bus=f.Bus(c['student_port'],1000000,stack)
    bus.inspect()
    original={a:bus.byte(3,a) for a in (21,22,23,55)}
    f.ensure(original[21] in (24,28),'肘部P不是预期的24或28，停止')
    before={'elbow':original,'shoulder_P':bus.byte(2,21),'positions':bus.positions()}
    path=Path(__file__).with_name('elbow_p28_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.json')
    record={'port':c['student_port'],'before':before,'requested_elbow_P':28,'completed':False}
    path.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    try:
        if original[21]!=28:
            f.written(bus.sdk.write1ByteTxRx(3,55,0))
            f.written(bus.sdk.write1ByteTxRx(3,21,28))
        f.ensure(bus.byte(3,21)==28,'肘部P28读回未确认')
    finally:
        f.written(bus.sdk.write1ByteTxRx(3,55,original[55]))
        f.ensure(bus.byte(3,55)==original[55],'肘部EEPROM锁状态恢复未确认')
    record['after']={'elbow_P':bus.byte(3,21),'elbow_D':bus.byte(3,22),
                     'elbow_I':bus.byte(3,23),'shoulder_P':bus.byte(2,21),
                     'torque':[bus.byte(i,40) for i in f.IDS]}
    record['completed']=True
    path.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(record,ensure_ascii=False),flush=True)
    print(path,flush=True)
