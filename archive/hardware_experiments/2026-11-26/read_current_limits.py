# ARCHIVED HARDWARE EXPERIMENT: not an offline test or a supported production entry point.
import sys as _archive_sys
if __name__ != "__main__" or "--allow-archived-hardware" not in _archive_sys.argv:
    raise SystemExit("历史硬件试验已归档；禁止导入/自动发现。人工审查后才可显式使用 --allow-archived-hardware。")
_archive_sys.argv.remove("--allow-archived-hardware")
#!/usr/bin/env python3
"""Read-only current and protection configuration. No control or EEPROM writes."""
import importlib.util,json
from pathlib import Path
from contextlib import ExitStack
ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('follow',ROOT/'scripts/teleop/six_axis_follow.py')
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
c=json.loads((ROOT/'configs/robot.local.json').read_text())
with ExitStack() as stack:
 b=f.Bus(c['student_port'],1000000,stack)
 for i in (2,3):
  r={'id':i,'model':hex(f.value(b.sdk.ping(i)))}
  for name,address,size in [('firmware_major',0,1),('firmware_minor',1,1),('P',21,1),('phase',18,1),('unload_mask',19,1),('current_limit_raw',28,2),('current_time_raw',38,1),('temperature_limit',13,1),('overload_time',35,1),('overload_threshold',36,1),('torque_enable',40,1),('current_raw',69,2),('voltage_raw',62,1),('temperature',63,1)]:
   r[name]=(b.byte if size==1 else b.word)(i,address)
  print(json.dumps(r,ensure_ascii=False),flush=True)
