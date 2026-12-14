#!/usr/bin/env python3
"""Torque-OFF-only recovery after the operator confirms physical support.

No goal, enable, PID or mode writes. Safe to reconnect to an already enabled
session because this entry point can ONLY request torque off, then read back.
"""
import argparse
import json
from pathlib import Path
import time
from calibrate_grasp_cameras import ROOT,save_json
from guarded_position_bus import diag,NarrowTransport,ensure


class OffOnlyTransport(NarrowTransport):
    def allow_once(self,motor,address,payload):
        ensure(address==40 and tuple(payload)==(0,),'恢复通道只允许关闭扭矩')
        return super().allow_once(motor,address,payload)


def disable(config,*,supported_confirmed,reader_factory=None):
    ensure(supported_confirmed is True,'必须先确认当前臂身已由实体支撑承托')
    reader=(reader_factory or diag.DiagnosticBus)(config)
    result={'kind':'operator_supported_torque_off_recovery','motion_targets_written':False,
            'operator_supported_confirmed':True,'torque_off_confirmed':False,'errors':[]}
    wire=OffOnlyTransport(reader.link)
    try:
        result['before']=reader.snapshot(config);reader.sdk.portHandler.ser=wire
        for i in range(1,7):
            try:
                wire.allow_once(i,40,[0]);status,error=reader.sdk.write1ByteTxRx(i,40,0)
                ensure(status==reader.success and error==0,f'ID{i}关闭指令未确认')
                ensure(reader.value(reader.sdk.read1ByteTxRx(i,40))==0,f'ID{i}扭矩关闭读回失败')
            except Exception as exc:result['errors'].append(str(exc))
        time.sleep(.1)
        result['final_torque']=[reader.value(reader.sdk.read1ByteTxRx(i,40)) for i in range(1,7)]
        result['torque_off_confirmed']=not result['errors'] and result['final_torque']==[0]*6
    except Exception as exc:result['errors'].append(str(exc))
    finally:result['write_packets']=wire.writes;reader.close()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--supported-confirmed',action='store_true');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/robot.local.json');a=p.parse_args()
    if a.output.exists():raise ValueError('拒绝覆盖既有恢复报告')
    result=disable(json.loads(a.config.read_text()),supported_confirmed=a.supported_confirmed)
    save_json(a.output,result);print(json.dumps({k:v for k,v in result.items() if k not in ['before','write_packets']},ensure_ascii=False,indent=2))
    return 0 if result['torque_off_confirmed'] else 2


if __name__=='__main__':raise SystemExit(main())
