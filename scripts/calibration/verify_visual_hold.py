"""Read-only, independent recheck of a lifted cube in the same powered session."""
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
from audit_local_gauge import external_marker_pixels, fixed_reference_check
from calibrate_grasp_cameras import save_json
from image_grasp_geometry import visible_cube_box
from real_cube_perception import attachment_consistent, visible_in_volume
from guarded_position_bus import ensure
from supervised_image_client import SessionClient
from supervised_metric_servo import MetricReference
from local_visual_geometry import board_pose


def verify(session,trial,gauge):
    c=SessionClient(session)
    r=json.loads((trial/'report.json').read_text())
    ref=MetricReference(gauge,maximum_position95_m=.005)
    contact=trial/'closed_on_board'
    base=json.loads((contact/'state.json').read_text())
    ensure(Path(base['frame_paths']['wrist']).resolve().parent==(session/'frames').resolve(),'会话不一致')
    jaw=r['jaw_contact_candidate']
    z0=r['contact_approach']['feature'][2]
    w0,a0=visible_cube_box(cv2.imread(str(contact/'wrist.jpg')))
    im=cv2.imread(str(contact/'workspace.jpg'))
    k=gauge['intrinsics']['workspace'];pose=board_pose(im,k);board=external_marker_pixels(im)
    ensure(len(board)>=4,'固定板参考不足')
    xy=np.asarray(r['contact_approach']['feature'][:2])/1000-[0,.003]
    def center(image):
        b,_=visible_in_volume(image,pose,k,target_xy=xy,maximum_height=.10)
        return (b[[0,2]]+b[[1,3]])/2
    origin=center(im)
    end=time.monotonic()+5;window=[];last=[0,0];errors=[]
    while time.monotonic()<end:
        s=c.state();t=[s['frame_times'][k] for k in ('workspace','wrist')]
        if any(a<=b for a,b in zip(t,last)):time.sleep(.025);continue
        last=t
        try:
            ensure(0<=time.monotonic_ns()-min(t)<200_000_000 and abs(t[0]-t[1])<100_000_000,'图像过期或不同步')
            ensure(max(abs(v-s['sample']['read_end_ns']) for v in t)<100_000_000,'反馈配对过期')
            w=cv2.imread(s['frame_paths']['wrist']);e=cv2.imread(s['frame_paths']['workspace'])
            b,a=visible_cube_box(w);p=center(e);shift=float(np.linalg.norm(p-origin))
            f,q=ref.observe(w);z=float(f[2])
            fixed=fixed_reference_check(e,{},None,board)
            actual=s['sample']['positions'][5]
            ensure(attachment_consistent(w0,a0,b,a) and shift>=12 and fixed['passed'],'双视角附着或板面稳定性不足')
            ensure(s['goals'][5]==jaw['goal_q6'] and actual>=jaw['actual_q6']-8 and actual-jaw['goal_q6']>=8,'夹爪接触不足')
            ensure(z>=max(50,z0+37),'抬升高度不足')
            if window and max(v-u for v,u in zip(t,window[-1]['timestamps']))>200_000_000:window=[]
            window.append(dict(timestamps=t,tool_height_mm=z,lift_mm=z-z0,external_center=p.tolist(),
                external_shift_px=shift,wrist_box=b.tolist(),jaw_raw=actual,fixed_board=fixed,state=s))
            if len(window)>=8 and min(v-u for v,u in zip(t,window[0]['timestamps']))>=1_000_000_000:
                ensure(np.max(np.ptp([v['external_center'] for v in window],axis=0))<=3,'红块位置未稳定')
                return dict(physical_grasp_success=True,uses_learned_policy=False,records=window,
                    contact_height_mm=z0,source=str(trial),errors=errors)
        except ValueError as exc:
            errors.append(str(exc));window=[]
        time.sleep(.055)
    return dict(physical_grasp_success=False,errors=errors,records=window)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('session','trial','gauge','output'):parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    ensure(not args.output.exists(),'保留已有验证')
    report=verify(args.session,args.trial,json.loads(args.gauge.read_text()))
    save_json(args.output,report)
    print(report['physical_grasp_success'],len(report['records']),report['errors'][-3:])
