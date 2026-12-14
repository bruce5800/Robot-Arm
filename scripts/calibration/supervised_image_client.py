"""Fresh-frame client for the single-owner supervised position process."""
import json
from pathlib import Path
import time
import cv2
import numpy as np
from guarded_position_bus import ensure


class SessionClient:
    def __init__(self,root):
        self.root=Path(root)
        self.seq=max([int(p.stem) for p in (self.root/'commands').glob('*.json')]+[0])

    def state(self):
        state=json.loads((self.root/'state.json').read_text());now=time.monotonic_ns()
        ensure(0<=now-state['heartbeat_ns']<200_000_000,'会话心跳过期')
        ensure(state['fault'] is None,'会话故障：'+str(state['fault']))
        ensure(state['armed'] and state['sample']['torque']==[1]*6,'六轴未使能保持')
        ensure(0<=now-state['sample']['read_end_ns']<200_000_000,'关节反馈过期')
        return state

    def move(self,goal):
        state=self.state()
        # A nested servo subprocess may have advanced the session's sequence.
        last=state.get('last_command')
        if last:self.seq=max(self.seq,int(Path(last['name']).stem))
        self.seq+=1;name=f'{self.seq:06d}.json'
        request={'action':'move','created_ns':time.monotonic_ns(),
                 'based_on_ns':state['sample']['read_end_ns'],'goal':list(map(int,goal))}
        target=self.root/'commands'/name;tmp=target.with_suffix('.tmp')
        ensure(not target.exists(),'指令编号冲突，禁止覆盖历史轨迹')
        tmp.write_text(json.dumps(request))
        try:target.hardlink_to(tmp)
        finally:tmp.unlink()
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            response=json.loads((self.root/'last_command.json').read_text())
            if response['name']==name:
                ensure(response['accepted'],'指令被拒绝：'+str(response.get('error')))
                return
            time.sleep(.01)
        raise ValueError('指令应答超时，不重复发送')

    def ramp(self,target):
        target=np.asarray(target,dtype=int)
        for _ in range(600):
            state=self.state();goal=np.array(state['goals'])
            if np.array_equal(goal,target):return
            step=np.clip(target-goal,-2,2)
            self.move(goal+step);time.sleep(.06)
        raise ValueError('受限路径步数超限')

    def measure(self,reference,*,count=7,timeout=4.,max_noise95_px=5.):
        values=[];seen=set();errors=[];deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            state=self.state()
            try:
                stamp=state['frame_times']['wrist'];now=time.monotonic_ns()
                ensure(0<=now-stamp<200_000_000,'测量画面过期')
                ensure(abs(stamp-state['sample']['read_end_ns'])<100_000_000,'画面关节配对超时')
                if stamp in seen:time.sleep(.03);continue
                seen.add(stamp)
                image=cv2.imread(state['frame_paths']['wrist'])
                if hasattr(reference,'set_sample'):reference.set_sample(state['sample'])
                feature,quality=reference.observe(image,max_noise95_px=max_noise95_px)
                if hasattr(reference,'augment'):feature=reference.augment(feature,state['sample']['positions'])
                values.append({'feature':feature,'q':np.array(state['sample']['positions']),
                               'quality':quality,'state':state})
                if len(values)>=count:
                    window=values[-count:]
                    if np.max(np.ptp([v['q'] for v in window],axis=0))<=3 and np.max(np.std([v['feature'] for v in window],axis=0))<=1.5:
                        return {'feature':np.median([v['feature'] for v in window],axis=0),
                                'q':np.median([v['q'] for v in window],axis=0),
                                'quality':window[-1]['quality'],'state':window[-1]['state']}
            except ValueError as exc:errors.append(str(exc))
            time.sleep(.05)
        raise ValueError('没有稳定图像测量：'+';'.join(errors[-2:]))
