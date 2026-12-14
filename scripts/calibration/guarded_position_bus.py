"""Narrow volatile position/torque writer. No EEPROM, PID or wheel-mode writes.

Construction is READ ONLY. arm_at_supported_pose is an explicit powered action.
No automatic unloading away from a confirmed supported starting pose.
"""
import importlib.util
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('guarded_read_diag',ROOT/'scripts/monitor/student_readonly_diagnostic.py')
diag=importlib.util.module_from_spec(spec);spec.loader.exec_module(diag)


def ensure(ok,message):
    if not ok:raise ValueError(message)


class NarrowTransport(diag.guard.ReadOnlyTransport):
    def __init__(self,link,limits=None):
        super().__init__(link);self.permit=None;self.writes=[]
        self.limits=limits or [(0,4095)]*6
    def allow_once(self,motor,address,payload):
        self.permit=None
        payload=tuple(payload)
        ensure(type(motor) is int and motor in range(1,7),'非法写入ID')
        ensure(all(type(v) is int and 0<=v<=255 for v in payload),'载荷必须为字节')
        ensure((address==40 and payload in ((0,),(1,))) or
               (address==41 and len(payload)==7 and payload[0]==5 and payload[3:]==(0,0,55,0)),
               '仅允许固定参数的位置指令和扭矩开关')
        if address==41:
            q=payload[1]+256*payload[2];lo,hi=self.limits[motor-1]
            ensure(0<=q<=4095 and lo<=q<=hi,'位置载荷超出模角或配置范围')
        self.permit=(motor,address,payload)
    def write(self,packet):
        p=bytes(packet)
        if len(p)>=5 and p[4] in (1,2):return super().write(p)
        permit,self.permit=self.permit,None
        ensure(len(p)>=8 and p[:2]==b'\xff\xff' and p[3]+4==len(p) and sum(p[2:])&255==255,'无效协议帧')
        ensure(p[4]==3 and permit==(p[2],p[5],tuple(p[6:-1])),'非授权目标/参数/广播写入被阻止')
        self.writes.append(p.hex());return self.link.write(p)


def validate_goal(config,home,previous,actual,goal,*,max_step=2,allow_id5=False,envelope_reference=None):
    goal=np.asarray(goal)
    ensure(goal.shape==(6,) and np.isfinite(goal).all() and np.all(goal==np.rint(goal)),'目标需为六个整数刻度')
    for i,(joint,p) in enumerate(zip(config['joints'],goal)):
        lo,hi=joint['student_range'];ensure(lo<=p<=hi,f'ID{i+1}目标超出配置范围')
    delta=goal-np.asarray(previous)
    ensure(np.all(np.abs(delta[:3])<=max_step) and abs(delta[3])<=2*max_step and abs(delta[4])<=max_step and abs(delta[5])<=max_step,'单步目标变化超限')
    ensure(np.all(np.abs(goal-np.asarray(actual))<=22),'目标领先反馈超过22刻度，拒绝积累跟随误差')
    reference=home if envelope_reference is None else envelope_reference
    ensure(abs(goal[0]-reference[0])<=180 and np.all(np.abs(goal[1:4]-np.asarray(reference)[1:4])<=460),'超出局部关节包络')
    ensure(abs(goal[4]-home[4])<=180,'腕旋转超出局部±180刻度包络')
    ensure(abs(goal[4]-previous[4])<2048,'拒绝ID5电动跨零')
    if not allow_id5:ensure(goal[4]==home[4],'ID5未确认自然解绕，拒绝移动')
    return goal.astype(int).tolist()


class PositionSession:
    def __init__(self,config,*,reader_factory=None,envelope_reference=None):
        diag.guard.validate_config(config)
        for joint in config['joints']:
            bounds=joint.get('student_range',[])
            ensure(joint.get('verified') is True,'必须使用已确认的六轴范围')
            ensure(len(bounds)==2 and all(type(v) is int for v in bounds) and 0<=bounds[0]<bounds[1]<=4095,'配置范围无效')
        if envelope_reference is not None:
            ensure(len(envelope_reference)==6 and all(type(v) is int and j['student_range'][0]<=v<=j['student_range'][1] for j,v in zip(config['joints'],envelope_reference)),'局部包络基准必须为有效实测关节姿态')
        self.envelope_reference=envelope_reference
        self.config=config;self.reader=(reader_factory or diag.DiagnosticBus)(config);self.sdk=self.reader.sdk
        self.wire=NarrowTransport(self.reader.link,[j['student_range'] for j in config['joints']]);self.sdk.portHandler.ser=self.wire
        self.owned=set();self.home=None;self.goals=None;self.armed=False;self.moved=False;self.allow_id5=False
        self.fault=None;self.preload_events=[]
        self.rotation=diag.guard.rotation.RotationTracker()
        try:
            self.snapshot=self.reader.snapshot(config)
            ensure(all(m['mode']==0 for m in self.snapshot),'所有轴必须位置模式')
            ensure(all(m['torque']==0 for m in self.snapshot),'已有扭矩开启；本会话不自动卸力')
        except BaseException:
            self.reader.close();raise
        self.last_sample=None
        self.last_observed=None

    def value(self,result):return self.reader.value(result)
    def byte(self,i,a):return self.value(self.sdk.read1ByteTxRx(i,a))
    def word(self,i,a):return self.value(self.sdk.read2ByteTxRx(i,a))
    def position(self,i):return self.value(self.sdk.ReadPos(i))
    def written(self,result):
        status,error=result;ensure(status==self.reader.success and error==0,f'写入未确认：{status}, {error}')
    def torque(self,i,enabled):
        self.wire.allow_once(i,40,[int(enabled)])
        try:self.written(self.sdk.write1ByteTxRx(i,40,int(enabled)))
        finally:self.wire.permit=None
        ensure(self.byte(i,40)==int(enabled),f'ID{i}扭矩状态未确认')
    def position_command(self,i,q):
        payload=[5,q&255,(q>>8)&255,0,0,55,0];self.wire.allow_once(i,41,payload)
        try:self.written(self.sdk.WritePosEx(i,q,55,5))
        finally:self.wire.permit=None
        ensure(self.word(i,42)==q,f'ID{i}目标读回不一致')

    def sample(self):
        try:return self._sample()
        except BaseException as exc:
            if self.armed:self.fault=str(exc)
            raise

    def observe(self):
        """Raw telemetry only. Never refresh the feedback accepted by command()."""
        self.last_observed=None
        start=time.monotonic_ns()
        q=[self.position(i) for i in range(1,7)]
        torque=[self.byte(i,40) for i in range(1,7)]
        mode=[self.byte(i,33) for i in range(1,7)]
        voltage=[self.byte(i,62)/10 for i in range(1,7)]
        current=[self.word(i,69) for i in range(1,7)]
        temperature=[self.byte(i,63) for i in range(1,7)]
        end=time.monotonic_ns()
        self.last_observed={'positions':q,'torque':torque,'mode':mode,'voltage':voltage,
            'current_raw':current,'temperature_c':temperature,'read_start_ns':start,'read_end_ns':end}
        return self.last_observed

    def _sample(self):
        observed=self.observe()
        q,torque,mode=observed['positions'],observed['torque'],observed['mode']
        voltage,temperature=observed['voltage'],observed['temperature_c']
        start,end=observed['read_start_ns'],observed['read_end_ns']
        ensure(all(0<=p<=4095 for p in q),'编码器读数无效')
        ensure(mode==[0]*6,'位置模式发生变化，停止发送目标')
        ensure(all(j['student_range'][0]<=p<=j['student_range'][1] for j,p in zip(self.config['joints'],q)),'反馈离开配置范围')
        ensure(end-start<200_000_000,'硬件采样超过200ms')
        self.rotation.add(q[4],end)
        ensure(all(6.5<=v<=8 for v in voltage),'电压越过本机既有预检区间')
        ensure(max(temperature)<45,f'ID{temperature.index(max(temperature))+1}温度{max(temperature)}℃，达到45℃测试门槛，暂停动作')
        if self.armed:ensure(torque==[1]*6,'使能状态发生变化，停止发送新目标')
        self.last_sample=dict(observed,id5_rotation=self.rotation.summary())
        return self.last_sample

    def arm_at_supported_pose(self,*,supported_confirmed,unwound_confirmed=False,acknowledge_auto_enable_preload=False):
        ensure(not self.owned and not self.armed and self.fault is None,'会话不能重复使能或在故障后继续')
        ensure(supported_confirmed is True,'需要当前姿态由支撑承托，手离开夹点')
        samples=[]
        for _ in range(8):samples.append(self.sample());time.sleep(.04)
        ensure(all(s['torque']==[0]*6 for s in samples),'使能前已有扭矩开启')
        q=samples[-1]['positions'];ensure(np.max(np.ptp([s['positions'] for s in samples],axis=0))<=2,'使能前姿态未稳定')
        self.home=list(q);self.goals=list(q);self.allow_id5=unwound_confirmed
        for i in range(1,7):
            joint=self.config['joints'][i-1];lo,hi=joint['student_range']
            ensure(lo<=q[i-1]<=hi and self.word(i,9)<=q[i-1]<=self.word(i,11),f'ID{i}不在配置/硬件范围')
            self.owned.add(i)
            if self.word(i,42)==q[i-1]:
                self.preload_events.append({'id':i,'goal_raw':q[i-1],'reused_verified_current_goal':True})
                continue
            self.position_command(i,q[i-1])
            if acknowledge_auto_enable_preload:time.sleep(.025)
            auto=self.byte(i,40)
            if auto or acknowledge_auto_enable_preload:
                # Observed on this firmware: a position packet also enables
                # torque. Immediately unload the supported joint before any
                # further preload. This is never a stale/zero target enable.
                self.torque(i,False)
                if acknowledge_auto_enable_preload:time.sleep(.010)
                self.preload_events.append({'id':i,'goal_raw':q[i-1],'firmware_auto_enabled':bool(auto),'torque_off_readback':True})
                ensure(acknowledge_auto_enable_preload,'预置目标触发了自动使能；已关闭该轴，需显式采用已知固件预置流程')
            ensure(abs(self.position(i)-q[i-1])<=3,'预置当前目标后出现意外位移')
            ensure(self.byte(i,40)==0,'预置目标后扭矩关闭未确认')
            ensure(self.sample()['torque']==[0]*6,'预置阶段出现延迟或其他轴使能')
        ensure(max(abs(self.position(i)-q[i-1]) for i in range(1,7))<=3,'预置全部目标期间姿态发生变化')
        # All six absolute goals and torque-off states are verified before the
        # final six-axis hold. Some firmware briefly auto-enables during preload.
        for i in range(1,7):ensure(self.word(i,42)==q[i-1],'使能前目标发生变化')
        for i in (2,3,4,1,5,6):self.torque(i,True)
        self.armed=True
        return self.sample()

    def command(self,goal):
        ensure(self.armed,'未使能的会话拒绝目标命令')
        ensure(self.fault is None,'写入故障后禁止继续发目标')
        ensure(self.last_sample is not None and 0<=time.monotonic_ns()-self.last_sample['read_end_ns']<150_000_000,'反馈过期，保持现有目标')
        checked=validate_goal(self.config,self.home,self.goals,self.last_sample['positions'],goal,allow_id5=self.allow_id5,envelope_reference=self.envelope_reference)
        if checked!=self.home:self.moved=True
        try:
            for i,(previous,q) in enumerate(zip(self.goals,checked),1):
                if q!=previous:self.position_command(i,q)
        except BaseException as exc:
            self.fault=str(exc);raise
        self.goals=checked

    def release_supported(self,*,operator_supported=False):
        ensure(not self.moved or operator_supported,'已离开支撑起点，禁止自动卸力；请先恢复支撑')
        if self.home is not None and not operator_supported:
            q=[self.position(i) for i in range(1,7)]
            ensure(max(abs(a-b) for a,b in zip(q[:5],self.home[:5]))<=20,'位置离开支撑起点，不能确认安全卸力')
        errors=[]
        for i in sorted(self.owned):
            try:self.torque(i,False)
            except Exception as exc:errors.append(str(exc))
        ensure(not errors,'扭矩关闭未确认：'+';'.join(errors))
        self.armed=False;self.owned.clear()

    def release_at_returned_supported_home(self,*,scene_unchanged):
        ensure(scene_unchanged is True,'支撑场景发生变化，不能凭关节回位推断支撑')
        ensure(self.armed and self.fault is None and self.goals==self.home,'未完整回到支撑起点目标')
        deadline=time.monotonic()+2.5;stable=0
        while time.monotonic()<deadline:
            s=self.sample()
            if max(abs(q-h) for q,h in zip(s['positions'],self.home))<=2:stable+=1
            else:stable=0
            if stable>=8:break
            time.sleep(.04)
        ensure(stable>=8,'回位反馈未在2刻度内连续稳定；已等待2.5秒')
        self.moved=False
        self.release_supported()

    def close(self):self.reader.close()
