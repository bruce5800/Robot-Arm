"""Sensor-based skill execution. Only GoalExpert may access cube ground truth."""
import numpy as np
from vision_goal import CubeTracker
from act_direction_sim import sim_to_reference

HEIGHTS=np.array([.055,.0125,.0125,.060])
GRIP=np.array([.55,.55,.10,.10])
CLEARANCE=np.array([0.,.003])
STATE_DIM=36
VISUAL_DIM=10


class GoalSensors:
    """Causal RGB/calibration/proprioception observer plus command memory."""
    def __init__(self,*,cube_side_m=.025,include_joint_state=True):
        self.tracker=CubeTracker(cube_side_m=cube_side_m);self.phase=0;self.closed_age=0.;self.locked_xy=None
        self.heights=HEIGHTS.copy();self.heights[1:3]=cube_side_m/2
        self.include_joint_state=include_joint_state
        self.last_goal=None;self.previous_eef=None;self.previous_time=None
    def observe(self,observation,calibration,eef,tool_rotation,time_s):
        eef=np.asarray(eef).copy();xy=self.tracker.update(observation,calibration,locked=self.locked_xy is not None)
        valid=xy is not None
        if xy is None:xy=eef[:2]-CLEARANCE  # no detection: stay at sensed hand position
        base=xy+CLEARANCE if self.locked_xy is None else self.locked_xy.copy()
        velocity=np.zeros(3)
        if self.previous_time is not None and time_s>self.previous_time+1e-8:
            velocity=(eef-self.previous_eef)/(time_s-self.previous_time)
        if self.last_goal is None:self.last_goal=eef.copy()
        state=np.r_[observation['state'] if self.include_joint_state else np.empty(0),eef,velocity,self.last_goal,np.eye(4)[self.phase],self.closed_age,tool_rotation[:2,2]]
        visual=np.r_[xy,base,base-eef[:2],self.tracker.last_visible,self.tracker.last_quality]
        self.previous_eef=eef;self.previous_time=time_s
        assert state.shape==((STATE_DIM if self.include_joint_state else 16),) and visual.shape==(VISUAL_DIM,)
        return {'state':state.astype(np.float32),'visual':visual.astype(np.float32),'base_xy':base.copy(),'eef':eef.copy(),'valid':valid}
    def action(self,phase,offset,packet):
        phase=int(phase)
        if self.locked_xy is not None and phase>=2:xy=self.locked_xy.copy()
        else:xy=packet['base_xy']+np.clip(np.asarray(offset),-.006,.006)
        return np.r_[xy,self.heights[phase]],float(GRIP[phase])
    def commit(self,phase,goal,dt):
        phase=int(phase)
        if phase>=2:
            if self.phase<2:self.locked_xy=np.asarray(goal[:2]).copy();self.closed_age=0.
            self.closed_age=min(self.closed_age+dt,2.)
        else:self.locked_xy=None;self.closed_age=0.
        self.phase=phase;self.last_goal=np.asarray(goal).copy()


def execute_goal(env,goal,grip):
    """IK receives the policy's selected Cartesian goal, not object coordinates."""
    delta=np.asarray(goal)-env.anchor
    waypoint=env.anchor+delta*min(1.,.004/max(np.linalg.norm(delta),1e-9))
    q,error=env.solve_ik(waypoint,env.data.qpos[:6]);q[5]=grip
    # Known synthetic robot gravity compensation, not object-state feedback.
    # ik_data is an independent robot kinematic calculation with zero velocity.
    # The cube is a free body and does not enter the first five bias torques.
    q[:5]+=env.ik_data.qfrc_bias[:5]/env.model.actuator_gainprm[:5,0]
    return sim_to_reference(q,env.robot,env.mapping),error


class GoalExpert:
    """Privileged supervision source; never instantiated in learned evaluation."""
    def decide(self,env,sensors):
        cube=env.cube_position;phase=sensors.phase;goal_xy=cube[:2]+CLEARANCE
        if sensors.locked_xy is not None and phase>=2:goal_xy=sensors.locked_xy
        xyerror=np.linalg.norm(env.anchor[:2]-goal_xy)
        both=np.all(env.contacts()>.03)
        if phase==0 and xyerror<.0018 and abs(env.anchor[2]-.055)<.0025:phase=1
        elif phase==1:
            if xyerror<.002 and abs(env.anchor[2]-.0125)<.0025:phase=2
            elif xyerror>.008 and env.anchor[2]<.030:phase=0
        elif phase==2:
            if sensors.closed_age>=.35 and both:phase=3
            elif sensors.closed_age>1. and not both:phase=0
        elif phase==3 and sensors.closed_age>1. and cube[2]<.030 and not both:phase=0
        if phase<2:goal_xy=cube[:2]+CLEARANCE
        return phase,np.r_[goal_xy,HEIGHTS[phase]],float(GRIP[phase])
