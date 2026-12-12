import importlib.util
from pathlib import Path
import sys
import unittest
import tempfile
import json

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/training'))
from act_history_policy import history_state
from prepare_teacher_dataset import digest
try:
    import torch
except ImportError:torch=None


class CausalHistoryTests(unittest.TestCase):
    def test_irregular_times_give_physical_velocity(self):
        t=np.array([0,.037,.091,.156,.218])
        q=t[:,None]*np.arange(1,7)[None,:]
        feature=history_state(t,q)
        np.testing.assert_allclose(feature[:6],q[-1],rtol=1e-6)
        np.testing.assert_allclose(feature[6:12],np.arange(1,7),rtol=1e-6)
        np.testing.assert_allclose(feature[12:18],np.arange(1,7),rtol=1e-6)
        np.testing.assert_allclose(feature[18:],[1,1])

    def test_future_position_cannot_enter_history(self):
        q=np.array([[0]*6,[.1]*6,[999]*6])
        before=history_state([0,.1,.2],q,now=.1)
        q[-1]=-999
        np.testing.assert_array_equal(before,history_state([0,.1,.2],q,now=.1))
        np.testing.assert_allclose(before[:6],[.1]*6)
        np.testing.assert_allclose(before[6:18],[1]*12)

    def test_reset_has_zero_velocity_and_no_previous_episode(self):
        f=history_state([0],np.ones((1,6)))
        np.testing.assert_array_equal(f[:6],np.ones(6))
        np.testing.assert_array_equal(f[6:],np.zeros(14))
        with self.assertRaises(ValueError):history_state([0,0],np.ones((2,6)))

    def test_correction_rows_do_not_supervise_policy_generated_futures(self):
        from act_history_policy import SimDataset
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'correction.npz'
            np.savez_compressed(path,state=np.zeros((3,20)),commands=np.zeros((3,6)),
                workspace=np.zeros((3,8,8,3),dtype=np.uint8),wrist=np.zeros((3,8,8,3),dtype=np.uint8),first_only=np.array(True))
            (root/'dataset.json').write_text(json.dumps({'splits':{'train':[path.name]},'artifacts':{path.name:digest(path)}}))
            row=SimDataset(root,'train')[1]
            np.testing.assert_array_equal(row['valid'],[True]+[False]*15)

    @unittest.skipUnless(torch is not None,'需要训练依赖')
    def test_weighted_first_step_and_padding(self):
        from act_history_policy import residual_loss
        p=torch.zeros(1,16,6,requires_grad=True);q=torch.zeros(1,6);valid=torch.ones(1,16,dtype=torch.bool)
        y=torch.zeros_like(p);y[:,0]=1
        first,_=residual_loss(p,q,y,valid,torch.ones(6))
        y=torch.zeros_like(p);y[:,-1]=1
        last,_=residual_loss(p,q,y,valid,torch.ones(6))
        self.assertGreater(float(first.detach()),float(last.detach()))
        zero,_=residual_loss(p,q,y,torch.zeros_like(valid),torch.ones(6))
        self.assertEqual(float(zero.detach()),0)
        first.backward();self.assertTrue(torch.isfinite(p.grad).all())


@unittest.skipUnless(importlib.util.find_spec('mujoco') is not None,'需要MuJoCo')
class PhysicalGraspTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/'scripts/simulation'))
        from grasp_env import GraspEnv
        cls.env=GraspEnv()
    @classmethod
    def tearDownClass(cls):cls.env.close()

    def test_free_object_gravity_and_absence_of_attachment(self):
        import mujoco
        env=self.env;env.reset(1)
        self.assertEqual(env.model.neq,0)
        self.assertEqual(env.model.jnt_type[6],mujoco.mjtJoint.mjJNT_FREE)
        np.testing.assert_array_equal(env.model.opt.gravity,[0,0,-9.81])
        self.assertAlmostEqual(env.model.body_mass[env.cube_body],.020)
        # Controlled initial free-fall outside arm reach, not a policy rollout.
        env.data.qpos[6:9]=[.4,.3,.15];mujoco.mj_forward(env.model,env.data)
        for _ in range(25):env.step(env.reference)
        self.assertLess(env.cube_position[2],.014)
        self.assertFalse(env.metrics()['success'])

    def test_contact_fixture_expert_can_lift_but_is_not_policy_evaluation(self):
        from grasp_env import Expert
        env=self.env;env.reset(2);expert=Expert(env)
        for _ in range(100):
            env.step(expert.command())
            if env.hold>=1.1:break
        self.assertTrue(env.metrics()['success'])
        self.assertGreater(env.metrics()['lift_m'],.035)
        self.assertTrue(np.all(env.contacts()>.03))

    def test_commands_cannot_cross_calibrated_joint_envelope(self):
        from act_direction_sim import sim_to_reference
        env=self.env;env.reset(3)
        target=env.data.qpos[:6].copy();target[5]=-1
        for _ in range(15):env.step(sim_to_reference(target,env.robot,env.mapping))
        self.assertGreaterEqual(env.data.ctrl[5],env.low[5]+.001-1e-9)
        target[5]=2
        for _ in range(15):env.step(sim_to_reference(target,env.robot,env.mapping))
        self.assertLessEqual(env.data.ctrl[5],env.high[5]-.001+1e-9)


if __name__=='__main__':unittest.main()
