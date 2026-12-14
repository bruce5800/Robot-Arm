import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/simulation'))
from vision_goal import projected_box,fit_cube_xy,CubeTracker
from goal_controller import GoalSensors


class VisualGoalSensorsTests(unittest.TestCase):
    def camera(self):
        return {'position':np.array([.155,0,.3]),'rotation':np.eye(3),'size':(384,512),'fovy':48.}
    def test_calibrated_box_fit_recovers_positions(self):
        camera=self.camera()
        for xy in ([.14,-.015],[.155,0],[.17,.015]):
            estimate,error=fit_cube_xy(projected_box(xy,camera),camera)
            np.testing.assert_allclose(estimate,xy,atol=1e-7)
            self.assertLess(error,1e-5)

    def test_no_red_detection_is_invalid_not_a_ground_truth_fallback(self):
        image=np.zeros((384,512,3),dtype=np.uint8)
        observation={'state':np.zeros(20),'workspace':image,'wrist':image,
                     'ground_truth_object_pose':np.array([999,999,999])}
        sensor=GoalSensors()
        packet=sensor.observe(observation,{c:self.camera() for c in ('workspace','wrist')},
                              np.array([.155,0,.06]),np.diag([-1,1,-1]),0.)
        self.assertFalse(packet['valid'])
        self.assertEqual(packet['state'].shape,(36,));self.assertEqual(packet['visual'].shape,(10,))
        self.assertLess(np.max(np.abs(packet['visual'])),1)

    def test_20mm_cube_uses_actual_size_and_rejects_invalid_scale(self):
        camera=self.camera();xy=[.172,.018]
        box=projected_box(xy,camera,cube_side_m=.020)
        estimate,error=fit_cube_xy(box,camera,cube_side_m=.020)
        np.testing.assert_allclose(estimate,xy,atol=1e-7)
        self.assertLess(error,1e-5)
        _,wrong_error=fit_cube_xy(box,camera,cube_side_m=.025)
        self.assertGreater(wrong_error,1.)
        for value in (0,-.02,float('nan'),float('inf'),.2):
            with self.assertRaises(ValueError):CubeTracker(cube_side_m=value)

    def test_measured_intrinsics_and_distortion_are_used_for_20mm_cube(self):
        camera=self.camera()
        camera.pop('fovy')
        camera.update(camera_matrix=[[580.,0,253.],[0,575.,194.],[0,0,1.]],
                      distortion=[-.2,.05,.001,-.002,0.])
        xy=np.array([.172,-.022])
        box=projected_box(xy,camera,cube_side_m=.02)
        estimated,error=fit_cube_xy(box,camera,cube_side_m=.02)
        np.testing.assert_allclose(estimated,xy,atol=1e-7)
        self.assertLess(error,1e-5)
        camera['position'][2]=-.3
        with self.assertRaises(ValueError):projected_box(xy,camera,cube_side_m=.02)

    def test_20mm_stage_height_is_explicitly_separate_from_25mm_default(self):
        p={'base_xy':np.array([.15,0.])}
        for side in (.020,.025):
            sensor=GoalSensors(cube_side_m=side)
            self.assertEqual(sensor.action(1,[0,0],p)[0][2],side/2)
            self.assertEqual(sensor.action(2,[0,0],p)[0][2],side/2)
            self.assertEqual(sensor.action(3,[0,0],p)[0][2],.060)

    def test_chosen_grasp_xy_is_latched_from_issued_command(self):
        s=GoalSensors();p={'base_xy':np.array([.15,.003])}
        goal,grip=s.action(2,[.001,.001],p);s.commit(2,goal,.05)
        new,grip=s.action(3,[-.006,-.006],{'base_xy':np.array([.20,.02])})
        np.testing.assert_array_equal(new[:2],goal[:2]);self.assertEqual(grip,.10)
        s.commit(0,np.array([.15,0,.055]),.05)
        self.assertIsNone(s.locked_xy);self.assertEqual(s.closed_age,0.)


@unittest.skipUnless(importlib.util.find_spec('mujoco') is not None,'需要MuJoCo')
class GoalExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from grasp_env import GraspEnv
        cls.env=GraspEnv()
    @classmethod
    def tearDownClass(cls):cls.env.close()
    def test_gravity_feedforward_does_not_depend_on_cube_pose(self):
        from goal_controller import execute_goal
        env=self.env;env.reset(7)
        cmd1,_=execute_goal(env,[.15,.003,.055],.55)
        env.ik_data.qpos[6:9]=[.9,.8,.7]
        cmd2,_=execute_goal(env,[.15,.003,.055],.55)
        np.testing.assert_allclose(cmd1,cmd2,atol=1e-10)

    def test_cartesian_waypoint_limits_motion_before_ik(self):
        from goal_controller import execute_goal
        env=self.env;env.reset(8);before=env.anchor.copy()
        execute_goal(env,[.14,.018,.0125],.55)
        actual_ik=env.ik_data.site_xpos[env.site_id]
        self.assertLessEqual(np.linalg.norm(actual_ik-before),.0042)


if __name__=='__main__':unittest.main()
