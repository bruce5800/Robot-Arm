"""Offline geometry checks; no serial/camera dependencies or robot commands."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
try:
    import numpy as np
    import mujoco
    import torch
except ImportError:
    np = mujoco = None

if np is not None:
    spec = importlib.util.spec_from_file_location(
        'act_direction_sim_test', ROOT/'scripts/simulation/act_direction_sim.py')
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)


@unittest.skipUnless(mujoco is not None, '需.venv-act与requirements-simulation.txt')
class DirectionSimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads((ROOT/'configs/simulation_direction_v1.json').read_text())
        # Minimal synthetic software calibration; no active hardware config read.
        cls.robot = {'joints': [
            {'student_zero': zero, 'student_range': bounds, 'direction': -1, 'scale': .5}
            for zero, bounds in zip([2052,3162,2382,1585,2062,2021],
                                   [[1020,3146],[980,3165],[862,3173],[878,3217],[0,4095],[2012,3206]])]}
        cls.model, cls.joints, _, _ = sim.build_model(ROOT/cls.cfg['urdf'], cls.cfg)

    def test_reference_conversion_preserves_already_applied_teacher_direction(self):
        reference = np.array([[.1,-.2,.3,-.4,.5,.6], [-.1,.2,-.3,.4,-.5,-.6]])
        q = sim.reference_to_sim(reference, self.robot, self.cfg)
        raw = reference/sim.TICK_RAD + [j['student_zero'] for j in self.robot['joints']]
        np.testing.assert_allclose(q, (raw-2048)*sim.TICK_RAD, atol=1e-14)
        np.testing.assert_allclose(sim.sim_to_reference(q, self.robot, self.cfg), reference, atol=1e-14)

    def test_urdf_rpy_uses_fixed_axis_xyz_order(self):
        rpy = [np.pi/2,0,np.pi/2]
        np.testing.assert_allclose(sim.rpy_matrix(rpy)@[0,1,0], [0,0,1], atol=1e-14)
        np.testing.assert_allclose(sim.axis_rotation([0,1,0],np.pi/2)@[0,0,1], [1,0,0], atol=1e-14)

    def test_independent_fk_and_ideal_actuator_probes(self):
        result = sim.mapping_probes(self.model,self.joints,self.robot,self.cfg)
        self.assertTrue(result['passed'])
        self.assertLess(result['max_mujoco_vs_numpy_tcp_error_m'],1e-10)
        for index in (1,2):
            self.assertLess(result['axis_probes'][index]['tcp_proxy_dz_mm_at_plus5deg'],0)
        self.assertGreater(result['axis_probes'][5]['finger_tip_distance_change_mm'],0)

    def test_known_shoulder_sign_rejects_reversed_mapping(self):
        cfg = copy.deepcopy(self.cfg)
        cfg['urdf_sign'][1] = -1
        with self.assertRaisesRegex(ValueError,'肩/肘'):
            sim.mapping_probes(self.model,self.joints,self.robot,cfg)

    def test_policy_sign_comparison_and_stationary_case(self):
        stats = {'action': {'mean':[0]*6,'std':[1]*6}}
        p = np.zeros((2,16,6));y = p.copy();q = np.zeros((2,6))
        y[:, :, 1] = np.deg2rad(3)
        p[0, :, 1] = np.deg2rad(2)
        p[1, :, 1] = np.deg2rad(-2)
        result = sim.policy_statistics(p,y,q,stats,self.robot,self.cfg,self.model)['summary']
        self.assertEqual(result['moving_scalar_events'],2)
        self.assertEqual(result['same_direction_events'],1)
        self.assertEqual(result['opposite_direction_events'],1)
        result = sim.policy_statistics(p,p,np.zeros((2,6)),stats,self.robot,self.cfg,self.model)['summary']
        self.assertEqual(result['opposite_direction_events'],0)
        zero = np.zeros_like(p)
        result = sim.policy_statistics(zero,zero,q,stats,self.robot,self.cfg,self.model)['summary']
        self.assertIsNone(result['agreement_fraction'])
        self.assertTrue(all(item['opposite_fraction'] is None for item in result['horizons']))


if __name__ == '__main__':
    unittest.main()
