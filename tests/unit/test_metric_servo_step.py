from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/calibration'))
from supervised_metric_servo import control_step,MetricReference,target_reached


class MetricStepTests(unittest.TestCase):
    def test_local_cube_fallback_rejects_wrong_jaw_and_large_joint_change(self):
        from unittest.mock import Mock
        ref=MetricReference.__new__(MetricReference)
        ref.gauge={'contact_raw':[2000,2500,2700,2568,2042,2187]}
        ref.sample_q=np.array([2000,2500,2700,2568,2042,2286])
        ref.near={'passed':True,'max_cross_validation_error_m':.0015,'anchor_q':ref.sample_q.tolist(),
                  'jaw_range_raw':[2278,2290],'anchor_proxy_m':[.155,.003,.014],
                  'anchor_point_board_m':[.07,-.07,.014],'maximum_delta_m':.010,'anchor_precision':{}}
        ref.cube_ref=Mock();ref.cube_ref.observe.return_value={'proxy_eef_m':np.array([.155,.003,.010]),'box':np.array([200,300,200,350]),'shape_error':.01}
        p,axis,quality=ref.cube_relative(None);np.testing.assert_allclose(p,[.07,-.07,.010])
        self.assertEqual(quality['axis_source'],'encoder_reference_pitch')
        ref.sample_q[5]=2187
        with self.assertRaises(ValueError):ref.cube_relative(None)
        ref.sample_q[5]=2286;ref.sample_q[0]+=50
        with self.assertRaises(ValueError):ref.cube_relative(None)
    def test_coupled_integer_step_escapes_a_single_axis_local_minimum(self):
        J=np.zeros((5,4));J[:4]=[[1.,1.,0.,0.],[.01,-.01,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]
        error=np.array([0.,.02,0.,0.,0.])
        step=control_step(J,error)
        np.testing.assert_array_equal(step,[1,-1,0,0])
        self.assertLess(np.linalg.norm(error-J@step),1e-9)
    def test_contact_completion_remains_tighter_than_intermediate_waypoints(self):
        error=np.array([1.6,0.,1.8,.12*14,0.])
        self.assertTrue(target_reached(error,18));self.assertFalse(target_reached(error,10))
        self.assertFalse(target_reached(np.array([2.1,0.,0.,0.,0.]),10))
    def test_pitch_constraint_uses_actual_shoulder_elbow_wrist_feedback(self):
        feature=np.array([70.,-65.,35.,0.,0.]);q=[2050,2500,2700,2568,2042,2286]
        output=MetricReference.augment(feature,q)
        np.testing.assert_allclose(output,[70.,-65.,35.,.12*7768,0.])
        np.testing.assert_array_equal(feature,[70.,-65.,35.,0.,0.])
    def test_small_independent_axis_is_not_starved_by_large_other_correction(self):
        J=np.zeros((5,4));J[:4]=np.diag([1.,.1,.1,.1])
        error=np.array([1.,10.,0.,0.,0.]);step=control_step(J,error)
        self.assertEqual(step[0],1)
        self.assertLess(np.linalg.norm(error-J@step),np.linalg.norm(error))
        self.assertLessEqual(np.max(abs(step)),2)

    def test_bounded_coupled_controller_converges_without_unbounded_steps(self):
        rng=np.random.default_rng(25);J=rng.normal(size=(5,4))*.3
        error=J@np.array([40.,-35.,20.,12.])
        for _ in range(200):
            if np.linalg.norm(error)<.4:break
            step=control_step(J,error);before=np.linalg.norm(error);error-=J@step
            self.assertLess(np.linalg.norm(error),before);self.assertLessEqual(np.max(abs(step)),2)
        self.assertLess(np.linalg.norm(error),.4)


if __name__=='__main__':unittest.main()
