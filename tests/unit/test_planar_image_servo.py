from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/calibration'))
from planar_image_servo import fit_features,project,estimate_jacobian,bounded_step


class PlanarServoTests(unittest.TestCase):
    def setUp(self):
        self.obj=np.array([[x,y] for x in np.linspace(0,.16,6) for y in np.linspace(0,.14,5)])
        self.H=np.array([[2500.,100.,90.],[40.,2400.,50.],[.2,.3,1.]])
        self.points=np.array([[.06,.06],[.08,.06],[.08,.08],[.06,.08]])
        self.K=np.array([[500.,0,320.],[0,500.,240.],[0,0,1.]])

    def test_recovers_virtual_features_despite_wrong_corner_correspondences(self):
        uv=project(self.H,self.obj);uv[:4]+=np.array([40.,-60.])
        f,q=fit_features(self.obj,uv,self.points,self.K,np.zeros(5))
        np.testing.assert_allclose(f,project(self.H,self.points).reshape(-1),atol=.02)
        self.assertEqual(q['inliers'],len(self.obj)-4)

    def test_rejects_unobserved_extrapolation_and_collinear_points(self):
        small=self.obj[:6]*.1
        with self.assertRaises(ValueError):fit_features(small,project(self.H,small),self.points,self.K,np.zeros(5))
        small=self.obj*.1
        with self.assertRaises(ValueError):fit_features(small,project(self.H,small),self.points,self.K,np.zeros(5))

    def test_empirical_response_and_bounded_commands_converge_on_independent_target(self):
        rng=np.random.default_rng(8);J=rng.normal(size=(8,4))*.5
        q=np.r_[np.zeros((1,4)),np.eye(4)*12,-np.eye(4)*12]
        fit,quality=estimate_jacobian(q,q@J.T)
        self.assertTrue(quality['passed']);np.testing.assert_allclose(fit,J,atol=1e-9)
        actual=np.zeros(8);target=J@np.array([21.,-15.,7.,9.])
        for _ in range(40):
            if np.max(abs(target-actual))<2.5:break
            step,pred=bounded_step(fit,actual,target)
            self.assertLessEqual(np.max(abs(step)),2)
            self.assertLess(pred['predicted_error_after_px'],pred['predicted_error_before_px'])
            actual+=J@step
        self.assertLess(np.max(abs(target-actual)),2.5)

    def test_rank_deficiency_and_nonfinite_commands_rejected(self):
        with self.assertRaises(ValueError):estimate_jacobian(np.zeros((9,4)),np.zeros((9,8)))
        with self.assertRaises(ValueError):bounded_step(np.ones((8,4)),np.zeros(8),np.ones(8))
        with self.assertRaises(ValueError):bounded_step(np.full((8,4),np.nan),np.zeros(8),np.ones(8))


if __name__=='__main__':unittest.main()
