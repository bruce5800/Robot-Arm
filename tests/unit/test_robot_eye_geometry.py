import importlib.util
from pathlib import Path
import unittest

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('robot_eye_test',ROOT/'scripts/calibration/robot_eye_geometry.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class RobotEyeTests(unittest.TestCase):
    def data(self):
        chain=m.urdf_chain(ROOT/'apps/student_playground/public/URDF/genkiarm.urdf')
        rng=np.random.default_rng(217)
        raw=rng.integers([1500,1300,1300,1300,1600,2100],[2700,2900,2900,2900,2500,2700],size=(30,6))
        A=m.transform(cv2.Rodrigues(np.array([.03,-.02,.25]))[0],[-.03,.10,.01])
        B=m.transform(cv2.Rodrigues(np.array([1.7,.2,-.15]))[0],[.03,-.06,.025])
        offsets=np.array([0.,.06,-.05,.025,0.]);signs=[1,1,1,-1,1]
        observed=np.array([B@np.linalg.inv(m.fk(chain,q,signs,offsets))@np.linalg.inv(A) for q in raw])
        return chain,raw,observed,A,B,offsets,signs

    def test_recover_offsets_hand_eye_and_base_without_scipy(self):
        chain,raw,observed,A,B,offsets,signs=self.data()
        result=m.fit_robot_eye(chain,raw,observed,sign_candidates=[signs])
        self.assertTrue(result['quality_gate_passed'],result['quality_gate_issues'])
        np.testing.assert_allclose(result['urdf_offset_rad_first5'],offsets,atol=.001)
        np.testing.assert_allclose(result['table_from_base'],A,atol=.001)
        np.testing.assert_allclose(result['camera_from_hand'],B,atol=.001)
        self.assertFalse(result['deployment_ready'])

    def test_repeated_poses_and_modulo_crossing_cannot_certify_calibration(self):
        chain,raw,observed,*_=self.data()
        with self.assertRaises(ValueError):m.fit_robot_eye(chain,np.tile(raw[0],(30,1)),observed)
        raw[0,4]=0;raw[1,4]=4095
        with self.assertRaisesRegex(ValueError,'跨零'):m.fit_robot_eye(chain,raw,observed)


if __name__=='__main__':unittest.main()
