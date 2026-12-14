import importlib.util
from pathlib import Path
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('grasp_camera_calibration_test', ROOT / 'scripts/calibration/calibrate_grasp_cameras.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class CalibrationTests(unittest.TestCase):
    def test_distortion_inverse_gate_rejects_folded_model_even_with_good_training_rms(self):
        K=np.array([[516.12,0,396.43],[0,665.63,232.67],[0,0,1.]])
        bad=[.0788,.0525,-.0115,.0539,-.2933]
        self.assertFalse(m.distortion_quality(K,bad,(640,480))['passed'])
        self.assertTrue(m.distortion_quality(K,np.zeros(5),(640,480))['passed'])
    def test_generated_board_detects_all_corners_and_scales_in_metres(self):
        image = m.board().generateImage((1600, 1400), marginSize=0, borderBits=1)
        image = cv2.copyMakeBorder(image, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
        obj, uv = m.detect(image, 20.)
        self.assertEqual(len(obj), 42)
        self.assertAlmostEqual(float(np.max(obj[:, 0])), .14, places=6)
        self.assertAlmostEqual(float(np.max(obj[:, 1])), .12, places=6)
        smaller, smaller_uv = m.detect(image, 19.)
        np.testing.assert_allclose(smaller, obj*.95, atol=1e-8)
        np.testing.assert_array_equal(smaller_uv, uv)

    def views(self, diverse):
        K = np.array([[700., 0, 320.], [0, 705., 240.], [0, 0, 1.]])
        obj = m.board().getChessboardCorners()
        rng = np.random.default_rng(42)
        result = []
        for i in range(25):
            r = rng.uniform(-.6, .6, 3) if diverse else np.zeros(3)
            t = np.array([rng.uniform(-.13,.02), rng.uniform(-.12,.02), rng.uniform(.33,.6)]) if diverse else np.array([-.08,-.07,.4])
            uv = cv2.projectPoints(obj, r, t, K, np.zeros(5))[0].reshape(-1, 2)
            result.append((obj, uv))
        return result, K

    def test_intrinsics_recover_known_camera_using_reserved_views(self):
        views, K = self.views(True)
        report = m.fit_intrinsics(views, (640,480))
        self.assertTrue(report['quality_gate_passed'], report['quality_gate_issues'])
        self.assertEqual(report['train_views'], 20)
        self.assertEqual(report['heldout_views'], 5)
        np.testing.assert_allclose(report['camera_matrix'], K, atol=.01)
        self.assertFalse(report['deployment_ready'])
        self.assertFalse(report['physical_camera_to_base_verified'])

    def test_repeated_stationary_views_cannot_pass_calibration(self):
        views, _ = self.views(False)
        report = m.fit_intrinsics(views, (640,480))
        self.assertFalse(report['quality_gate_passed'])
        self.assertGreaterEqual(len(report['quality_gate_issues']), 2)

    def test_blank_or_insufficient_frames_are_rejected(self):
        self.assertIsNone(m.detect(np.zeros((480,640), np.uint8),20.))
        with self.assertRaises(ValueError):m.fit_intrinsics([], (640,480))
        for invalid in (float('nan'),0.,-20.):
            with self.assertRaises(ValueError):m.board(invalid)

    def test_table_pose_recovers_board_frame_without_claiming_robot_base(self):
        K=np.array([[650.,0,320.],[0,700.,240.],[0,0,1.]])
        obj=np.array([[0,0,0],[.16,0,0],[.16,.14,0],[0,.14,0]],np.float32)
        rvec=np.array([.18,-.08,.12]);tvec=np.array([-.075,-.065,.38])
        uv=cv2.projectPoints(obj,rvec,tvec,K,np.zeros(5))[0].reshape(4,2)
        raw=m.board().generateImage((1600,1400),marginSize=0,borderBits=1)
        H=cv2.getPerspectiveTransform(np.array([[0,0],[1599,0],[1599,1399],[0,1399]],np.float32),uv)
        image=cv2.warpPerspective(raw,H,(640,480),borderValue=255)
        intrinsics={'quality_gate_passed':True,'image_size_wh':[640,480],
                    'camera_matrix':K.tolist(),'distortion':[0.]*5}
        result=m.table_pose(image,intrinsics,20.)
        T=np.asarray(result['camera_from_table'])
        np.testing.assert_allclose(T[:3,3],tvec,atol=.001)
        np.testing.assert_allclose(T[:3,:3],cv2.Rodrigues(rvec)[0]@np.diag([1,-1,-1]),atol=.015)
        self.assertGreater(result['table_from_camera'][2][3],0)
        self.assertFalse(result['deployment_ready'])
        self.assertFalse(result['physical_camera_to_base_verified'])


if __name__ == '__main__':
    unittest.main()
