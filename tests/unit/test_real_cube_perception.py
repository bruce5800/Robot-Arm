from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/calibration'))
from real_cube_perception import bbox,fit_on_plane,attachment_consistent


class CubePerceptionTests(unittest.TestCase):
    def test_rotated_cube_on_plane_center_is_recovered(self):
        K=np.array([[520.,0,320.],[0,680.,240.],[0,0,1.]])
        T=np.eye(4);T[:3,:3]=cv2.Rodrigues(np.array([2.6,.1,.1]))[0];T[:3,3]=[-.08,.08,.45]
        D=np.zeros(5)
        for yaw in [-.6,-.2,0.,.3,.65]:
            center=np.array([.075,-.065,.01]);box=bbox(T,K,D,center,yaw)
            found,q=fit_on_plane(box,T,K,D)
            np.testing.assert_allclose(found,center,atol=.002)
            self.assertLess(q['rms_px'],.2)

    def test_table_cube_shrinking_in_wrist_view_is_not_counted_as_attached(self):
        reference=np.array([200.,340.,200.,380.])
        self.assertTrue(attachment_consistent(reference,20000,reference+2.,19800))
        shrunken=(reference-np.array([270.,270.,290.,290.]))*.67+np.array([270.,270.,290.,290.])
        self.assertFalse(attachment_consistent(reference,20000,shrunken,9000))


if __name__=='__main__':unittest.main()
