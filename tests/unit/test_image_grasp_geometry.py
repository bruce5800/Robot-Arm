from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/calibration'))
from image_grasp_geometry import fit_center,projected_bbox,visible_cube_box


class ImageGeometryTests(unittest.TestCase):
    def test_pink_face_under_wrist_leds_is_still_detected(self):
        im=np.zeros((480,640,3),np.uint8);cv2.rectangle(im,(250,200),(350,340),(145,125,230),-1)
        box,area=visible_cube_box(im)
        self.assertGreater(area,10000);self.assertAlmostEqual(box[0],249.5)
    def test_recovers_camera_relative_known_cube_at_various_offsets_and_depths(self):
        k={'camera_matrix':[[510.,0,320.],[0,680.,240.],[0,0,1.]],'distortion':[.02,-.01,0,0,0]}
        R=cv2.Rodrigues(np.array([.1,-.1,.05]))[0]
        for z in (.08,.12,.18):
            p=np.array([.005,-.008,z]);box=projected_bbox(p,R,k);found,error=fit_center(box,R,k)
            np.testing.assert_allclose(found,p,atol=1e-5);self.assertLess(error,.01)
    def test_partial_or_tiny_red_components_are_not_treated_as_valid_cube(self):
        im=np.zeros((480,640,3),np.uint8);cv2.rectangle(im,(0,100),(50,150),(0,0,255),-1)
        with self.assertRaises(ValueError):visible_cube_box(im)
        im[:]=0;cv2.rectangle(im,(100,100),(104,104),(0,0,255),-1)
        with self.assertRaises(ValueError):visible_cube_box(im)


if __name__=='__main__':unittest.main()
