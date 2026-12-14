import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/calibration'))
import local_visual_geometry as m
from audit_local_gauge import fixed_reference_check
from calibrate_grasp_cameras import board
from vision_goal import projected_box


def gauge():
    return {'local_markers':{str(i):{'point_camera_m':[0,0,.1],
            'approach_axis_camera':[0,0,1]} for i in (1,2,3)}}


class GaugeTests(unittest.TestCase):
    def test_three_encoded_markers_can_supply_disjoint_observable_corner_groups(self):
        K=np.array([[500.,0,320],[0,650.,240],[0,0,1.]])
        intr={'camera_matrix':K,'distortion':[0]*5,'image_size_wh':[640,480]}
        b=board();selected=[8,12,16]
        mc=[cv2.projectPoints(b.getObjPoints()[i],np.array([.1,-.1,.2]),np.array([-.05,-.06,.08]),K,None)[0].reshape(1,4,2) for i in selected]
        ch=type('C',(),{'detectBoard':lambda self,image:(None,None,None,None)})()
        ar=type('A',(),{'detectMarkers':lambda self,image:(mc,np.array(selected).reshape(-1,1),[])})()
        with patch.object(cv2.aruco,'CharucoDetector',return_value=ch),patch.object(cv2.aruco,'ArucoDetector',return_value=ar):
            result=m.charuco_pose_groups(None,intr)
        self.assertEqual(result['full']['method'],'aruco_encoded_corners')
        self.assertLess(result['full']['rms_px'],.01)

    def test_occluded_corner_outliers_are_bounded_and_recorded(self):
        K=np.array([[400.,0,320],[0,400.,240],[0,0,1.]])
        intr={'camera_matrix':K,'distortion':[0]*5,'image_size_wh':[640,480]}
        b=board();ids=np.array([0,1,2,3,7,8,9,10,14,15,16,17,21,22,23,24],dtype=np.int32).reshape(-1,1)
        obj=b.getChessboardCorners()[ids.ravel()]
        uv=cv2.projectPoints(obj,np.array([.1,-.15,.2]),np.array([-.05,-.05,.10]),K,None)[0]
        uv[0]+=[8.,-7.]
        detector=type('D',(),{'detectBoard':lambda self,image:(uv,ids,None,None)})()
        with patch.object(cv2.aruco,'CharucoDetector',return_value=detector):poses=m.charuco_pose_groups(None,intr)
        self.assertEqual(poses['full']['detected_corners'],16)
        self.assertIn(0,poses['full']['rejected_corner_ids'])
        self.assertLess(poses['full']['rms_px'],.01)
        uv[1:8]+=[[[12.,-11.]]]
        with patch.object(cv2.aruco,'CharucoDetector',return_value=detector),self.assertRaises(ValueError):m.charuco_pose_groups(None,intr)

    def test_planar_pose_falls_back_when_ippe_has_no_solution(self):
        K=np.array([[400.,0,320],[0,400.,240],[0,0,1.]])
        intr={'camera_matrix':K,'distortion':[0]*5,'image_size_wh':[640,480]}
        obj=np.array([[0,0,0],[.02,0,0],[0,.02,0],[.02,.02,0],[.04,.02,0],[.02,.04,0]])
        uv=cv2.projectPoints(obj,np.zeros(3),np.array([0,0,.1]),K,None)[0].reshape(-1,2)
        original=cv2.solvePnPGeneric
        def solve(*a,**kw):
            if kw['flags']==cv2.SOLVEPNP_IPPE:return 0,(),(),None
            return original(*a,**kw)
        with patch.object(cv2,'solvePnPGeneric',side_effect=solve):p=m.planar_pose(obj,uv,intr)
        self.assertLess(p['rms_px'],1e-5)
        np.testing.assert_allclose(p['board_from_camera'][:3,3],[0,0,.1],atol=1e-6)

    def test_collinear_corners_rejected(self):
        obj=np.array([[i*.02,0,0] for i in range(6)])
        with self.assertRaises(ValueError):m.planar_pose(obj,np.zeros((6,2)),{})

    def test_cube_detection_ignores_larger_red_distractor_outside_board(self):
        K=np.array([[400.,0,320],[0,400.,240],[0,0,1.]])
        intr={'camera_matrix':K,'distortion':[0]*5,'image_size_wh':[640,480]}
        T=np.eye(4);T[:3,:3]=np.diag([1.,-1.,-1.]);T[:3,3]=[-.08,-.07,.3]
        pose={'camera_from_board':T,'board_from_camera':np.linalg.inv(T)}
        geom=m.camera_geometry(pose,intr);box=projected_box([.08,-.07],geom,cube_side_m=.02)
        image=np.zeros((480,640,3),np.uint8)
        cv2.rectangle(image,(0,0),(100,100),(0,0,255),-1)
        cv2.rectangle(image,(round(box[0]),round(box[2])),(round(box[1]),round(box[3])),(0,0,255),-1)
        result=m.cube_measurement(image,pose,intr)
        np.testing.assert_allclose(result['center_board_m'],[.08,-.07,.01],atol=.001)

    def test_rigid_reference_accepts_consistency_but_rejects_hidden_tag_specific_tool_offsets(self):
        g=gauge();self.assertTrue(m.require_consistent_gauge(g)['passed'])
        g['local_markers']['1']['point_camera_m'][2]+=.015
        self.assertFalse(m.gauge_consistency(g)['passed'])
        with self.assertRaises(ValueError):m.require_consistent_gauge(g)

    def test_direction_conflict_and_single_tag_rejected(self):
        g=gauge();g['local_markers']['1']['approach_axis_camera']=[.1,0,float(np.sqrt(.99))]
        self.assertFalse(m.gauge_consistency(g)['passed'])
        with self.assertRaises(ValueError):m.gauge_consistency({'local_markers':{'1':g['local_markers']['1']}})

    def test_runtime_uses_one_rigid_tool_and_requires_two_visible_markers(self):
        T=np.eye(4);T[:3,3]=[.1,-.1,.2]
        observations={k:{'board_from_camera':T,'rms_px':.1} for k in ('1','2')}
        with patch.object(m,'marker_poses',return_value=observations):
            xyz,axis,meta=m.local_tool_measurement(None,None,gauge())
        np.testing.assert_allclose(xyz,[.1,-.1,.3]);self.assertEqual(len(meta['marker_ids']),2)
        with patch.object(m,'marker_poses',return_value={'1':observations['1']}),self.assertRaises(ValueError):
            m.local_tool_measurement(None,None,gauge())

    def test_fixed_external_reference_detects_motion_without_refitting_it_away(self):
        K=np.array([[400.,0,320],[0,400.,240],[0,0,1.]])
        intr={'camera_matrix':K,'distortion':[0]*5}
        T=np.eye(4);T[:3,:3]=np.diag([1.,-1.,-1.]);T[:3,3]=[0,0,.4]
        obj=board().getObjPoints()[:2]
        corners=[cv2.projectPoints(p,np.zeros(3),np.array([0,0,.4]),K,None)[0].reshape(1,4,2) for p in obj]
        ids=board().getIds()[:2]
        detector=type('Detector',(),{'detectMarkers':lambda self,image:(corners,ids,[])})()
        with patch.object(cv2.aruco,'ArucoDetector',return_value=detector):
            self.assertTrue(fixed_reference_check(None,intr,T)['passed'])
            moved=T.copy();moved[0,3]+=.01
            self.assertFalse(fixed_reference_check(None,intr,moved)['passed'])


if __name__=='__main__':unittest.main()
