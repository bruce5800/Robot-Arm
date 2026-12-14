import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'scripts/calibration'))
from supervised_image_client import SessionClient
from run_supervised_visual_grasp import check_final_contact, fresh_near_reference, loaded_edge
from local_visual_geometry import planar_pose
from real_cube_perception import visible_in_volume


class SupervisedGraspTests(unittest.TestCase):
    @patch('run_supervised_visual_grasp.time.sleep')
    def test_loaded_edge_requires_margin_and_follows_one_tick(self,sleep):
        from unittest.mock import Mock
        c=Mock()
        q=[2067,2611,2529,2642,2042,2166]
        jaw={'actual_q6':2178,'goal_q6':2166}
        s={'goals':q,'sample':{'positions':[2067,2624,2533,2642,2042,2178],'voltage':[6.7]*6}}
        c.state.return_value=s
        c.move.side_effect=lambda goal:s.update(goals=goal)
        loaded_edge(c,[2068,2609,2527,2642,2042],jaw)
        self.assertEqual([a.args[0] for a in c.move.call_args_list],
            [[2068,2610,2528,2642,2042,2166],[2068,2609,2527,2642,2042,2166]])
        for v,shoulder in [(6.4,2624),(6.5,2624),(6.7,2626)]:
            s['sample']['voltage'][5]=v
            s['sample']['positions'][1]=shoulder
            with patch('run_supervised_visual_grasp.time.monotonic',side_effect=[0,2]):
                with self.assertRaises(ValueError):loaded_edge(c,[2068,2608,2527,2642,2042],jaw)
        self.assertEqual(c.move.call_count,2)

    def test_child_commands_are_preserved(self):
        with TemporaryDirectory() as root:
            folder = Path(root)/'commands'
            folder.mkdir()
            c = SessionClient(root)
            (folder/'000003.json').write_text('previous')
            c.state = lambda: {'last_command': {'name':'000003.json'},'sample':{'read_end_ns':0}}
            (Path(root)/'last_command.json').write_text(json.dumps({'name':'000004.json','accepted':True}))
            c.move([2048]*6)
            self.assertEqual((folder/'000003.json').read_text(), 'previous')
            self.assertTrue((folder/'000004.json').exists())
            (folder/'000005.json').write_text('occupied')
            with self.assertRaises(ValueError):c.move([2048]*6)
            self.assertEqual((folder/'000005.json').read_text(),'occupied')

    def test_final_measurement_must_still_be_in_band(self):
        target = [66,-68,10,932.16,0]
        stage = {'target':target, 'passed':True,
                 'final':{'feature':target.copy(), 'quality':{'axis':[0.,0.,-1.]}}}
        check_final_contact(stage)
        stage['final']['feature'][2] = 12
        with self.assertRaises(ValueError):check_final_contact(stage)

    def test_near_calibration_rereads_each_distinct_height_and_checks_residual(self):
        stages = {h:{'target':[66,-68,h], 'passed':True, 'final':{
            'feature':[66,-68,h], 'q':[2070,2600,2490,2690,2042,2285],
            'quality':{'conditional_precision':{'passed':True,'position95_m':.001,'axis95_deg':3.}},
            'state':{'frame_paths':{'wrist':str(h)}}}} for h in (25,18,14)}
        with patch('run_supervised_visual_grasp.ImageReference') as mock, patch('cv2.imread') as read:
            for dz in (0,.003):
                mock.return_value.observe.side_effect = [
                    {'proxy_eef_m':np.array([.16,.003,h*.001+(dz if h==18 else 0)])} for h in (25,18,14)]
                if dz:
                    with self.assertRaises(ValueError):fresh_near_reference({'open_q6':2286},stages)
                else:
                    self.assertTrue(fresh_near_reference({'open_q6':2286},stages)['passed'])
                    self.assertEqual([call.args[0] for call in read.call_args_list],['25','18','14'])

    def test_strided_views_from_tracking_are_valid_pnp_inputs(self):
        import cv2
        obj = np.array([[x*.02,y*.02,0.] for x in range(5) for y in range(5)])
        K = np.array([[500.,0.,320.],[0.,650.,240.],[0.,0.,1.]])
        uv = cv2.projectPoints(obj,np.array([.1,-.1,.2]),np.array([-.05,-.06,.22]),K,None)[0].reshape(-1,2)
        for i in (0,1):
            pose = planar_pose(obj[i::2],uv[i::2],{'camera_matrix':K,'distortion':[0.]*5})
            self.assertLess(pose['rms_px'],.01)

    def test_dark_warm_print_is_not_merged_with_cube(self):
        image = np.zeros((480,640,3),np.uint8)
        image[180:260,260:360] = [43,43,68]
        image[200:240,300:330] = [55,55,165]
        pose = np.eye(4);pose[:3,3] = [-.08,.07,.4]
        k = {'camera_matrix':[[500.,0.,320.],[0.,650.,240.],[0.,0.,1.]],'distortion':[0.]*5}
        box,area = visible_in_volume(image,{'camera_from_board':pose},k)
        self.assertEqual(area,1200)
        np.testing.assert_allclose(box,[299.5,329.5,199.5,239.5])


if __name__=='__main__':unittest.main()
