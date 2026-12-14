import sys
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/calibration'))
from manual_robot_eye_gui import stable_sample,check_fixed_board
import numpy as np


class PoseSamplingTests(unittest.TestCase):
    def history(self):
        return [{'read_start_ns':1_000_000_000+i*50_000_000,
                 'read_end_ns':1_002_000_000+i*50_000_000,
                 'positions':[2048]*6,'torque':[0]*6} for i in range(10)]

    def test_stable_unpowered_pose_has_fresh_record(self):
        h=self.history()
        self.assertIs(stable_sample(h,1_480_000_000),h[-1])

    def test_motion_torque_bad_positions_and_stale_input_rejected(self):
        for kind in ('movement','torque','invalid','stale'):
            h=self.history();now=1_480_000_000
            if kind=='movement':h[-1]['positions'][2]+=5
            if kind=='torque':h[-1]['torque'][3]=1
            if kind=='invalid':h[-1]['positions'][0]=-1
            if kind=='stale':now+=300_000_000
            with self.subTest(kind=kind),self.assertRaises(ValueError):stable_sample(h,now)

    def test_fixed_board_check_uses_shared_pixels_when_arm_occludes_corners(self):
        reference={(i,0):np.array([i*20.,150.]) for i in range(20)}
        current={k:v+np.array([.2,-.2]) for k,v in list(reference.items())[5:15]}
        self.assertEqual(check_fixed_board(reference,current)['common_corners'],10)
        with self.assertRaises(ValueError):check_fixed_board(reference,{k:v+[5,0] for k,v in current.items()})


if __name__=='__main__':unittest.main()
