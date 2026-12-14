from collections import deque
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import Mock,patch
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/calibration'))
import local_tool_gauge_gui as m


class CaptureTests(unittest.TestCase):
    def app(self):
        app=m.App.__new__(m.App);app.error=None;app.lock=threading.Lock()
        app.history=deque({'read_start_ns':1_000_000_000+i*50_000_000,
                           'read_end_ns':1_002_000_000+i*50_000_000,
                           'positions':[2048]*6,'torque':[0]*6} for i in range(10))
        data=cv2.imencode('.jpg',np.zeros((8,8,3),np.uint8))[1].tobytes()
        frames={n:{'arrival_ns':1_460_000_000,'bytes':data} for n in ('workspace','wrist')}
        app.frames={n:dict(f,arrival_ns=0) for n,f in frames.items()}
        app.pair=Mock();app.pair.latest.return_value=frames
        return app,frames

    def test_capture_refreshes_frames_instead_of_rejecting_old_ui_cache(self):
        app,frames=self.app()
        with patch.object(m.time,'monotonic_ns',return_value=1_480_000_000):s=app.sample()
        self.assertIs(app.frames,frames);self.assertEqual(s['positions'],[2048]*6)
        self.assertEqual(app.images['wrist'].shape,(8,8,3))

    def test_actual_stale_and_skewed_camera_inputs_are_rejected(self):
        for timestamp in (1_200_000_000,1_300_000_000):
            app,frames=self.app();frames['wrist']['arrival_ns']=timestamp
            with patch.object(m.time,'monotonic_ns',return_value=1_480_000_000),self.assertRaises(ValueError):app.sample()

    def test_camera_pair_skew_rejected_even_with_individually_fresh_frames(self):
        app,frames=self.app();frames['workspace']['arrival_ns']=1_479_000_000;frames['wrist']['arrival_ns']=1_340_000_000
        with patch.object(m.time,'monotonic_ns',return_value=1_480_000_000),self.assertRaises(ValueError):app.sample()


if __name__=='__main__':unittest.main()
