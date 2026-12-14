from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/calibration'))
from park_approach import check_start,yaw_step


class ParkTests(unittest.TestCase):
    def setUp(self):
        self.q=[1979,2704,2478,2689,2042,2287]
        self.gauge={'open_q6':2286,'contact_raw':[2089,2511,2793,2464,2042,2187]}
        self.start=[78,-113,-4.7]
        self.cube=np.array([69,-68,10])

    def check(self,q):
        check_start(q,self.start,[.05,.01,-.998],self.cube,self.gauge)

    def test_only_supported_park(self):
        self.check(self.q)
        for i,amount in [(0,80),(1,-100),(2,-200),(3,-1300),(4,1),(5,-100)]:
            q=self.q.copy();q[i]+=amount
            with self.assertRaises(ValueError):self.check(q)
        self.cube[1]=-103
        with self.assertRaises(ValueError):self.check(self.q)

    def test_no_lateral_movement_before_clearance(self):
        for height in (-4,12,35,44,86):
            with self.assertRaises(ValueError):yaw_step([76,-100,height],self.cube)

    def test_measured_side_start(self):
        q=[1946,2658,2541,2667,2042,2185]
        self.check(q)
        q[0]=1878
        with self.assertRaises(ValueError):self.check(q)

    def test_two_destinations_require_different_servo_paths(self):
        def run(y):
            p=np.array([76.,-113.,53.])
            for _ in range(22):
                step=yaw_step(p,[69,y,10])
                self.assertLessEqual(abs(step),8)
                if not step:break
                p[1]+=.47*step
            self.assertLessEqual(abs(p[1]-y-3),5)
            return p[1]
        self.assertGreater(run(-54)-run(-77),15)
