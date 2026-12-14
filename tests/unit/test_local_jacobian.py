import sys
from pathlib import Path
import unittest
from unittest.mock import Mock,patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/calibration'))
from measure_local_jacobian import estimate
from local_servo_runtime import erase_empty_probe_cycles,Runtime


class JacobianTests(unittest.TestCase):
    def test_visual_sampling_waits_for_stable_recent_window_instead_of_failing_first_window(self):
        rt=Runtime.__new__(Runtime)
        values=[]
        for i in range(15):
            q=2000+i if i<8 else 2010
            values.append({'sample':{'positions':[q,2048,2048,2048,2048,2048]},
                           'frame_times':{'wrist':i},'point_board_m':[.07,-.07,.02],'axis_board':[0,0,-1]})
        rt.tick=Mock(side_effect=values);rt.bus=Mock()
        result=rt.measure('test')
        self.assertEqual(result['q'][0],2010);self.assertGreater(rt.tick.call_count,7)
        rt.tick=Mock(side_effect=ValueError('hardware feedback fault'))
        with self.assertRaisesRegex(ValueError,'hardware feedback fault'):rt.measure('test')
    def test_erasing_empty_cycles_keeps_only_previously_traversed_edges(self):
        path=[[0,0],[1,0],[2,0],[1,0],[1,1],[1,2],[1,1],[0,1]]
        result=erase_empty_probe_cycles(path)
        self.assertEqual(result[0],path[0]);self.assertEqual(result[-1],path[-1])
        edges={(tuple(a),tuple(b)) for a,b in zip(path,path[1:])}
        self.assertTrue(all((tuple(a),tuple(b)) in edges for a,b in zip(result,result[1:])))

    def test_recovers_cross_coupled_mapping_from_actual_encoder_changes(self):
        rng=np.random.default_rng(54)
        J=np.array([[.0003,0,.0001,0],[0,.0002,0,.0001],[0,.0002,.0003,.0001],[0,.00012,.00012,.00012],[.0001,0,0,.0001]])
        q=np.vstack([np.zeros(4),rng.uniform(-15,15,(20,4))])+2000
        f=(q-q[0])@J.T+np.array([.07,-.07,.03,.01,.0]);f+=rng.normal(0,1e-5,f.shape)
        fitted,quality=estimate(q,f)
        self.assertTrue(quality['passed'],quality)
        np.testing.assert_allclose(fitted,J,atol=5e-6)
    def test_degenerate_motion_does_not_produce_usable_controller(self):
        with self.assertRaises(ValueError):estimate(np.ones((10,4)),np.ones((10,5)))


if __name__=='__main__':unittest.main()
