import importlib.util
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('gui_modes_test',ROOT/'scripts/collection/teacher_gui.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class ModeLabelTests(unittest.TestCase):
    def test_human_labels_map_to_backend_codes(self):
        self.assertEqual(m.mode_code('真实采集（教师只读＋双相机）'),'hardware')
        self.assertEqual(m.mode_code('模拟测试（不连接摄像头）'),'simulate')
        self.assertEqual(m.mode_code('hardware'),'hardware')
        with self.assertRaises(ValueError):m.mode_code('unknown')

    def test_simulation_explicitly_disclaims_camera_and_training(self):
        hint=m.source_hint('simulate')
        self.assertIn('非真实摄像头',hint)
        self.assertIn('不用于真实示教训练',hint)
        self.assertIn('教师端只读',m.source_hint('hardware'))

    def test_preview_fits_portrait_landscape_and_small_windows(self):
        for source in ((640,480),(1920,1080),(480,640)):
            for bounds in ((400,180),(320,240),(1,1),(600,500)):
                with self.subTest(source=source,bounds=bounds):
                    w,h=m.fit_preview_size(*source,*bounds)
                    self.assertLessEqual(w,bounds[0]);self.assertLessEqual(h,bounds[1])
                    self.assertGreaterEqual(w,1);self.assertGreaterEqual(h,1)
                    self.assertLess(abs(w/source[0]-h/source[1]),1/min(source))

    def test_preview_invalid_dimensions_rejected(self):
        with self.assertRaises(ValueError):m.fit_preview_size(640,480,0,200)

if __name__=='__main__':unittest.main()
