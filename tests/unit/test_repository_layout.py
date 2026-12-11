import importlib.util
import json
import runpy
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class RepositoryLayoutTests(unittest.TestCase):
    def test_offline_check(self):
        spec = importlib.util.spec_from_file_location('repo_check', ROOT / 'scripts/check_repo.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.main(), 0)

    def test_example_configuration_refuses_motion(self):
        spec = importlib.util.spec_from_file_location('follow_layout', ROOT / 'scripts/teleop/six_axis_follow.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        example = json.loads((ROOT / 'configs/robot.example.json').read_text())
        with self.assertRaises(RuntimeError):
            module.validate(example, True)
        self.assertEqual(module.PROJECT_ROOT, ROOT)

    def test_archived_scripts_cannot_be_imported(self):
        # run_name is deliberately not __main__: guard must fire before serial imports/writes.
        paths = list((ROOT / 'archive/hardware_experiments').rglob('*.py'))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path.name):
                with self.assertRaises(SystemExit):
                    runpy.run_path(str(path), run_name='archived_hardware_import_test')

    def test_old_directories_not_retained(self):
        for name in ('资料', 'teacher_playground', 'student_playground'):
            self.assertFalse((ROOT / name).exists())
