import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
try:
    import numpy as np
    import torch
except ImportError:
    np = torch = None

if np is not None:
    with patch.object(sys, 'path', [str(ROOT / 'scripts/training')] + sys.path):
        spec = importlib.util.spec_from_file_location('formal_act_test', ROOT / 'scripts/training/train_act.py')
        formal = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(formal)


@unittest.skipUnless(np is not None, '需离线训练依赖')
class ActTrainingTests(unittest.TestCase):
    def config(self):
        return json.loads((ROOT / 'configs/act_training_v1.json').read_text())

    def test_formal_settings_disallow_test_selection_or_smoke_resume(self):
        formal.validate_settings(self.config())
        for key, value in (('epochs', 0), ('batch_size', 0), ('num_workers', 2), ('device', 'cpu'),
                           ('selection_metric', 'test_mae'), ('initialization', 'resume_smoke'),
                           ('deployment_ready', True), ('learning_rate', float('nan'))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                formal.validate_settings(dict(self.config(), **{key: value}))

    def test_each_epoch_permutation_visits_all_rows_once_and_keeps_tail(self):
        a = formal.epoch_indices(19, 1, 1)
        np.testing.assert_array_equal(np.sort(a), np.arange(19))
        np.testing.assert_array_equal(a, formal.epoch_indices(19, 1, 1))
        self.assertFalse(np.array_equal(a, formal.epoch_indices(19, 1, 2)))
        data = list(range(19))
        rows = list(formal.batches(data, a, 8))
        self.assertEqual([len(x) for x in rows], [8, 8, 3])
        self.assertEqual(sorted(x for batch in rows for x in batch), data)

    def test_metrics_include_first_step_hold_low_motion_and_unclipped_bounds(self):
        p = np.ones((3, 16, 6)) * .1
        y = np.zeros_like(p); q = np.zeros((3, 6))
        stats = {'action': {'mean': [0.] * 6, 'std': [1.] * 6}}
        robot = {'joints': [{'student_zero': 2048, 'student_range': [2000, 2100]} for _ in range(6)]}
        m = formal.prediction_metrics(p, y, q, stats, robot)
        self.assertAlmostEqual(m['normalized_l1'], .1)
        self.assertAlmostEqual(m['normalized_mse'], .01)
        self.assertAlmostEqual(m['mae_deg'], .1 * 180 / np.pi)
        self.assertEqual(m['hold_mae_deg'], 0)
        self.assertEqual(m['outside_points_fraction'], 1)
        self.assertEqual(m['low_motion_windows'], 3)
        self.assertFalse(m['outputs_clipped'])
        p[0, 0, 0] = np.nan
        with self.assertRaises(ValueError): formal.prediction_metrics(p, y, q, stats, robot)

    def test_validation_never_passes_target_to_policy_and_checks_every_row(self):
        class Dataset:
            split = 'validation'
            def __len__(self): return 5
            def __getitem__(self, i):
                return {'observation.state': torch.zeros(6), 'action': torch.zeros(16, 6),
                        'action_is_pad': torch.zeros(16, dtype=torch.bool),
                        **{f'observation.images.{c}': torch.zeros(3, 8, 8) for c in ('workspace', 'wrist')}}
        class Policy:
            seen = 0
            def eval(self): pass
            def predict_action_chunk(self, obs):
                if set(obs) != {'observation.state', 'observation.images.workspace', 'observation.images.wrist'}:
                    raise AssertionError('future label leakage')
                self.seen += len(obs['observation.state'])
                return torch.zeros(len(obs['observation.state']), 16, 6)
        stats = {key: {'mean': [0.] * 6, 'std': [1.] * 6} for key in ('action', 'state')}
        robot = {'joints': [{'student_zero': 2048, 'student_range': [1000, 3000]} for _ in range(6)]}
        policy = Policy()
        m, arrays = formal.evaluate(policy, Dataset(), stats, robot, {'device': 'cpu', 'batch_size': 2})
        self.assertEqual(policy.seen, 5); self.assertEqual(m['windows'], 5)
        self.assertEqual(m['normalized_l1'], 0)
        self.assertEqual(arrays[0].shape, (5, 16, 6))
        ds = Dataset(); ds.split = 'test'
        with self.assertRaises(ValueError): formal.evaluate(policy, ds, stats, robot, {'device': 'cpu', 'batch_size': 2})

    def test_atomic_progress_write_has_no_leftover_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'progress.json'
            formal.atomic_json(path, {'epoch': 1}); formal.atomic_json(path, {'epoch': 2})
            self.assertEqual(json.loads(path.read_text())['epoch'], 2)
            self.assertFalse(path.with_suffix('.json.writing').exists())


if __name__ == '__main__':
    unittest.main()
