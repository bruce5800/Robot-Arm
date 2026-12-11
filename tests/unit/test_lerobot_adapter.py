import importlib.metadata
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
try:
    import numpy as np
    import torch
except ImportError:
    np = torch = None


def load(name, file):
    with patch.object(sys, 'path', [str(ROOT / 'scripts/training')] + sys.path):
        spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts/training' / file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


adapter = load('act_adapter_test', 'lerobot_teacher_adapter.py') if np is not None else None
smoke = load('act_smoke_test', 'test_act_local.py') if np is not None else None
try:
    HAVE_LEROBOT = importlib.metadata.version('lerobot') == '0.7.1'
except importlib.metadata.PackageNotFoundError:
    HAVE_LEROBOT = False


@unittest.skipUnless(np is not None, '需离线数据依赖')
class AdapterTests(unittest.TestCase):
    def sample(self):
        return {'anchor_ns': 1_000_000_000, 'target_times_ns': [1_050_000_000, 1_100_000_000],
                'observation': {'reference_state_rad': [0.] * 6}, 'future_reference_rad': [[.1] * 6, [.2] * 6]}

    def test_targets_are_explicit_not_adjacent_rows(self):
        q, y, times = adapter.explicit_targets(self.sample(), 2, 50_000_000)
        np.testing.assert_array_equal(q, [0.] * 6)
        np.testing.assert_allclose(y[:, 0], [.1, .2])
        self.assertEqual(times.tolist(), [1_050_000_000, 1_100_000_000])
        changed = self.sample(); changed['target_times_ns'][0] += 50_000_000
        with self.assertRaisesRegex(ValueError, '未来目标时间'):
            adapter.explicit_targets(changed, 2, 50_000_000)
        changed = self.sample(); changed['future_reference_rad'][0][0] = float('nan')
        with self.assertRaises(ValueError): adapter.explicit_targets(changed, 2, 50_000_000)

    def test_features_keep_future_chunk_and_exact_nanoseconds(self):
        f = adapter.feature_spec(192, 256, 16)
        self.assertEqual(f[adapter.CHUNK]['shape'], (16, 6))
        self.assertEqual(f[adapter.ANCHOR]['dtype'], 'int64')
        self.assertEqual(f['observation.images.workspace']['shape'], (192, 256, 3))

    def test_smoke_budget_and_deployment_are_bounded(self):
        cfg = json.loads((ROOT / 'configs/act_local_smoke.json').read_text())
        smoke.validate_settings(cfg)
        for key, value in (('steps', 10000), ('batch_size', 64), ('device', 'auto'), ('deployment_ready', True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                smoke.validate_settings(dict(cfg, **{key: value}))

    def test_holdout_test_split_cannot_be_used_by_smoke_adapter(self):
        with self.assertRaisesRegex(ValueError, '禁止加载留测'):
            adapter.ExplicitFutureACTDataset(ROOT / 'does_not_exist', 'test')

    @unittest.skipUnless(torch is not None, '需torch进行离线张量测试')
    def test_train_and_inference_preprocessing_no_future_leakage(self):
        row = {'observation.state': torch.ones(6) * 2,
               'action': torch.ones(2, 6) * 5, 'action_is_pad': torch.zeros(2, dtype=torch.bool),
               **{f'observation.images.{c}': torch.ones(3, 8, 8) * .5 for c in adapter.CAMERAS}}
        stats = {'state': {'mean': [1.] * 6, 'std': [2.] * 6},
                 'action': {'mean': [3.] * 6, 'std': [4.] * 6}}
        train = smoke.prepare_batch([row], stats, 'cpu', targets=True)
        infer = smoke.prepare_batch([row], stats, 'cpu', targets=False)
        self.assertNotIn('action', infer); self.assertNotIn('action_is_pad', infer)
        self.assertEqual(set(infer), {'observation.state', 'observation.images.workspace', 'observation.images.wrist'})
        torch.testing.assert_close(train['observation.state'], torch.ones(1, 6) * .5)
        torch.testing.assert_close(train['action'], torch.ones(1, 2, 6) * .5)
        for key in infer: torch.testing.assert_close(infer[key], train[key])

    @unittest.skipUnless(HAVE_LEROBOT, '原采集环境不安装LeRobot；在.venv-act运行集成测试')
    def test_native_export_preserves_irregular_times_and_chunk_targets(self):
        from tests.unit.test_teacher_dataset import TeacherDatasetTests
        fixture = TeacherDatasetTests()
        prep = load('act_export_fixture', 'prepare_teacher_dataset.py')
        checker = load('act_native_audit_test', 'check_lerobot_adapter.py')
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp); raw = root / 'raw'; raw.mkdir()
            for i in range(10):
                episode = fixture.fixture(raw, i)
                path = episode / 'frames.jsonl'
                source_rows = [json.loads(line) for line in path.read_text().splitlines()]
                for j, row in enumerate(source_rows):
                    for key in ('teacher_read_start_ns', 'teacher_read_end_ns', 'prepared_ns'):
                        row['timing'][key] += j * 5_000_000
                    for image in row['observation']['images'].values():
                        for key in ('arrival_ns', 'read_start_ns', 'encoded_ns'):
                            image[key] += j * 5_000_000
                # Reject an interior source position: adjacent retained rows are
                # NOT consecutive time steps and must not be used as labels.
                source_rows[8]['observation']['state'] = [4095] * 6
                source_rows[8]['teacher_position_raw'] = [4095] * 6
                path.write_text(''.join(json.dumps(row)+'\n' for row in source_rows))
            cfg = fixture.source_config()
            cfg['image_size_hw'] = [32, 32]
            prep.build_dataset(raw, root / 'v3', cfg)
            result = adapter.export(root / 'v3', root / 'native')
            self.assertTrue(result['requires_explicit_chunk_adapter'])
            self.assertTrue(checker.audit(root / 'native', all_images=True)['passed'])
            train = adapter.ExplicitFutureACTDataset(root / 'native')
            self.assertEqual(tuple(train[0]['action'].shape), (2, 6))
            with self.assertRaises(ValueError): adapter.export(root / 'v3', root / 'native')


if __name__ == '__main__':
    unittest.main()
