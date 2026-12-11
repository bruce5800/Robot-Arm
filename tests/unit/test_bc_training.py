import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
try:
    import torch
    import numpy as np
except ImportError:
    torch = np = None

if torch is not None:
    with patch.object(sys, 'path', [str(ROOT/'scripts/training')]+sys.path):
        spec = importlib.util.spec_from_file_location('bc_trainer_test', ROOT/'scripts/training/train_bc.py')
        train = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(train)


@unittest.skipUnless(torch is not None, '需安装requirements-training.txt运行模型离线测试')
class TrainingTests(unittest.TestCase):
    def config(self, mode='overfit'):
        config = json.loads((ROOT/'configs/bc_training_v1.json').read_text())
        config.update(mode=mode, device='cpu', threads=1, epochs=1, batch_size=2,
                      overfit_steps=2, overfit_samples=4)
        return config

    def fake_dataset(self, root):
        class FakeDataset:
            def __init__(self):
                self.root = root/'dataset'
                self.source = root/'raw'
                self.root.mkdir(exist_ok=True)
                (self.root/'dataset.json').write_text('{}')
                (self.root/'robot_snapshot.json').write_text(json.dumps({'joints': [
                    {'id': i, 'student_zero': 2048, 'student_range': [1000,3000], 'verified': False}
                    for i in range(1, 7)], 'deployment_ready': False}))
                self.stats = {key: {'mean': [0]*6, 'std': [1]*6} for key in ('state','action')}
                self.manifest = {'config': {'horizon_steps': 2, 'image_size_hw': [32,32],
                                           'camera_channels': {'workspace': {}, 'wrist': {}}},
                                 'future_offsets_s': [.05,.1], 'observation_state_role': 'teacher_reference'}

            def __len__(self):
                return 4

            def __getitem__(self, index):
                return {'observation.images.workspace': np.full((3,32,32), index/4, dtype=np.float32),
                        'observation.images.wrist': np.full((3,32,32), (4-index)/4, dtype=np.float32),
                        'observation.reference_state': np.full(6, index/10, dtype=np.float32),
                        'action': np.full((2,6), (index+1)/10, dtype=np.float32),
                        'episode_id': f'fake_{index}.episode', 'grid_index': index}

            def denormalize_action(self, value):
                return np.asarray(value, dtype=np.float32)
        return FakeDataset()

    def test_forward_backward_shapes_and_finite_gradients(self):
        torch.set_num_threads(1)
        model = train.FutureChunkBC(2)
        images = torch.rand(2,3,32,32)
        output = model(images, images, torch.zeros(2,6))
        self.assertEqual(tuple(output.shape), (2,2,6))
        output.square().mean().backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        with self.assertRaises(ValueError):
            model(images, images, torch.zeros(2,5))

    def test_overfit_run_is_train_only_and_smoke_checkpoint_never_deployable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = self.fake_dataset(root)
            with patch.object(train, 'TeacherTrajectoryDataset', return_value=dataset) as factory, patch('builtins.print'):
                result = train.run(self.config(), dataset.root, root/'smoke')
            self.assertTrue(result['smoke_only'])
            self.assertFalse(result['formal_training_performed'])
            self.assertFalse(result['test_split_used'])
            self.assertFalse(result['deployment_ready'])
            self.assertEqual([call.args[1] for call in factory.call_args_list], ['train'])
            checkpoint = torch.load(root/'smoke/overfit_smoke.pt', map_location='cpu', weights_only=True)
            self.assertTrue(checkpoint['smoke_only'])
            self.assertFalse(checkpoint['deployment_ready'])
            with self.assertRaises(ValueError):
                train.run(self.config(), dataset.root, root/'smoke')

    def test_formal_entry_uses_validation_but_never_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = self.fake_dataset(root)
            with patch.object(train, 'TeacherTrajectoryDataset', return_value=dataset) as factory, patch('builtins.print'):
                result = train.run(self.config('train'), dataset.root, root/'formal')
            self.assertEqual([call.args[1] for call in factory.call_args_list], ['train','validation'])
            self.assertFalse(result['test_split_used'])
            self.assertTrue((root/'formal/best.pt').exists())
            best = torch.load(root/'formal/best.pt', map_location='cpu', weights_only=True)
            self.assertFalse(best['smoke_only'])
            self.assertFalse(best['deployment_ready'])

    def test_bad_settings_rejected_before_output_or_training(self):
        config = self.config()
        for key, value in (('batch_size',0),('epochs',0),('learning_rate',float('nan')),('deployment_ready',True)):
            invalid = dict(config)
            invalid[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                train.validate_settings(invalid)


if __name__ == '__main__':
    unittest.main()
