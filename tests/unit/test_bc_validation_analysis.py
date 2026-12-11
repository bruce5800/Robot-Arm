import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
try:
    import numpy as np
    import torch
except ImportError:
    torch = np = None
if torch is not None:
    with patch.object(sys, 'path', [str(ROOT/'scripts/training')]+sys.path):
        spec = importlib.util.spec_from_file_location('bc_validation_analysis_test', ROOT/'scripts/training/analyze_bc_validation.py')
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)


@unittest.skipUnless(torch is not None, '需要离线训练依赖')
class ValidationAnalysisTests(unittest.TestCase):
    def test_metrics_and_zero_baseline(self):
        target = np.ones((2,2,6))*np.pi/180
        result = m.summarize(target, target, np.zeros((2,6)))
        self.assertAlmostEqual(result['mae_deg'], 0)
        self.assertAlmostEqual(result['hold_baseline_mae_deg'], 1)
        self.assertEqual(result['improvement_vs_hold_percent'], 100)
        zero = np.zeros((2,2,6))
        self.assertIsNone(m.summarize(zero, zero, np.zeros((2,6)))['improvement_vs_hold_percent'])
        target[0,0,0] = np.nan
        with self.assertRaises(ValueError):
            m.summarize(zero, target, np.zeros((2,6)))

    def test_svg_escapes_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'plot.svg'
            m.line_chart(path, [('<&',[(1,-.2),(2,.2)],'#123456')], title='A < B & C', xlabel='x', ylabel='y')
            self.assertEqual(ET.parse(path).getroot().tag, '{http://www.w3.org/2000/svg}svg')
            line=ET.parse(path).getroot().find('{http://www.w3.org/2000/svg}g/{http://www.w3.org/2000/svg}polyline')
            self.assertTrue(all(50<=float(point.split(',')[1])<=285 for point in line.attrib['points'].split()))

    def test_timing_repeated_inputs_are_reported_without_changing_labels(self):
        rows = [{'episode_id':'same.episode','source_frame_index':0,'state_read_end_ns':1_000_000_000,
                 'anchor_ns':1_000_000_000+i*50_000_000,'future_reference_rad':[[i*np.pi/180]*6]} for i in range(2)]
        result=m.timing_diagnostics(rows)
        self.assertEqual(result['extra_grid_anchors_reusing_same_input'],1)
        self.assertAlmostEqual(result['repeated_first_target_pair_mean_difference_deg'],1)
        self.assertFalse(result['input_state_age_is_a_model_feature'])
        self.assertEqual(rows[0]['future_reference_rad'],[[0]*6])
        rows[1]['source_frame_index'] = 1
        for i, row in enumerate(rows):
            row['anchor_index'] = i
        actual = m.timing_diagnostics(rows)
        self.assertEqual(actual['extra_grid_anchors_reusing_same_input'], 0)
        self.assertIn('Actual source-prepared', actual['note'])

    def test_completed_run_analysis_freezes_model_and_never_opens_test(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_root = root/'dataset'
            dataset_root.mkdir()
            (dataset_root/'dataset.json').write_text('{}')
            digest = hashlib.sha256(b'{}').hexdigest()
            run = root/'run'
            run.mkdir()
            stats = {key:{'mean':[0]*6,'std':[1]*6} for key in ('state','action')}
            class FakeDataset:
                def __init__(self, split):
                    self.stats = stats
                    self.samples = [{'episode_id':f'{split}_{i}.episode','grid_index':i,'source_frame_index':i,'time_s':i*.05,
                                     'anchor_ns':1_000_000_000+i*50_000_000,'state_read_end_ns':999_000_000+i*50_000_000,
                                     'future_reference_rad':[[.1]*6,[.2]*6]} for i in range(2)]
                    self.manifest = {'future_offsets_s':[.05,.1]}
                def __len__(self):return 2
                def __getitem__(self, i):
                    return {'observation.images.workspace':np.zeros((3,32,32),np.float32),
                            'observation.images.wrist':np.zeros((3,32,32),np.float32),
                            'observation.reference_state':np.zeros(6,np.float32),
                            'action':np.array([[.1]*6,[.2]*6],np.float32),
                            'episode_id':self.samples[i]['episode_id']}
                def denormalize_action(self, x):return np.asarray(x,dtype=np.float32)
            model = m.FutureChunkBC(2)
            for parameter in model.parameters():parameter.data.zero_()
            robot = {'joints':[{'id':i,'name':f'joint{i}','student_zero':2048,'student_range':[1000,3000]} for i in range(1,7)]}
            saved = {'model_spec':{'horizon':2},'model_state':model.state_dict(),'dataset_manifest_sha256':digest,
                     'normalization':stats,'robot_snapshot':robot,'epoch':5,'deployment_ready':False,'smoke_only':False}
            torch.save(saved,run/'best.pt')
            (run/'result.json').write_text(json.dumps({'mode':'train','epochs':30,'elapsed_s':60}))
            (run/'run_config.json').write_text(json.dumps({'dataset':str(dataset_root),'dataset_manifest_sha256':digest,'settings':{'threads':1}}))
            expected_mae=.15*180/np.pi
            history=[{'epoch':i,'train_normalized_mse':.01,'validation':{'normalized_mse':.025 if i==5 else .1+i*.01,'mean_absolute_error_deg':expected_mae}} for i in range(1,31)]
            (run/'history.json').write_text(json.dumps(history))
            before=(run/'best.pt').read_bytes()
            calls=[]
            def factory(path,split):calls.append(split);return FakeDataset(split)
            with patch.object(m,'TeacherTrajectoryDataset',side_effect=factory),patch('builtins.print'):
                report=m.analyze(run,run/'analysis','cpu',2)
            self.assertEqual(calls,['validation','train'])
            self.assertFalse(report['test_split_evaluated'])
            self.assertEqual(report['optimizer_steps_during_analysis'],0)
            self.assertEqual(report['selected_epoch'],5)
            self.assertAlmostEqual(report['validation']['mae_deg'],expected_mae,places=5)
            self.assertEqual(before,(run/'best.pt').read_bytes())
            self.assertTrue((run/'analysis/validation_predictions.npz').exists())
            self.assertTrue((run/'analysis/report.md').exists())
            (run/'result.json').write_text(json.dumps({'mode':'train','epochs':29}))
            with self.assertRaisesRegex(ValueError,'30轮'):
                m.analyze(run,run/'invalid','cpu')


if __name__=='__main__':unittest.main()
