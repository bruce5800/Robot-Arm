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
    with patch.object(sys, 'path', [str(ROOT/'scripts/training')]+sys.path):
        spec=importlib.util.spec_from_file_location('act_analysis_test',ROOT/'scripts/training/analyze_act_validation.py')
        analysis=importlib.util.module_from_spec(spec);spec.loader.exec_module(analysis)


@unittest.skipUnless(np is not None,'需离线训练依赖')
class ActAnalysisTests(unittest.TestCase):
    def test_no_motion_baseline_does_not_divide_by_zero(self):
        a=np.zeros((2,2,6));q=np.zeros((2,6))
        stats={'action':{'mean':[0]*6,'std':[1]*6}}
        robot={'joints':[{'student_zero':2048,'student_range':[1000,3000]} for _ in range(6)]}
        m=analysis.detailed_metrics(a,a,q,stats,robot)
        self.assertIsNone(m['improvement_over_hold_percent'])
        self.assertIsNone(m['first_step_worse_than_hold_percent'])

    def make_run(self, root):
        write=analysis.write_json
        run=root/'run';dataset=root/'native';run.mkdir();dataset.mkdir()
        stats={key:{'mean':[0.]*6,'std':[1.]*6} for key in ('action','state')}
        robot={'joints':[{'id':i+1,'name':str(i+1),'student_zero':2048,'student_range':[1000,3000],'verified':False} for i in range(6)]}
        p=np.full((2,2,6),.03);y=np.full((2,2,6),.02);q=np.zeros((2,6))
        for name,obj in [('source_normalization.json',stats),('source_robot_snapshot.json',robot)]:write(dataset/name,obj)
        (dataset/'validation_source_index.jsonl').write_text(''.join(json.dumps({'source_episode_id':f'{i}.episode','source_frame_index':i,'anchor_ns':100+i})+'\n' for i in range(2)))
        write(dataset/'adaptation.json',{'artifacts':{f.name:analysis.digest(f) for f in dataset.iterdir()},'future_offsets_s':[.05,.1]})
        sha=analysis.digest(dataset/'adaptation.json')
        config={'settings':{'epochs':3},'selection_metric':'validation_normalized_l1','test_split_used':False,
                'dataset':str(dataset),'adaptation_sha256':sha,'normalization':stats,'robot_snapshot':robot,'validation_windows':2}
        write(run/'run_config.json',config)
        history=[]
        for epoch,pred in ((1,p+.01),(2,p)):
            path=f'checkpoints/epoch_{epoch:03d}';folder=run/path;folder.mkdir(parents=True)
            (folder/'model.safetensors').write_bytes(f'fake weights {epoch}'.encode())
            metrics=analysis.prediction_metrics(pred,y,q,stats,robot)
            history.append({'epoch':epoch,'validation':metrics,'checkpoint':path,'epoch_elapsed_s':1})
            write(folder/'LOCAL_OFFLINE_ONLY.json',{'epoch':epoch,'metrics':metrics,'checkpoint_sha256':analysis.digest(folder/'model.safetensors'),
                                                 'deployment_ready':False,'adaptation_sha256':sha})
        write(run/'history.json',history)
        write(run/'best.json',{'epoch':2,'checkpoint':history[-1]['checkpoint'],'validation':history[-1]['validation']})
        write(run/'progress.json',{'status':'training','updated_at':'2026-12-11T23:36:48+08:00','current_epoch':3,'global_step':9,'epochs_completed':2})
        np.savez_compressed(run/'best_validation_predictions.npz',predicted_normalized=p,target_normalized=y,current_reference_rad=q)
        return run

    def test_incomplete_run_is_not_presented_as_completed_and_stays_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=self.make_run(root)
            before={str(f.relative_to(run)):analysis.digest(f) for f in run.rglob('*') if f.is_file()}
            report=analysis.analyze(run,root/'report')
            self.assertFalse(report['training_completion_record_exists'])
            self.assertEqual(report['complete_epochs'],2)
            self.assertIn('NOT_final',report['scope'])
            self.assertEqual(report['best_epoch'],2)
            self.assertFalse(report['test_split_evaluated'])
            self.assertEqual(before,{str(f.relative_to(run)):analysis.digest(f) for f in run.rglob('*') if f.is_file()})

    def test_fake_completion_wrong_best_and_tampered_predictions_fail(self):
        for mode in ('completion','best','predictions'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as tmp:
                run=self.make_run(Path(tmp))
                if mode=='completion':analysis.write_json(run/'result.json',{'completed':True,'epochs_completed':3})
                elif mode=='best':
                    b=json.loads((run/'best.json').read_text());b['epoch']=1;analysis.write_json(run/'best.json',b)
                else:
                    a=np.load(run/'best_validation_predictions.npz');p=a['predicted_normalized'].copy();p[0,0,0]+=1
                    np.savez_compressed(run/'best_validation_predictions.npz',predicted_normalized=p,target_normalized=a['target_normalized'],current_reference_rad=a['current_reference_rad'])
                with self.assertRaises(ValueError):analysis.load_snapshot(run)


if __name__=='__main__':unittest.main()
