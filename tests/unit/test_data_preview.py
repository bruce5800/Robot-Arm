import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('data_preview_test',ROOT/'scripts/preview/serve_data_preview.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class DataPreviewTests(unittest.TestCase):
    def make_episode(self,root,name='sample.episode'):
        p=root/name;(p/'images/workspace').mkdir(parents=True);(p/'images/wrist').mkdir()
        meta={'schema_version':2,'record_kind':'teacher_readonly','source':'hardware_teacher_only',
              'task':'pick','status':'complete','success':True,'motion_enabled':False,
              'training_eligible':False,'teacher_demo_eligible':True,'frame_count':2,
              'max_camera_age_ms':150,'max_camera_skew_ms':100}
        (p/'metadata.json').write_text(json.dumps(meta))
        for file in ('robot_config.json','motor_snapshot.json'):(p/file).write_text('{}')
        rows=[]
        for i in range(2):
            now=1_000_000_000+i*50_000_000
            images={}
            for c in ('workspace','wrist'):
                image=f'images/{c}/{i}.ppm';(p/image).write_bytes(b'P6\n2 1\n255\n'+bytes((1,2,3,4,5,6)))
                images[c]={'path':image,'camera_sequence':i,'arrival_ns':now,'read_start_ns':now,
                    'encoded_ns':now,'age_at_prepare_ns':10,'reused':False}
            rows.append({'sequence':i,'observation':{'state':[2048+i]*6,'state_role':'teacher','images':images},
              'teacher_position_raw':[2048+i]*6,'student_state':None,'action':None,'action_sent':False,
              'camera_arrival_skew_ns':0,'timing':{'teacher_read_start_ns':now,'teacher_read_end_ns':now,
                 'prepared_ns':now+10,'action_send_start_ns':None,'action_send_end_ns':None}})
        (p/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return p

    def test_catalog_detail_images_validation_read_only(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=self.make_episode(root)
            digest=lambda:{str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in p.rglob('*') if x.is_file()}
            before=digest();store=m.EpisodeStore(root)
            self.assertEqual(len(store.catalog()),1)
            detail=store.detail(p.name);self.assertEqual(detail['stats']['frames'],2)
            self.assertAlmostEqual(detail['stats']['observed_hz'],20)
            self.assertIsNone(detail['samples'][0]['action'])
            image,kind=store.image(p.name,0,'wrist')
            self.assertTrue(image.startswith(b'\x89PNG'));self.assertEqual(kind,'image/png')
            self.assertEqual(store.validate(p.name)['errors'],[])
            self.assertEqual(before,digest())

    def test_paths_and_symlinks_cannot_escape(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);root=base/'data';root.mkdir();p=self.make_episode(root)
            store=m.EpisodeStore(root)
            for value in ('../sample.episode','/etc/passwd','sample.episode/../sample.episode','wrong'):
                with self.assertRaises(ValueError):store.path(value)
            outside=base/'outside';outside.mkdir();(root/'escape.episode').symlink_to(outside,target_is_directory=True)
            with self.assertRaises(ValueError):store.path('escape.episode')
            image=p/'images/wrist/0.ppm';image.unlink();image.symlink_to(base/'outside-image.ppm')
            (base/'outside-image.ppm').write_bytes(b'private')
            with self.assertRaises(ValueError):store.image(p.name,0,'wrist')

    def test_external_metadata_link_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);root=base/'data';root.mkdir();p=self.make_episode(root)
            external=base/'private.json';external.write_text('{"secret":"not public"}')
            (p/'metadata.json').unlink();(p/'metadata.json').symlink_to(external)
            store=m.EpisodeStore(root)
            self.assertEqual(store.catalog()[0]['status'],'unreadable')
            with self.assertRaises(ValueError):store.load(p.name)

    def test_partial_truncated_line_and_missing_images(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=self.make_episode(root,'sample.partial')
            with (p/'frames.jsonl').open('a') as f:f.write('{"sequence":')
            store=m.EpisodeStore(root);detail=store.detail(p.name)
            self.assertEqual(len(detail['samples']),2);self.assertTrue(detail['warnings'])
            with self.assertRaises(ValueError):store.image(p.name,100,'workspace')
            with self.assertRaises(ValueError):store.image(p.name,0,'unknown')

    def test_empty_and_nonmonotonic_disable_playback(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=self.make_episode(root)
            lines=(p/'frames.jsonl').read_text().splitlines();rows=[json.loads(x) for x in lines]
            rows[1]['timing']['teacher_read_end_ns']=rows[0]['timing']['teacher_read_end_ns']
            (p/'frames.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            store=m.EpisodeStore(root);self.assertFalse(store.detail(p.name)['playback_safe'])
            (p/'frames.jsonl').write_text('');detail=store.detail(p.name)
            self.assertEqual(detail['samples'],[]);self.assertTrue(detail['warnings'])

    def test_bad_ppm_rejected(self):
        for raw in (b'P3\n2 1\n255\n123456',b'P6\n2 1\n255\n123'):
            with self.assertRaises(ValueError):m.ppm_to_png(raw)

    def test_http_origin_and_write_protection(self):
        handler=m.Handler.__new__(m.Handler);handler.server=Mock(server_port=8780)
        handler.reply=Mock();handler.headers={'Host':'attacker.example','Origin':'http://attacker.example'}
        handler.path='/api/episodes';handler.do_GET();self.assertEqual(handler.reply.call_args.kwargs['status'],403)
        handler.reply.reset_mock();handler.do_POST();self.assertEqual(handler.reply.call_args.kwargs['status'],405)

if __name__=='__main__':unittest.main()
