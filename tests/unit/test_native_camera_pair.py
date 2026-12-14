import base64
import importlib.util
import io
from pathlib import Path
import threading
import time
import unittest
from unittest.mock import Mock
import json

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('native_pair_test',ROOT/'scripts/collection/native_camera_pair.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class NativePairTests(unittest.TestCase):
    def pair(self):
        p=m.NativeCameraPair.__new__(m.NativeCameraPair)
        p.config={'cameras':[{'name':n,'device_unique_id':u,'width':640,'height':480,'rotation':0} for n,u in [('workspace','external'),('wrist','hand')]]}
        p.frames={};p.error=None;p.lock=threading.Lock();p.ready=threading.Event()
        return p

    def record(self,name,uid,*,age=1_000_000,sequence=1,source_width=1920):
        now=time.monotonic_ns()
        return {'name':name,'device_unique_id':uid,'width':640,'height':480,
                'source_width':source_width,'source_height':1080,
                'pixel_geometry':'full_frame_resized_before_rotation','sequence':sequence,
                'native_arrival_ns':now-age,'native_encoded_ns':now,
                'jpeg_base64':base64.b64encode(b'jpeg-test').decode()}

    def feed(self,p,records):
        p.process=Mock(stdout=io.BytesIO(b''.join(json.dumps(r).encode()+b'\n' for r in records)))
        p._read()

    def test_uid_is_bound_independent_of_device_index_and_eof_is_detected(self):
        p=self.pair()
        self.feed(p,[self.record('wrist','hand'),self.record('workspace','external')])
        self.assertEqual(p.frames['workspace']['device_unique_id'],'external')
        self.assertEqual(p.frames['wrist']['device_unique_id'],'hand')
        self.assertTrue(p.ready.is_set())
        self.assertEqual(p.error,'Native camera stream ended')

    def test_swapped_uid_stale_frame_duplicate_and_source_change_fail_closed(self):
        for records,message in [([self.record('wrist','external')],'identity'),
                ([self.record('wrist','hand',age=500_000_000)],'latency'),
                ([self.record('wrist','hand'),self.record('wrist','hand')],'advance'),
                ([self.record('wrist','hand'),self.record('wrist','hand',sequence=2,source_width=640)],'source format')]:
            with self.subTest(message=message):
                p=self.pair();self.feed(p,records)
                self.assertIn(message,p.error)


if __name__=='__main__':unittest.main()
