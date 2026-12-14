"""Two macOS cameras addressed by native unique ID. No serial/motor imports."""
import base64
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import threading
import time


class NativeCameraPair:
    def __init__(self, config, *, duration=120):
        cameras = config['cameras']
        if len(cameras) != 2 or len({c['device_unique_id'] for c in cameras}) != 2 or {c['name'] for c in cameras}!={'workspace','wrist'}:
            raise ValueError('Two distinct camera unique IDs required')
        if not 1 <= duration <= 1800:
            raise ValueError('Native stream duration must be 1..1800s')
        self.config = json.loads(json.dumps(config))
        self.frames, self.error = {}, None
        self.lock, self.ready = threading.Lock(), threading.Event()
        self.temp = tempfile.TemporaryDirectory(prefix='grasp_native_camera_')
        self.stderr = open(Path(self.temp.name) / 'stderr.log', 'w+b')
        config_path = Path(self.temp.name) / 'cameras.json'
        config_path.write_text(json.dumps(config))
        script = Path(__file__).with_name('capture_unique_id.swift')
        try:
            self.process = subprocess.Popen(['swift', '-module-cache-path',
                str(Path(tempfile.gettempdir()) / 'robot_camera_swift_module_cache'),
                str(script), str(config_path), str(duration)],
                stdout=subprocess.PIPE, stderr=self.stderr,start_new_session=True)
            self.worker = threading.Thread(target=self._read, daemon=True)
            self.worker.start()
            if not self.ready.wait(20):
                raise RuntimeError('Native unique-ID cameras have no first pair after 20s')
            self.latest()
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            for line in self.process.stdout:
                received = time.monotonic_ns()
                value = json.loads(line)
                name = value['name']
                expected = next(c for c in self.config['cameras'] if c['name'] == name)
                if value['device_unique_id'] != expected['device_unique_id']:
                    raise RuntimeError('Native stream camera identity mismatch')
                size = (expected['width'], expected['height'])
                if expected.get('rotation',0) in (90,270): size = size[::-1]
                if (value['width'],value['height']) != size:
                    raise RuntimeError('Native stream output size mismatch')
                # DispatchTime.uptimeNanoseconds and Python monotonic use mach_absolute_time on macOS.
                arrival = value['native_arrival_ns']
                if not 0 <= received-arrival <= 250_000_000:
                    raise RuntimeError('Native camera clock/transport latency outside 250ms')
                frame = {'sequence': value['sequence'], 'read_start_ns': arrival,
                    'arrival_ns': arrival, 'encoded_ns': value['native_encoded_ns'],
                    'received_ns': received, 'extension': 'jpg',
                    'width': value['width'], 'height': value['height'],
                    'source_width': value['source_width'], 'source_height': value['source_height'],
                    'pixel_geometry': value['pixel_geometry'],
                    'device_unique_id': value['device_unique_id'],
                    'native_sample_pts_ns':value.get('native_sample_pts_ns'),
                    'native_pts_age_ns':value.get('native_pts_age_ns'),
                    'pts_is_sensor_exposure_verified':False,
                    'bytes': base64.b64decode(value['jpeg_base64'], validate=True)}
                with self.lock:
                    previous=self.frames.get(name)
                    if previous is not None:
                        if frame['sequence']<=previous['sequence'] or frame['arrival_ns']<=previous['arrival_ns']:
                            raise RuntimeError('Native camera sequence/time did not advance')
                        if (frame['source_width'],frame['source_height'])!=(previous['source_width'],previous['source_height']):
                            raise RuntimeError('Native camera source format changed during stream')
                    self.frames[name] = frame
                    if len(self.frames) == 2: self.ready.set()
            raise RuntimeError('Native camera stream ended')
        except Exception as exc:
            self.error = str(exc)
            self.ready.set()

    @property
    def info(self):
        return {c['name']: dict(c, backend='native_avfoundation_unique_id',
                pixel_geometry='full_frame_resized_before_rotation',
                timestamp_semantics='native host sample callback, not verified exposure') for c in self.config['cameras']}

    def latest(self):
        if self.error:
            self.stderr.flush()
            self.stderr.seek(0)
            raise RuntimeError(self.error + ': ' + self.stderr.read().decode(errors='replace')[-2000:])
        with self.lock: frames = dict(self.frames)
        if len(frames) != 2: raise RuntimeError('Native camera pair incomplete')
        return frames

    def close(self):
        process = getattr(self, 'process', None)
        if process is not None:
            if process.poll() is None:
                try:os.killpg(process.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try: process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    try:os.killpg(process.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    process.wait(timeout=3)
            worker = getattr(self, 'worker', None)
            if worker is not None: worker.join(timeout=2)
            if process.stdout: process.stdout.close()
        if not self.stderr.closed: self.stderr.close()
        self.temp.cleanup()
