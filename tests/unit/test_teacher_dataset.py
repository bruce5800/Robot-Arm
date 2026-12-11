import importlib.util
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

try:
    import numpy as np
    import cv2
except ImportError:
    np = cv2 = None

ROOT = Path(__file__).resolve().parents[2]


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts/training' / filename)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


p = module('prepare_teacher_test', 'prepare_teacher_dataset.py') if np is not None else None
d = module('teacher_dataset_test', 'teacher_dataset.py') if np is not None else None


@unittest.skipUnless(np is not None and cv2 is not None, '需安装requirements-training-data.txt运行离线数据转换测试')
class TeacherDatasetTests(unittest.TestCase):
    def config(self):
        config = json.loads((ROOT / 'configs/teacher_bc_v1.json').read_text())
        config.update(horizon_steps=2, image_size_hw=[32, 32])
        return config

    def robot(self):
        return {'joints': [{'id': i, 'teacher_zero': 2048, 'student_zero': 2100,
                           'direction': 1, 'scale': 1.0, 'teacher_range': [1000, 4000],
                           'student_range': [1000, 4000]} for i in range(1, 7)]}

    def source_config(self):
        return dict(self.config(), observation_sampling=p.SOURCE_SAMPLING)

    def rows(self, offset=0, frames=25):
        rows = []
        for i in range(frames):
            now = 1_000_000_000 + i * 50_000_000
            images = {c: {'path': f'images/{c}/0.jpg', 'camera_sequence': i,
                          'arrival_ns': now - 2_000_000, 'read_start_ns': now - 3_000_000,
                          'encoded_ns': now - 1_000_000, 'age_at_prepare_ns': 3_000_000,
                          'reused': False} for c in ('workspace', 'wrist')}
            q = [2048 + offset + i] * 6
            rows.append({'sequence': i, 'observation': {'state': q, 'state_role': 'teacher', 'images': images},
                         'teacher_position_raw': q, 'student_state': None, 'action': None,
                         'action_sent': False, 'camera_arrival_skew_ns': 0,
                         'timing': {'teacher_read_start_ns': now - 1_000_000, 'teacher_read_end_ns': now,
                                    'prepared_ns': now + 1_000_000, 'action_send_start_ns': None,
                                    'action_send_end_ns': None}})
        return rows

    def images(self):
        return {f'images/{c}/0.jpg': {'sha256': 'fake'} for c in ('workspace', 'wrist')}

    def fixture(self, source, number, offset=0):
        import cv2
        path = source / f'20261211_{number:06d}_test.episode'
        for c in ('workspace', 'wrist'):
            (path / 'images' / c).mkdir(parents=True)
            image = np.zeros((6, 8, 3), dtype=np.uint8)
            image[:3, :4] = (0, 0, 255)
            cv2.imwrite(str(path / 'images' / c / '0.jpg'), image)
        rows = self.rows(offset)
        meta = {'schema_version': 2, 'record_kind': 'teacher_readonly', 'source': 'hardware_teacher_only',
                'status': 'complete', 'task': 'pick_and_place', 'success': True,
                'teacher_demo_eligible': True, 'training_eligible': False, 'frame_count': len(rows),
                'max_camera_age_ms': 150, 'max_camera_skew_ms': 100, 'camera': {}}
        for transform in self.config()['camera_channels'].values():
            meta['camera'][transform['source_name']] = {'device_unique_id': transform['expected_device_unique_id'],
                                                       'actual_width': 8, 'actual_height': 6}
        p.json_write(path / 'metadata.json', meta)
        p.json_write(path / 'robot_config.json', self.robot())
        for name in ('motor_snapshot.json', 'cameras_config.json'):
            p.json_write(path / name, {})
        (path / 'frames.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
        return path

    def build(self, source, output):
        with redirect_stdout(io.StringIO()):
            return p.build_dataset(source, output, self.config())

    def test_config_rejects_unsafe_or_ambiguous_settings(self):
        p.validate_config(self.config())
        for key, value in (('horizon_steps', 0), ('grid_hz', 0), ('boundary_policy', 'clip'),
                           ('deployment_verified', True), ('max_image_age_ms', float('nan')),
                           ('observation_sampling', 'round_or_interpolate_inputs')):
            config = self.config()
            config[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.validate_config(config)
        config = self.config()
        config['camera_channels']['workspace']['source_name'] = 'workspace'
        with self.assertRaises(ValueError):
            p.validate_config(config)

    def test_mapping_and_roundtrip(self):
        robot = self.robot()
        robot['joints'][0].update(direction=-1, scale=0.5)
        q = np.array([2058] * 6)
        result = p.reference_rad(q, robot)
        self.assertAlmostEqual(result[0], -5 * p.TAU_PER_TICK)
        self.assertAlmostEqual(result[1], 10 * p.TAU_PER_TICK)
        student_goal = np.array([j['student_zero'] for j in robot['joints']]) + result / p.TAU_PER_TICK
        np.testing.assert_allclose(student_goal, [2095, 2110, 2110, 2110, 2110, 2110])

    def test_causal_inputs_strictly_future_targets_and_no_terminal_padding(self):
        rows = self.rows()
        windows, report = p.make_windows('test.episode', rows, self.robot(), self.config(), self.images())
        self.assertEqual(len(windows), 22)
        first = windows[0]
        self.assertLessEqual(first['state_read_end_ns'], first['anchor_ns'])
        for image in first['observation']['images'].values():
            self.assertLessEqual(image['arrival_ns'], first['anchor_ns'])
        np.testing.assert_allclose(first['observation']['reference_state_rad'], 0)
        # Anchor is 1ms after state0, so +50ms target is 1.02 ticks after state0.
        np.testing.assert_allclose(first['future_reference_rad'][0], 1.02 * p.TAU_PER_TICK)
        self.assertEqual(first['observation']['images']['workspace']['source_name'], 'wrist')
        self.assertEqual(first['observation']['images']['workspace']['rotation_clockwise_deg'], 180)
        self.assertEqual(report['rejected_windows'], {})
        self.assertLessEqual(windows[-1]['anchor_ns'] + 100_000_000, rows[-1]['timing']['teacher_read_end_ns'])

    def test_bad_source_inside_horizon_rejects_window_without_clipping(self):
        rows = self.rows()
        rows[1]['observation']['state'] = [4095] * 6
        windows, report = p.make_windows('test.episode', rows, self.robot(), self.config(), self.images())
        self.assertEqual(report['invalid_position_samples'], 1)
        self.assertGreater(report['rejected_windows']['position_boundary'], 0)
        self.assertNotIn(0, [w['grid_index'] for w in windows])
        self.assertTrue(all(w['source_frame_index'] > 1 for w in windows))
        self.assertEqual(rows[1]['observation']['state'], [4095] * 6)

    def test_gap_is_not_interpolated_across(self):
        rows = self.rows()
        for row in rows[5:]:
            for key in ('teacher_read_start_ns', 'teacher_read_end_ns', 'prepared_ns'):
                row['timing'][key] += 200_000_000
            for image in row['observation']['images'].values():
                image['arrival_ns'] += 200_000_000
        windows, report = p.make_windows('test.episode', rows, self.robot(), self.config(), self.images())
        self.assertGreater(report['rejected_windows']['source_time_gap'], 0)
        self.assertTrue(all(not (w['source_frame_index'] < 5 <= w['target_bracket_indices'][-1][1]) for w in windows))

    def test_future_or_stale_images_rejected(self):
        rows = self.rows()
        rows[0]['observation']['images']['wrist']['arrival_ns'] += 100_000_000
        windows, report = p.make_windows('test.episode', rows, self.robot(), self.config(), self.images())
        self.assertEqual(report['rejected_windows']['stale_or_future_image'], 1)
        self.assertEqual(windows[0]['grid_index'], 1)

    def test_nonmonotonic_times_rejected(self):
        rows = self.rows()
        rows[1]['timing']['teacher_read_end_ns'] = rows[0]['timing']['teacher_read_end_ns']
        with self.assertRaises(ValueError):
            p.make_windows('test.episode', rows, self.robot(), self.config(), self.images())

    def test_whole_episode_split_is_deterministic_and_disjoint(self):
        ids = [f'{i:03}.episode' for i in range(100)]
        splits = p.split_episodes(reversed(ids), [.8, .1, .1])
        self.assertEqual([len(splits[s]) for s in p.SPLITS], [80, 10, 10])
        self.assertEqual(splits['test'], ids[90:])
        with self.assertRaises(ValueError):
            p.split_episodes(['one'], [.8, .1, .1])

    def test_export_read_only_loader_shapes_normalization_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'raw'
            source.mkdir()
            for i in range(10):
                self.fixture(source, i, offset=0 if i < 8 else 500)
            (source / 'ignored.partial').mkdir()
            before = {str(path): p.digest(path) for path in source.rglob('*') if path.is_file()}
            output = Path(tmp) / 'derived'
            manifest = self.build(source, output)
            self.assertEqual(before, {str(path): p.digest(path) for path in source.rglob('*') if path.is_file()})
            self.assertFalse(manifest['deployment_ready'])
            train = d.TeacherTrajectoryDataset(output)
            validation = d.TeacherTrajectoryDataset(output, 'validation')
            self.assertEqual(len(train), 8 * 22)
            self.assertEqual(len(validation), 22)
            # Validation offset=500 must not influence training-only statistics.
            self.assertLess(train.stats['state']['mean'][0], 0.1)
            self.assertEqual(train.stats['state']['count'], len(train))
            self.assertEqual(train.stats['action']['count'], len(train) * 2)
            item = train[0]
            self.assertEqual(item['observation.images.workspace'].shape, (3, 32, 32))
            self.assertEqual(item['observation.images.workspace'].dtype, np.float32)
            self.assertEqual(item['action'].shape, (2, 6))
            np.testing.assert_allclose(train.denormalize_action(item['action']), train.samples[0]['future_reference_rad'], atol=1e-7)
            # External channel is rotated 180 degrees, red quadrant now bottom-right.
            self.assertGreater(item['observation.images.workspace'][0, -2, -2], .6)
            self.assertGreater(item['observation.images.wrist'][0, 2, 2], .6)
            self.assertLess(item['observation.images.wrist'][2, 2, 2], .2)
            with self.assertRaises(ValueError):
                self.build(source, output)
            # A cached image result cannot be modified through the returned array.
            item['observation.images.workspace'][:] = 0
            self.assertGreater(float(train[0]['observation.images.workspace'].max()), .6)
            # Detect changed images on a fresh reader.
            sample = train.samples[0]
            path = source / sample['episode_id'] / sample['observation']['images']['workspace']['path']
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                d.TeacherTrajectoryDataset(output)[0]
            # Detect changes to a derived index too.
            with (output / 'train.jsonl').open('a') as stream:
                stream.write('{}\n')
            with self.assertRaises(ValueError):
                d.TeacherTrajectoryDataset(output)

    def test_camera_identity_change_aborts_and_cleans_only_staging(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'raw'
            source.mkdir()
            for i in range(10):
                self.fixture(source, i)
            first = sorted(source.iterdir())[0]
            meta = json.loads((first / 'metadata.json').read_text())
            meta['camera']['workspace']['device_unique_id'] = 'other_camera'
            p.json_write(first / 'metadata.json', meta)
            output = Path(tmp) / 'derived'
            with self.assertRaises(ValueError):
                self.build(source, output)
            self.assertFalse(output.exists())
            self.assertEqual(list(Path(tmp).glob('derived.building-*')), [])
            self.assertTrue(first.exists())

    def test_independent_audit_checks_all_labels_not_just_checksums(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'raw'
            source.mkdir()
            for i in range(10):
                self.fixture(source, i)
            output = Path(tmp) / 'derived'
            self.build(source, output)
            with patch.object(sys, 'path', [str(ROOT / 'scripts/training')] + sys.path):
                checker = module('check_teacher_test', 'check_teacher_dataset.py')
            result = checker.audit(output, decode_all_images=True)
            self.assertTrue(result['passed'])
            self.assertFalse(result['training_performed'])
            self.assertEqual(result['decoded_export_image_references'], 20)
            # Deliberately modify a label AND update its manifest hash. Independent
            # source-based reconstruction must still reject the incorrect label.
            file = output / 'train.jsonl'
            rows = [json.loads(line) for line in file.read_text().splitlines()]
            rows[0]['future_reference_rad'][0][0] += 0.1
            file.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            manifest = json.loads((output / 'dataset.json').read_text())
            manifest['artifacts']['train.jsonl'] = p.digest(file)
            p.json_write(output / 'dataset.json', manifest)
            with self.assertRaisesRegex(ValueError, '标签插值'):
                checker.audit(output)

    def test_paths_cannot_escape_and_output_cannot_contain_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'private').write_text('secret')
            child = root / 'child'
            child.mkdir()
            (child / 'link').symlink_to(root / 'private')
            for name in ('../private', str(root / 'private'), 'link'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    p.contained_file(child, name)
            with self.assertRaises(ValueError):
                p.build_dataset(child, child / 'derived', self.config())

    def test_new_student_limits_with_evidence_keep_source_mapping_and_frozen_splits(self):
        cal_spec = importlib.util.spec_from_file_location('training_calibration_evidence_test', ROOT/'scripts/calibration/calibrate_student_range.py')
        cal = importlib.util.module_from_spec(cal_spec)
        cal_spec.loader.exec_module(cal)
        robot = self.robot()
        robot.update(student_port='student', teacher_port='teacher')
        with tempfile.TemporaryDirectory() as tmp, patch.object(self, 'robot', return_value=robot):
            root = Path(tmp)
            source = root/'raw'
            source.mkdir()
            for i in range(10):
                self.fixture(source, i)
            parent = root/'v1'
            self.build(source, parent)
            before = p.encoded(robot) if hasattr(p, 'encoded') else (json.dumps(robot, ensure_ascii=False, indent=2)+'\n').encode()
            config_path = root/'robot.json'
            config_path.write_bytes(before)
            acc = cal.RangeAccumulator(continuous_id5=True)
            for i in range(21):
                now = 1_000_000_000 + i*50_000_000
                acc.add({'positions': [2050+i*5]*6, 'read_start_ns': now, 'read_end_ns': now+1,
                         'torque': [0]*6, 'voltage': [7.2]*6})
            report = cal.make_report(before, acc, source='hardware_student_readonly', margin_ticks=0, confirmed_axes=list(cal.IDS))
            bundle = cal.save_bundle(root/'calibration', before, acc, report)
            cal.apply_bundle(config_path, bundle, cal.APPLY_CONFIRMATION)
            override = p.load_student_limits_override(bundle, config_path)
            with redirect_stdout(io.StringIO()):
                manifest = p.build_dataset(source, root/'v2', self.config(), student_config=config_path,
                                           calibration_bundle=bundle, split_source=parent)
            self.assertEqual((parent/'split_episodes.json').read_bytes(), (root/'v2/split_episodes.json').read_bytes())
            self.assertEqual(json.loads((root/'v2/source_robot_snapshot.json').read_text()), robot)
            effective = json.loads((root/'v2/robot_snapshot.json').read_text())
            self.assertEqual(effective['joints'][0]['student_range'], [2050, 2150])
            self.assertEqual(effective['joints'][0]['teacher_range'], robot['joints'][0]['teacher_range'])
            self.assertEqual(effective['joints'][4]['rotation_mode'], 'continuous_modulo')
            self.assertFalse(effective['joints'][4]['rotation_policy']['powered_cross_zero_execution_verified'])
            self.assertEqual(manifest['frozen_split_source']['source_content_unchanged_from_parent'], True)
            self.assertEqual(d.TeacherTrajectoryDataset(root/'v2')[0]['action'].shape, (2, 6))
            with patch.object(sys, 'path', [str(ROOT/'scripts/training')]+sys.path):
                checker = module('v2_independent_check', 'check_teacher_dataset.py')
            self.assertTrue(checker.audit(root/'v2')['passed'])
            with redirect_stdout(io.StringIO()):
                actual_manifest = p.build_dataset(source, root/'v3', self.source_config(), student_config=config_path,
                                                   calibration_bundle=bundle, split_source=root/'v2')
            self.assertEqual(actual_manifest['schema_version'], 2)
            self.assertEqual((root/'v2/robot_snapshot.json').read_bytes(), (root/'v3/robot_snapshot.json').read_bytes())
            self.assertTrue(checker.audit(root/'v3')['passed'])
            changed = json.loads(json.dumps(robot))
            changed['joints'][0]['teacher_zero'] += 1
            with self.assertRaises(ValueError):
                p.effective_robot_for_source(changed, override)
            # Adding a new episode must not silently reshuffle a frozen test set.
            self.fixture(source, 99)
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, '清单变化'):
                p.build_dataset(source, root/'new_split', self.config(), split_source=parent)
            candidate = json.loads((bundle/'config_candidate.json').read_text())
            candidate['joints'][0]['student_zero'] += 1
            (bundle/'config_candidate.json').write_text(json.dumps(candidate))
            with self.assertRaises(ValueError):
                p.load_student_limits_override(bundle, config_path)

    def test_continuous_source_wrap_cannot_use_linear_interpolation(self):
        robot = self.robot()
        robot['joints'][4]['rotation_mode'] = 'continuous_modulo'
        rows = self.rows()
        rows[0]['observation']['state'][4] = 4090
        rows[1]['observation']['state'][4] = 5
        with self.assertRaisesRegex(ValueError, 'ID5源轨迹跨零'):
            p.make_windows('wrap.episode', rows, robot, self.config(), self.images())

    def test_actual_ready_anchors_remove_grid_reuse_without_faking_input_samples(self):
        rows = self.rows()
        # Model the actual ~18Hz source, not exactly the target label frequency.
        for i, row in enumerate(rows):
            delay = i * 5_000_000
            for key in ('teacher_read_start_ns', 'teacher_read_end_ns', 'prepared_ns'):
                row['timing'][key] += delay
            for image in row['observation']['images'].values():
                image['arrival_ns'] += delay
        old, _ = p.make_windows('test.episode', rows, self.robot(), self.config(), self.images())
        new, report = p.make_windows('test.episode', rows, self.robot(), self.source_config(), self.images())
        self.assertGreater(len(old), len({w['source_frame_index'] for w in old}))
        self.assertEqual(len(new), len({w['source_frame_index'] for w in new}))
        self.assertEqual(len(new), report['candidate_windows'])
        for w in new:
            i = w['source_frame_index']
            self.assertEqual(w['anchor_index'], i)
            self.assertNotIn('grid_index', w)
            self.assertEqual(w['anchor_ns'], rows[i]['timing']['prepared_ns'])
            self.assertEqual(w['target_times_ns'], [w['anchor_ns'] + 50_000_000, w['anchor_ns'] + 100_000_000])
            np.testing.assert_allclose(w['observation']['reference_state_rad'], i * p.TAU_PER_TICK)
            # Real 55ms spacing, +1ms preparation: future ticks are fractional.
            np.testing.assert_allclose(w['future_reference_rad'][0], (i + 51 / 55) * p.TAU_PER_TICK)
            self.assertEqual(w['timing']['state_age_ms'], 1.0)
            self.assertEqual(w['timing']['previous_source_interval_ms'], 55.0 if i else None)
        self.assertLessEqual(new[-1]['target_times_ns'][-1], rows[-1]['timing']['teacher_read_end_ns'])

    def test_ready_anchor_does_not_backdate_images_to_state_read_end(self):
        rows = self.rows()
        for image in rows[0]['observation']['images'].values():
            image['arrival_ns'] = rows[0]['timing']['teacher_read_end_ns'] + 500_000
        windows, _ = p.make_windows('test.episode', rows, self.robot(), self.source_config(), self.images())
        self.assertEqual(windows[0]['source_frame_index'], 0)
        for image in windows[0]['observation']['images'].values():
            self.assertEqual(image['age_ms'], .5)
        np.testing.assert_allclose(windows[0]['future_reference_rad'][0], 1.02 * p.TAU_PER_TICK)

    def test_actual_anchor_keeps_rejection_rules_and_source_interval_after_skipped_rows(self):
        rows = self.rows()
        rows[4]['observation']['state'] = [4095] * 6
        rows[8]['observation']['images']['wrist']['arrival_ns'] += 100_000_000
        for row in rows[15:]:
            for key in ('teacher_read_start_ns', 'teacher_read_end_ns', 'prepared_ns'):
                row['timing'][key] += 200_000_000
            for image in row['observation']['images'].values():
                image['arrival_ns'] += 200_000_000
        windows, report = p.make_windows('test.episode', rows, self.robot(), self.source_config(), self.images())
        self.assertGreater(report['rejected_windows']['position_boundary'], 0)
        self.assertGreater(report['rejected_windows']['source_time_gap'], 0)
        self.assertEqual(report['rejected_windows']['stale_or_future_image'], 1)
        self.assertNotIn(8, [w['source_frame_index'] for w in windows])
        self.assertTrue(all(not (w['source_frame_index'] <= 4 <= w['target_bracket_indices'][-1][1]) for w in windows))
        self.assertTrue(all(not (w['source_frame_index'] < 15 <= w['target_bracket_indices'][-1][1]) for w in windows))
        w = next(w for w in windows if w['source_frame_index'] == 9)
        self.assertEqual(w['timing']['previous_source_interval_ms'], 50.0)  # not 100ms since last retained
        self.assertEqual(rows[4]['observation']['state'], [4095] * 6)

    def test_actual_anchor_rejects_stale_state_and_invalid_read_interval(self):
        rows = self.rows()
        for row in rows:
            row['timing']['prepared_ns'] += 110_000_000
        windows, report = p.make_windows('test.episode', rows, self.robot(), self.source_config(), self.images())
        self.assertFalse(windows)
        self.assertEqual(report['rejected_windows']['stale_observation'], report['candidate_windows'])
        rows = self.rows()
        rows[0]['timing']['teacher_read_start_ns'] = rows[0]['timing']['teacher_read_end_ns'] + 1
        with self.assertRaisesRegex(ValueError, '起止时间'):
            p.make_windows('test.episode', rows, self.robot(), self.source_config(), self.images())

    def test_actual_anchor_export_frozen_split_and_independent_timing_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'raw'
            source.mkdir()
            for i in range(10):
                self.fixture(source, i, offset=0 if i < 8 else 500)
            parent, output = root / 'parent', root / 'actual'
            self.build(source, parent)
            before = {str(f): p.digest(f) for base in (source, parent) for f in base.rglob('*') if f.is_file()}
            with redirect_stdout(io.StringIO()):
                manifest = p.build_dataset(source, output, self.source_config(), split_source=parent)
            self.assertEqual(before, {str(f): p.digest(f) for base in (source, parent) for f in base.rglob('*') if f.is_file()})
            self.assertEqual(manifest['schema_version'], 2)
            self.assertFalse(manifest['timing_contract']['timing_metadata_is_model_input'])
            self.assertFalse(manifest['timing_contract']['hardware_exposure_synchronization_verified'])
            self.assertEqual(manifest['exporter_sha256'], p.digest(output / 'provenance/exporter_source.py'))
            self.assertEqual((parent / 'split_episodes.json').read_bytes(), (output / 'split_episodes.json').read_bytes())
            loader = d.TeacherTrajectoryDataset(output)
            item = loader[0]
            self.assertEqual(item['anchor_index'], 0)
            self.assertNotIn('grid_index', item)
            self.assertEqual(item['action'].shape, (2, 6))
            self.assertLess(loader.stats['state']['mean'][0], .1)
            with patch.object(sys, 'path', [str(ROOT / 'scripts/training')] + sys.path):
                checker = module('actual_anchor_check', 'check_teacher_dataset.py')
            result = checker.audit(output, decode_all_images=True)
            self.assertTrue(result['passed'])
            for split in p.SPLITS:
                self.assertEqual(result['timing_by_split'][split]['extra_anchors_reusing_same_source_row'], 0)
            index = output / 'train.jsonl'
            original = index.read_bytes()
            # Rehash deliberately corrupted timing fields: checksums alone must not pass.
            for field in ('anchor_ns', 'target_times_ns', 'state_age_ms', 'previous_source_interval_ms',
                          'state_read_start_ns', 'camera_arrival_skew_ms', 'duplicate'):
                samples = [json.loads(line) for line in original.splitlines()]
                if field == 'anchor_ns':
                    samples[0][field] += 1
                elif field == 'target_times_ns':
                    samples[0][field][0] += 50_000_000
                elif field == 'duplicate':
                    samples.insert(1, samples[0])
                else:
                    samples[1]['timing'][field] = 123456
                index.write_text(''.join(json.dumps(w) + '\n' for w in samples))
                manifest['artifacts']['train.jsonl'] = p.digest(index)
                p.json_write(output / 'dataset.json', manifest)
                with self.subTest(field=field), self.assertRaises(ValueError):
                    checker.audit(output)


if __name__ == '__main__':
    unittest.main()
