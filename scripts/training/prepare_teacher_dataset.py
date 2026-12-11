#!/usr/bin/env python3
"""Offline teacher-trajectory export; never imports robot drivers or changes raw data.

Future poses are derived supervision, NOT commands that were sent to a student.
Image references remain local. Bad windows are rejected, never clipped or spliced.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TAU_PER_TICK = 2 * math.pi / 4096
SPLITS = ('train', 'validation', 'test')
GRID_SAMPLING = 'latest_source_prepared_at_or_before_grid_anchor'
SOURCE_SAMPLING = 'each_source_prepared_once'


def observation_sampling(config):
    # Missing only in archived V1/V2 configs; retain reproducible historical audits.
    return config.get('observation_sampling', GRID_SAMPLING)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def json_write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def contained_file(root, relative):
    root = Path(root).resolve()
    require(isinstance(relative, str) and not Path(relative).is_absolute(), '文件引用必须为相对路径')
    path = (root / relative).resolve()
    require(path.is_relative_to(root) and path.is_file(), f'文件缺失或路径越界：{relative}')
    return path


def validate_config(config):
    require(config.get('schema_version') == 1, '不支持的转换配置版本')
    rate, horizon = config.get('grid_hz'), config.get('horizon_steps')
    require(type(rate) is int and 1 <= rate <= 50 and 1_000_000_000 % rate == 0, 'grid_hz需为可整除1e9的1–50整数')
    require(type(horizon) is int and 1 <= horizon <= 100, 'horizon_steps需为1–100整数')
    require(observation_sampling(config) in (GRID_SAMPLING, SOURCE_SAMPLING), '未知观测锚点策略')
    for key in ('max_source_gap_ms', 'max_observation_age_ms', 'max_image_age_ms', 'max_camera_skew_ms', 'minimum_normalization_std_rad'):
        value = config.get(key)
        require(type(value) in (int, float) and math.isfinite(value) and value > 0, f'{key}必须为有限正数')
    f = config.get('split_fractions', [])
    require(len(f) == 3 and all(type(x) in (int, float) and math.isfinite(x) and 0 < x < 1 for x in f)
            and abs(sum(f) - 1) < 1e-9, '划分比例必须为三个正数且和为1')
    require(config.get('split_order') == 'chronological_episode_id', '只支持整episode按时间顺序划分')
    require(config.get('boundary_policy') == 'reject_window_without_clipping', '不允许静默裁剪或放宽边界')
    channels = config.get('camera_channels', {})
    require(set(channels) == {'workspace', 'wrist'}, '需声明双相机输出通道')
    require({c.get('source_name') for c in channels.values()} == {'workspace', 'wrist'}, '来源相机必须一一对应')
    for channel in channels.values():
        require(channel.get('rotation_clockwise_deg') in (0, 90, 180, 270), '相机旋转角无效')
        require(bool(channel.get('expected_device_unique_id')), '必须固定来源相机身份')
    size = config.get('image_size_hw', [])
    require(len(size) == 2 and all(type(x) is int and 16 <= x <= 2048 for x in size), '图像尺寸无效')
    require(config.get('deployment_verified') is False, '离线转换不能声明部署已验证')


def validate_robot(robot):
    joints = robot.get('joints', [])
    require([j.get('id') for j in joints] == list(range(1, 7)), '关节顺序必须为1–6')
    for j in joints:
        for key in ('teacher_zero', 'student_zero'):
            require(type(j.get(key)) is int and 0 <= j[key] <= 4095, '缺少有效零位')
        require(type(j.get('direction')) is int and j['direction'] in (-1, 1), '方向无效')
        require(type(j.get('scale')) in (int, float) and math.isfinite(j['scale']) and 0 < j['scale'] <= 2, '比例无效')
        for key in ('teacher_range', 'student_range'):
            r = j.get(key, [])
            require(len(r) == 2 and all(type(x) is int for x in r) and 0 <= r[0] < r[1] <= 4095, '关节范围无效')
            require(r[0] <= j[key.replace('range', 'zero')] <= r[1], '零位不在配置范围内')


def reference_rad(teacher, robot):
    """Hypothetical student-frame reference, not measured student feedback."""
    joints = robot['joints']
    zero = np.array([j['teacher_zero'] for j in joints])
    factor = np.array([j['direction'] * j['scale'] for j in joints])
    return (np.asarray(teacher, dtype=np.float64) - zero) * factor * TAU_PER_TICK


def bounds_reasons(teacher, robot):
    reasons = []
    for i, j in enumerate(robot['joints']):
        q = teacher[i]
        if not j['teacher_range'][0] <= q <= j['teacher_range'][1]:
            reasons.append(f'teacher_range_joint_{i+1}')
        target = j['student_zero'] + j['direction'] * j['scale'] * (q - j['teacher_zero'])
        if not j['student_range'][0] <= target <= j['student_range'][1]:
            reasons.append(f'student_range_joint_{i+1}')
    return reasons


def eligible(meta, task):
    return (meta.get('schema_version') == 2 and meta.get('record_kind') == 'teacher_readonly'
            and meta.get('source') == 'hardware_teacher_only' and meta.get('status') == 'complete'
            and meta.get('success') is True and meta.get('teacher_demo_eligible') is True
            and not meta.get('diagnostic') and meta.get('task') == task)


def split_episodes(ids, fractions):
    ids = sorted(ids)
    a = int(len(ids) * fractions[0])
    b = a + int(len(ids) * fractions[1])
    require(a > 0 and b > a and b < len(ids), '数据太少，无法划分三个非空集合')
    return dict(zip(SPLITS, (ids[:a], ids[a:b], ids[b:])))


def load_validator():
    spec = importlib.util.spec_from_file_location('teacher_export_validator', ROOT / 'scripts/collection/validate_episode.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.validate


def load_student_limits_override(bundle, applied_config):
    """Read and revalidate calibration evidence; never call device or apply functions."""
    bundle, applied_config = Path(bundle).resolve(), Path(applied_config).resolve()
    spec = importlib.util.spec_from_file_location('offline_student_limits_evidence', ROOT / 'scripts/calibration/calibrate_student_range.py')
    calibration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(calibration)
    before, accumulator, report = calibration.read_bundle(bundle)
    require(report.get('apply_allowed') is True and report.get('source') == 'hardware_student_readonly'
            and report.get('status') in ('completed', 'reprocessed_prefix'), '标定报告不能应用于训练范围')
    recomputed = calibration.make_report(before, accumulator, source=report['source'],
                                         margin_ticks=report['margin_ticks'], confirmed_axes=report['confirmed_axes'],
                                         fault=report.get('error'))
    require(recomputed['apply_allowed'] and recomputed['joints'] == report['joints'], '标定范围重算不一致')
    candidate = contained_file(bundle, 'config_candidate.json').read_bytes()
    backup = contained_file(bundle, 'config_applied_backup.json').read_bytes()
    applied = applied_config.read_bytes()
    require(sha256_bytes(candidate) == report['candidate_sha256'] and applied == candidate,
            '本机配置不是所选报告已确认的候选配置')
    require(backup == before, '缺少实际应用时的完整配置备份')
    effective = calibration.candidate_config(before, recomputed)
    require(json.loads(candidate) == effective, '候选配置有额外变更')
    validate_robot(effective)
    copied = {f'calibration/{name}': contained_file(bundle, name).read_bytes() for name in
              ('report.json', 'config_before.json', 'config_candidate.json', 'config_applied_backup.json', 'samples.jsonl')}
    if report.get('status') == 'reprocessed_prefix':
        provenance = report['reprocessing']
        original = Path(provenance['source_bundle'])
        old_report = contained_file(original, 'report.json').read_bytes()
        old_samples = contained_file(original, 'samples.jsonl').read_bytes()
        require(sha256_bytes(old_report) == provenance['source_report_sha256']
                and sha256_bytes(old_samples) == provenance['source_samples_sha256'], '标定原始故障证据发生变化')
        require(old_samples == copied['calibration/samples.jsonl'], '重处理报告不能补造采样')
        copied['calibration/original_fault_report.json'] = old_report
    return {'before': json.loads(before), 'effective': effective, 'copied': copied,
            'provenance': {'scope': 'student_ranges_and_id5_policy_only', 'original_bundle': str(bundle),
                           'applied_config_original_path': str(applied_config),
                           'applied_config_sha256': sha256_bytes(applied),
                           'report_sha256': sha256_bytes(copied['calibration/report.json']),
                           'source_acquisition_status': report.get('reprocessing', {}).get('original_acquisition_status', report['status']),
                           'deployment_verified': False}}


def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def effective_robot_for_source(source_robot, override):
    if override is None:
        return source_robot
    require(source_robot == override['before'], '源机器人快照不是本轮标定的基线；禁止混合或改变零位/映射/教师范围')
    return copy.deepcopy(override['effective'])


def frozen_split_ids(directory, selected):
    directory = Path(directory).resolve()
    raw_manifest = contained_file(directory, 'dataset.json').read_bytes()
    parent = json.loads(raw_manifest)
    splits_raw = contained_file(directory, 'split_episodes.json').read_bytes()
    require(sha256_bytes(splits_raw) == parent['artifacts']['split_episodes.json'], '父数据集划分哈希不符')
    splits = json.loads(splits_raw)
    require(set(splits) == set(SPLITS) and all(isinstance(splits[s], list) and splits[s] for s in SPLITS), '冻结划分格式无效')
    flattened = [episode for split in SPLITS for episode in splits[split]]
    require(all(isinstance(i, str) for i in flattened) and len(flattened) == len(set(flattened))
            and set(flattened) == set(selected), '源episode清单变化或冻结划分泄漏；不能自动重排留测集')
    return splits, parent, {'provenance/parent_dataset.json': raw_manifest, 'provenance/parent_splits.json': splits_raw}


def verify_images(path, rows, meta):
    """Full decode + content hash exactly once per referenced source file."""
    import cv2  # optional collection dependency, never opens VideoCapture
    files = {}
    for row in rows:
        for camera, info in row['observation']['images'].items():
            relative = info['path']
            if relative in files:
                continue
            image_path = contained_file(path, relative)
            require(image_path.is_relative_to(path / 'images'), '图像需位于episode/images内')
            raw = image_path.read_bytes()
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            require(image is not None, f'图像无法解码：{image_path}')
            expected = meta['camera'][camera]
            require(image.shape[:2] == (expected['actual_height'], expected['actual_width']), f'图像尺寸与记录不符：{image_path}')
            files[relative] = {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw),
                               'width': image.shape[1], 'height': image.shape[0]}
    return files


def make_windows(episode_id, rows, robot, config, image_files):
    """Causal inputs, explicit anchor policy, positive-offset future poses.

    A window spanning ANY bad source position/gap is rejected in its entirety.
    No interpolation over removed segments, terminal padding or episode crossing.
    Source-prepared mode emits each source row at most once, not a fake 20Hz input.
    grid_hz controls the FUTURE label spacing; it is not the observed source rate.
    """
    require(bool(rows), '空episode')
    q = np.asarray([r['observation']['state'] for r in rows], dtype=np.float64)
    require(q.shape == (len(rows), 6) and np.isfinite(q).all(), '六轴状态无效')
    if robot['joints'][4].get('rotation_mode') == 'continuous_modulo':
        require(np.all(np.abs(np.diff(q[:, 4])) < 2048),
                'ID5源轨迹跨零；本版仅接收无跨零分支数据，禁止普通线性插值跨接缝')
    state_times = np.array([r['timing']['teacher_read_end_ns'] for r in rows], dtype=np.int64)
    read_starts = np.array([r['timing']['teacher_read_start_ns'] for r in rows], dtype=np.int64)
    prepared = np.array([r['timing']['prepared_ns'] for r in rows], dtype=np.int64)
    require(np.all(np.diff(state_times) > 0) and np.all(np.diff(prepared) > 0), '时间戳必须严格递增')
    require(np.all(state_times <= prepared), '状态不应来自未来')
    require(np.all(read_starts <= state_times), '教师读取起止时间顺序异常')
    sampling = observation_sampling(config)
    require(sampling in (GRID_SAMPLING, SOURCE_SAMPLING), '未知观测锚点策略')
    row_reasons = [bounds_reasons(position, robot) for position in q]
    bad_prefix = np.concatenate(([0], np.cumsum([bool(x) for x in row_reasons])))
    gaps = np.diff(state_times) > config['max_source_gap_ms'] * 1e6
    gap_prefix = np.concatenate(([0], np.cumsum(gaps)))
    step_ns = 1_000_000_000 // config['grid_hz']
    offsets = np.arange(1, config['horizon_steps'] + 1, dtype=np.int64) * step_ns
    kept = []
    rejected = Counter()
    reasons_count = Counter(reason for reasons in row_reasons for reason in reasons)
    # End at last measured pose; no repeating the final pose to fabricate future actions.
    last_anchor = int(state_times[-1] - offsets[-1])
    if sampling == SOURCE_SAMPLING:
        anchors = ((i, int(t)) for i, t in enumerate(prepared) if t <= last_anchor)
    else:
        anchors = enumerate(range(int(prepared[0]), last_anchor + 1, step_ns))
    for anchor_index, anchor in anchors:
        observed = (anchor_index if sampling == SOURCE_SAMPLING else
                    int(np.searchsorted(prepared, anchor, side='right') - 1))
        targets = anchor + offsets
        right = np.searchsorted(state_times, targets, side='left')
        left = np.maximum(0, right - 1)
        end = int(right[-1])
        if bad_prefix[end + 1] != bad_prefix[observed]:
            rejected['position_boundary'] += 1
            continue
        if gap_prefix[end] != gap_prefix[observed]:
            rejected['source_time_gap'] += 1
            continue
        if anchor - state_times[observed] > config['max_observation_age_ms'] * 1e6:
            rejected['stale_observation'] += 1
            continue
        row = rows[observed]
        images = {}
        invalid_images = False
        arrivals = []
        for channel, transform in config['camera_channels'].items():
            source = transform['source_name']
            image = row['observation']['images'][source]
            arrival = image['arrival_ns']
            age = anchor - arrival
            if not 0 <= age <= config['max_image_age_ms'] * 1e6:
                invalid_images = True
            arrivals.append(arrival)
            relative = image['path']
            images[channel] = {'path': relative, 'sha256': image_files[relative]['sha256'],
                               'source_name': source, 'camera_sequence': image['camera_sequence'],
                               'arrival_ns': arrival, 'age_ms': age / 1e6,
                               'rotation_clockwise_deg': transform['rotation_clockwise_deg']}
        if invalid_images:
            rejected['stale_or_future_image'] += 1
            continue
        if max(arrivals) - min(arrivals) > config['max_camera_skew_ms'] * 1e6:
            rejected['camera_arrival_skew'] += 1
            continue
        denominator = state_times[right] - state_times[left]
        weight = np.divide(targets - state_times[left], denominator,
                           out=np.zeros(len(targets), dtype=float), where=denominator != 0)
        future = q[left] + weight[:, None] * (q[right] - q[left])
        window = {'episode_id': episode_id,
                     'anchor_ns': anchor, 'time_s': (anchor - int(prepared[0])) / 1e9,
                     'source_frame_index': observed, 'state_read_end_ns': int(state_times[observed]),
                     'observation': {'reference_state_rad': reference_rad(q[observed], robot).tolist(), 'images': images},
                     'future_reference_rad': reference_rad(future, robot).tolist(),
                     'target_bracket_indices': np.stack((left, right), axis=1).tolist()}
        if sampling == SOURCE_SAMPLING:
            window.update(anchor_index=anchor_index, target_times_ns=targets.tolist(),
                          timing={'source_prepared_ns': int(prepared[observed]),
                                  'state_read_start_ns': int(read_starts[observed]),
                                  'state_age_ms': (anchor - int(state_times[observed])) / 1e6,
                                  'state_read_duration_ms': int(state_times[observed] - read_starts[observed]) / 1e6,
                                  'previous_source_interval_ms': (int(prepared[observed] - prepared[observed - 1]) / 1e6
                                                                  if observed else None),
                                  'camera_arrival_skew_ms': (max(arrivals) - min(arrivals)) / 1e6})
        else:
            window['grid_index'] = anchor_index
        kept.append(window)
    return kept, {'candidate_windows': len(kept) + sum(rejected.values()), 'kept_windows': len(kept),
                  'rejected_windows': dict(rejected), 'invalid_position_samples': int(bad_prefix[-1]),
                  'invalid_position_reasons': dict(reasons_count),
                  'invalid_source_samples': [{'source_frame_index': i, 'reasons': reasons}
                                             for i, reasons in enumerate(row_reasons) if reasons]}


class Moments:
    def __init__(self):
        self.count = 0
        self.mean = np.zeros(6)
        self.m2 = np.zeros(6)

    def add(self, values):
        values = np.asarray(values, dtype=np.float64).reshape(-1, 6)
        n = len(values)
        if not n:
            return
        mean = values.mean(axis=0)
        m2 = np.sum((values - mean) ** 2, axis=0)
        delta = mean - self.mean
        total = self.count + n
        self.m2 += m2 + delta ** 2 * self.count * n / total
        self.mean += delta * n / total
        self.count = total

    def result(self, floor):
        require(self.count > 0, '没有可用于统计的训练样本')
        std = np.sqrt(self.m2 / self.count)
        return {'count': self.count, 'mean': self.mean.tolist(),
                'std': np.maximum(std, floor).tolist(), 'unfloored_std': std.tolist()}


def build_dataset(source_root, output, config, *, student_config=None, calibration_bundle=None, split_source=None):
    validate_config(config)
    source_root, output = Path(source_root).resolve(), Path(output).resolve()
    require(source_root.is_dir(), '原始数据目录不存在')
    require(not output.exists(), '输出已存在；请使用新目录，禁止覆盖')
    require(not output.is_relative_to(source_root) and not source_root.is_relative_to(output), '输出目录不能包含原始数据或位于其中')
    require((student_config is None) == (calibration_bundle is None), '新学生范围必须同时指定本机配置和标定证据目录')
    override = load_student_limits_override(calibration_bundle, student_config) if calibration_bundle is not None else None
    validator = load_validator()
    selected, excluded = {}, []
    for path in sorted(source_root.iterdir()):
        if not path.is_dir() or path.suffix not in ('.episode', '.partial', '.discarded'):
            continue
        if path.suffix != '.episode':
            excluded.append({'id': path.name, 'reason': 'not_complete_episode'})
            continue
        require(not path.is_symlink(), '不接受episode目录软链接')
        meta = json.loads(contained_file(path, 'metadata.json').read_text())
        if eligible(meta, config['task']):
            selected[path.name] = meta
        else:
            excluded.append({'id': path.name, 'reason': 'not_successful_real_teacher_demo_for_task'})
    split_ids = split_episodes(selected, config['split_fractions'])
    parent, copied = None, {}
    if split_source is not None:
        split_ids, parent, copied = frozen_split_ids(split_source, selected)
    split_by_id = {episode: split for split, ids in split_ids.items() for episode in ids}
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + '.building-', dir=output.parent))
    state_moments, target_moments = Moments(), Moments()
    handles = {}
    report = {'episodes': {}, 'excluded_episodes': excluded, 'splits': {}, 'source_episodes': len(selected)}
    source_fingerprints = {}
    reference_robot = None
    effective_robot = None
    try:
        if override is not None:
            copied.update(override['copied'])
        for name, raw in copied.items():
            destination = staging / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)
        handles = {split: (staging / f'{split}.jsonl').open('w') for split in SPLITS}
        for number, (episode_id, meta) in enumerate(selected.items(), 1):
            path = source_root / episode_id
            files = {name: contained_file(path, name) for name in ('metadata.json', 'frames.jsonl', 'robot_config.json', 'cameras_config.json', 'motor_snapshot.json')}
            before = {name: digest(file) for name, file in files.items()}
            if parent is not None:
                require(before == parent['source_fingerprints'].get(episode_id), f'{episode_id}:源内容相对父数据集发生变化，停止')
            require(json.loads(files['metadata.json'].read_text()) == meta, f'{episode_id}:扫描后metadata发生变化')
            robot = json.loads(files['robot_config.json'].read_text())
            validate_robot(robot)
            if reference_robot is None:
                reference_robot = robot
            require(robot == reference_robot, f'{episode_id}:机器人快照不一致，需分开转换')
            effective_robot = effective_robot_for_source(robot, override)
            if parent is not None and observation_sampling(config) == SOURCE_SAMPLING:
                snapshot = contained_file(Path(split_source), 'robot_snapshot.json')
                require(digest(snapshot) == parent['artifacts']['robot_snapshot.json']
                        and json.loads(snapshot.read_text()) == effective_robot,
                        '时间配对修正必须保留父数据集的有效标定与ID5策略')
            for transform in config['camera_channels'].values():
                camera = meta['camera'][transform['source_name']]
                require(camera.get('device_unique_id') == transform['expected_device_unique_id'], f'{episode_id}:相机身份改变，拒绝猜测')
            rows = [json.loads(line) for line in files['frames.jsonl'].read_text().splitlines() if line.strip()]
            # Enforce containment before the legacy validator follows image references.
            for row in rows:
                for info in row['observation']['images'].values():
                    contained_file(path, info['path'])
            validation = validator(path)
            require(not validation['errors'], f'{episode_id}:源记录校验失败：{validation["errors"][:5]}')
            images = verify_images(path, rows, meta)
            windows, diagnostics = make_windows(episode_id, rows, effective_robot, config, images)
            split = split_by_id[episode_id]
            for window in windows:
                handles[split].write(json.dumps(window, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
                if split == 'train':
                    state_moments.add(window['observation']['reference_state_rad'])
                    target_moments.add(window['future_reference_rad'])
            after = {name: digest(file) for name, file in files.items()}
            require(before == after, f'{episode_id}:导出期间原始记录发生变化，停止')
            source_fingerprints[episode_id] = before
            report['episodes'][episode_id] = dict(diagnostics, split=split, source_frames=len(rows), unique_images=len(images))
            print(f'[{number}/{len(selected)}] {episode_id}: {len(windows)} windows ({split})', flush=True)
        for handle in handles.values():
            handle.close()
        for split, ids in split_ids.items():
            count = sum(report['episodes'][i]['kept_windows'] for i in ids)
            require(count > 0, f'{split}没有有效动作窗口')
            report['splits'][split] = {'episodes': len(ids), 'episodes_with_windows': sum(report['episodes'][i]['kept_windows'] > 0 for i in ids), 'windows': count}
        normalization = {'computed_from': 'train_only_retained_windows', 'unit': 'radian',
                         'state': state_moments.result(config['minimum_normalization_std_rad']),
                         'action': target_moments.result(config['minimum_normalization_std_rad'])}
        json_write(staging / 'normalization.json', normalization)
        json_write(staging / 'split_episodes.json', split_ids)
        json_write(staging / 'quality_report.json', report)
        json_write(staging / 'robot_snapshot.json', effective_robot)
        if override is not None:
            json_write(staging / 'source_robot_snapshot.json', reference_robot)
        sampling = observation_sampling(config)
        manifest = {'schema_version': 2 if sampling == SOURCE_SAMPLING else 1, 'kind': 'derived_teacher_future_trajectory',
                    'training_semantics': 'predict_future_teacher_pose_in_student_zero_relative_radians',
                    'observation_state_role': 'mapped_teacher_reference_NOT_student_feedback',
                    'action_delivery': 'derived_supervision_NOT_sent_commands', 'deployment_ready': False,
                    'source_root_relative': os.path.relpath(source_root, output),
                    'config': config, 'joint_order': list(range(1, 7)), 'joint_unit': 'radian',
                    'future_offsets_s': [(i + 1) / config['grid_hz'] for i in range(config['horizon_steps'])],
                    'observation_sampling': sampling,
                    'target_sampling': 'linear_interpolation_of_measured_teacher_pose_at_strictly_positive_future_offsets',
                    'source_fingerprints': source_fingerprints,
                    'artifacts': {str(path.relative_to(staging)): digest(path) for path in sorted(staging.rglob('*')) if path.is_file()},
                    'exporter_sha256': digest(Path(__file__)), 'report_summary': report['splits']}
        if sampling == SOURCE_SAMPLING:
            manifest['timing_contract'] = {
                'clock': 'host_monotonic_ns', 'anchor': 'source_row_prepared_ns',
                'input_sampling': 'irregular_actual_source_rows_no_grid_hold_or_input_interpolation',
                'future_label_hz': config['grid_hz'], 'first_target_offset_ns': 1_000_000_000 // config['grid_hz'],
                'state_timestamp_proxy': 'teacher_read_end_ns_not_per_joint_acquisition_time',
                'image_timestamp_proxy': 'host_arrival_ns_NOT_exposure_time',
                'timing_metadata_is_model_input': False,
                'hardware_exposure_synchronization_verified': False}
            provenance = staging / 'provenance/exporter_source.py'
            provenance.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(__file__), provenance)
            manifest['artifacts'][str(provenance.relative_to(staging))] = digest(provenance)
        if override is not None:
            manifest['student_limits_override'] = override['provenance']
            manifest['id5_handling'] = 'source_no_wrap_branch_only; independent_winding_policy_preserved; deployment_not_verified'
        if parent is not None:
            manifest['frozen_split_source'] = {'original_path': str(Path(split_source).resolve()),
                                              'parent_manifest_sha256': sha256_bytes(copied['provenance/parent_dataset.json']),
                                              'source_content_unchanged_from_parent': True}
        json_write(staging / 'dataset.json', manifest)
        require(not output.exists(), '输出在导出期间被创建，停止以防覆盖')
        staging.rename(output)
        return manifest
    finally:
        for handle in handles.values():
            handle.close()
        if staging.exists():
            shutil.rmtree(staging)  # only this invocation's new temporary directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'data/demonstrations')
    parser.add_argument('--output', type=Path, default=ROOT / 'datasets/teacher_bc_v3')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/teacher_bc_v3.json')
    parser.add_argument('--student-config', type=Path, help='已明确应用新范围的本机机器人配置')
    parser.add_argument('--calibration-bundle', type=Path, help='含已应用备份的学生标定报告目录')
    parser.add_argument('--split-source', type=Path, help='冻结沿用既有数据集整episode划分，不重排留测集')
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text())
        if observation_sampling(config) == SOURCE_SAMPLING:
            require(all((args.split_source, args.student_config, args.calibration_bundle)),
                    '实际观测配对需显式指定--split-source、--student-config与--calibration-bundle，保留已确认范围和划分')
        result = build_dataset(args.source, args.output, config,
                               student_config=args.student_config, calibration_bundle=args.calibration_bundle,
                               split_source=args.split_source)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f'转换失败（未修改原始记录）：{exc}\n')
    print(json.dumps(result['report_summary'], ensure_ascii=False, indent=2))
    print('已生成离线派生轨迹监督数据；不是已发送动作数据，尚未验证学生端部署。')


if __name__ == '__main__':
    main()
