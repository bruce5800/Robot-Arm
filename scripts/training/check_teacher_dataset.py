#!/usr/bin/env python3
"""Offline derived-label audit: no model, camera, serial port or raw-data writes."""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from prepare_teacher_dataset import bounds_reasons, reference_rad, require
from teacher_dataset import TeacherTrajectoryDataset, checked_file

ROOT = Path(__file__).resolve().parents[2]


def check_calibration_provenance(dataset, source_robot):
    if 'student_limits_override' not in dataset.manifest:
        return
    root, hashes = dataset.root, dataset.manifest['artifacts']
    read = lambda name: checked_file(root, name, hashes[name])
    require(json.loads(read('source_robot_snapshot.json')) == source_robot, '保留的源机器人快照不一致')
    require(json.loads(read('calibration/config_before.json')) == source_robot, '标定基线与源机器人快照不同')
    require(read('calibration/config_before.json') == read('calibration/config_applied_backup.json'), '标定应用备份不符')
    actual = json.loads(read('robot_snapshot.json'))
    candidate_raw = read('calibration/config_candidate.json')
    require(actual == json.loads(candidate_raw), '有效范围快照不等于标定候选')
    expected = copy.deepcopy(source_robot)
    for old, new in zip(expected['joints'], actual['joints']):
        old['student_range'] = new['student_range']
        old['verified'] = False
        if old['id'] == 5:
            old['rotation_mode'], old['rotation_policy'] = new['rotation_mode'], new['rotation_policy']
    require(expected == actual, '范围更新擅自改变了零位、映射、教师范围或其他属性')
    require(actual['joints'][4]['rotation_mode'] == 'continuous_modulo'
            and actual['joints'][4]['rotation_policy']['requires_manual_unwound_reference'] is True
            and actual['joints'][4]['rotation_policy']['powered_cross_zero_execution_verified'] is False,
            'ID5独立绕线声明丢失或被错误标为已部署')
    proof = dataset.manifest['student_limits_override']
    require(hashlib.sha256(candidate_raw).hexdigest() == proof['applied_config_sha256'], '已应用配置指纹不符')
    report = json.loads(read('calibration/report.json'))
    require(hashlib.sha256(candidate_raw).hexdigest() == report['candidate_sha256'], '候选与标定报告不符')
    require(hashlib.sha256(read('calibration/samples.jsonl')).hexdigest() == report['samples_sha256'], '标定样本指纹不符')
    if 'frozen_split_source' in dataset.manifest:
        require(read('provenance/parent_splits.json') == read('split_episodes.json'), '划分没有冻结沿用父数据集')
        require(hashlib.sha256(read('provenance/parent_dataset.json')).hexdigest()
                == dataset.manifest['frozen_split_source']['parent_manifest_sha256'], '父数据集指纹不符')


def audit(root, decode_all_images=False):
    counts, decoded = {}, set()
    train_states, train_actions = [], []
    maximum_error = 0.0
    for split in ('train', 'validation', 'test'):
        dataset = TeacherTrajectoryDataset(root, split)
        config = dataset.manifest['config']
        artifacts = dataset.manifest['artifacts']
        # Includes quality reports and robot snapshot, not just the split used here.
        for name, fingerprint in artifacts.items():
            checked_file(dataset.root, name, fingerprint)
        robot = json.loads(checked_file(dataset.root, 'robot_snapshot.json', artifacts['robot_snapshot.json']))
        step = 1_000_000_000 // config['grid_hz']
        offsets = np.arange(1, config['horizon_steps'] + 1, dtype=np.int64) * step
        require(np.allclose(dataset.manifest['future_offsets_s'], offsets / 1e9), '未来偏移配置不一致')
        per_episode = Counter()
        current_id = None
        for index, sample in enumerate(dataset.samples):
            episode_id = sample['episode_id']
            if episode_id != current_id:
                rows = [json.loads(line) for line in (dataset.source / episode_id / 'frames.jsonl').read_text().splitlines() if line.strip()]
                times = np.array([r['timing']['teacher_read_end_ns'] for r in rows], dtype=np.int64)
                prepared = np.array([r['timing']['prepared_ns'] for r in rows], dtype=np.int64)
                q = np.array([r['observation']['state'] for r in rows], dtype=np.float64)
                source_robot = json.loads((dataset.source / episode_id / 'robot_config.json').read_text())
                check_calibration_provenance(dataset, source_robot)
                if robot['joints'][4].get('rotation_mode') == 'continuous_modulo':
                    require(np.all(np.abs(np.diff(q[:, 4])) < 2048), 'ID5标签跨零分支未经处理')
                valid_positions = np.array([not bounds_reasons(position, robot) for position in q])
                current_id = episode_id
            anchor = sample['anchor_ns']
            observed = sample['source_frame_index']
            require(anchor == int(prepared[0]) + sample['grid_index'] * step, '锚点不是声明的固定网格')
            require(prepared[observed] <= anchor and (observed == len(rows) - 1 or prepared[observed + 1] > anchor), '观测使用未来数据或不是最近可用帧')
            require(sample['state_read_end_ns'] == times[observed], '状态时间戳与源记录不同')
            require(0 <= anchor - times[observed] <= config['max_observation_age_ms'] * 1e6, '状态过期')
            targets = anchor + offsets
            require(targets[-1] <= times[-1], '未来标签跨出episode')
            hi = np.searchsorted(times, targets, side='left')
            lo = np.maximum(hi - 1, 0)
            require(np.array_equal(sample['target_bracket_indices'], np.stack((lo, hi), axis=1)), '标签来源索引不符')
            require(valid_positions[observed:int(hi[-1]) + 1].all(), '窗口含越界源位置')
            require(np.all(np.diff(times[observed:int(hi[-1]) + 1]) <= config['max_source_gap_ms'] * 1e6), '窗口跨源时间缺口')
            expected = np.column_stack([np.interp(targets, times, q[:, axis]) for axis in range(6)])
            action = np.asarray(sample['future_reference_rad'])
            state = np.asarray(sample['observation']['reference_state_rad'])
            require(action.shape == (config['horizon_steps'], 6) and state.shape == (6,), '张量维度错误')
            require(np.allclose(state, reference_rad(q[observed], robot), atol=1e-10, rtol=0), '状态坐标错误')
            error = float(np.max(np.abs(action - reference_rad(expected, robot))))
            maximum_error = max(maximum_error, error)
            require(error < 1e-9, '标签插值或标定映射不符')
            arrivals = []
            for channel, image in sample['observation']['images'].items():
                transform = config['camera_channels'][channel]
                require(image['source_name'] == transform['source_name'] and image['rotation_clockwise_deg'] == transform['rotation_clockwise_deg'], '通道或旋转不一致')
                source_image = rows[observed]['observation']['images'][image['source_name']]
                require(image['path'] == source_image['path'] and image['arrival_ns'] == source_image['arrival_ns'], '图像引用与源记录不符')
                age = anchor - image['arrival_ns']
                require(0 <= age <= config['max_image_age_ms'] * 1e6 and abs(age / 1e6 - image['age_ms']) < 1e-8, '图像来自未来或帧龄不符')
                arrivals.append(image['arrival_ns'])
                key = (episode_id, channel, image['path'])
                if decode_all_images and key not in decoded:
                    dataset._image(sample, channel)
                    decoded.add(key)
            require(max(arrivals) - min(arrivals) <= config['max_camera_skew_ms'] * 1e6, '双路时间差超限')
            if split == 'train':
                train_states.append(state)
                train_actions.append(action)
            per_episode[episode_id] += 1
        # A model-format smoke read per split; not an evaluation of a trained policy.
        smoke = dataset[len(dataset) // 2]
        require(smoke['action'].shape == (config['horizon_steps'], 6), '加载器动作形状异常')
        for channel in ('workspace', 'wrist'):
            image = smoke['observation.images.' + channel]
            require(image.shape == (3, *config['image_size_hw']) and image.dtype == np.float32, '加载器图像格式异常')
            require(float(image.min()) >= 0 and float(image.max()) <= 1, '图像像素范围异常')
        counts[split] = {'episodes': len(per_episode), 'windows': len(dataset)}
        if split == 'train':
            normalization = dataset.stats
    require(normalization['computed_from'] == 'train_only_retained_windows', '归一化来源声明异常')
    for key, values in (('state', train_states), ('action', train_actions)):
        values = np.asarray(values).reshape(-1, 6)
        stats = normalization[key]
        require(stats['count'] == len(values), '统计样本数不一致')
        require(np.allclose(stats['mean'], values.mean(axis=0), atol=1e-10, rtol=0), '均值并非仅来自训练集')
        std = np.maximum(values.std(axis=0), config['minimum_normalization_std_rad'])
        require(np.allclose(stats['std'], std, atol=1e-10, rtol=0), '标准差并非仅来自训练集')
    return {'passed': True, 'splits': counts, 'all_window_labels_checked': True,
            'maximum_label_error_rad': maximum_error, 'decoded_export_image_references': len(decoded),
            'training_performed': False, 'hardware_accessed': False,
            'note': '离线结构与标签核验，不证明真实抓取成功或安全部署'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', nargs='?', type=Path, default=ROOT / 'datasets/teacher_bc_v1')
    parser.add_argument('--decode-all-images', action='store_true')
    args = parser.parse_args()
    try:
        result = audit(args.dataset, args.decode_all_images)
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        parser.exit(1, f'数据集核验失败：{exc}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
