#!/usr/bin/env python3
"""Compare local native LeRobot rows against immutable V3, no model/test scoring."""
import argparse
import json
from pathlib import Path

import numpy as np

from lerobot_teacher_adapter import (ROOT, SPLITS, CAMERAS, native_class, offline_cache, CHUNK,
                                    ANCHOR, TARGET_TIMES, SOURCE_INDEX, READ_END, ARRIVALS)
from teacher_dataset import TeacherTrajectoryDataset, checked_file
from prepare_teacher_dataset import digest, require


def audit(root, all_images=False):
    offline_cache()
    root = Path(root).resolve()
    manifest = json.loads((root / 'adaptation.json').read_text())
    require(manifest['requires_explicit_chunk_adapter'] is True
            and manifest['delta_timestamps_must_be_none'] is True and manifest['deployment_ready'] is False,
            '时间采样/离线语义错误')
    for name, sha in manifest['artifacts'].items():
        checked_file(root, name, sha)
    source = (root / manifest['source_dataset_relative']).resolve()
    require(digest(source / 'dataset.json') == manifest['source_dataset_sha256'], 'V3源清单改变')
    for name in ('dataset.json', 'normalization.json', 'robot_snapshot.json', 'split_episodes.json'):
        require((root / ('source_' + name)).read_bytes() == (source / name).read_bytes(), f'来源副本不符：{name}')
    results = {}
    for split in SPLITS:
        original = TeacherTrajectoryDataset(source, split, normalize=False)
        info = manifest['splits'][split]
        native = native_class()(info['repo_id'], root=root / split, delta_timestamps=None, video_backend='pyav')
        require(native.num_episodes == info['episodes'] and len(native) == len(original) == info['windows'], '原生划分/帧数不符')
        mapping = [json.loads(line) for line in (root / f'{split}_source_index.jsonl').read_text().splitlines()]
        require(len(mapping) == len(original), '来源索引长度错误')
        # Numeric comparison does not decode PNGs unnecessarily.
        numeric = native.hf_dataset.select_columns(['observation.state', 'action', CHUNK, TARGET_TIMES,
                                                    ANCHOR, SOURCE_INDEX, READ_END, ARRIVALS,
                                                    'timestamp', 'episode_index', 'frame_index'])
        images_checked = 0
        max_quantization_error = 0.0
        for i, sample in enumerate(original.samples):
            row, index = numeric[i], mapping[i]
            def array(key):
                value = row[key]
                return value.numpy() if hasattr(value, 'numpy') else np.asarray(value)
            require(index['source_sample_index'] == i and index['source_episode_id'] == sample['episode_id']
                    and index['anchor_ns'] == sample['anchor_ns']
                    and index['source_frame_index'] == sample['source_frame_index'], '来源索引发生拼接/错位')
            require(int(array('episode_index')) == index['native_episode_index']
                    and int(array('frame_index')) == index['native_frame_index'], '原生episode/帧索引不符')
            for key, expected in ((ANCHOR, [sample['anchor_ns']]),
                                  (SOURCE_INDEX, [sample['source_frame_index']]),
                                  (READ_END, [sample['state_read_end_ns']]),
                                  (TARGET_TIMES, sample['target_times_ns']),
                                  (ARRIVALS, [sample['observation']['images'][c]['arrival_ns'] for c in CAMERAS])):
                require(np.array_equal(array(key).reshape(-1), expected), f'纳秒时间/索引丢失：{key}')
            require(float(array('timestamp')) == float(np.float32(sample['time_s'])), '原生timestamp被替换成帧号/fps')
            future = np.asarray(sample['future_reference_rad'], dtype=np.float32)
            require(np.array_equal(array(CHUNK), future) and np.array_equal(array('action'), future[0]), '未来块或首步参考目标变化')
            max_quantization_error = max(max_quantization_error, float(np.max(np.abs(
                array(CHUNK).astype(np.float64) - np.asarray(sample['future_reference_rad'], dtype=np.float64)))))
            require(np.array_equal(array('observation.state'), np.asarray(sample['observation']['reference_state_rad'], dtype=np.float32)), '参考状态变化')
            if all_images or index['native_frame_index'] == 0:
                decoded = native[i]
                for camera in CAMERAS:
                    expected = original._image(sample, camera)
                    require(np.allclose(decoded[f'observation.images.{camera}'].numpy(), expected, atol=1e-7, rtol=0), '图像通道/旋转/像素变化')
                    images_checked += 1
        results[split] = {'episodes': info['episodes'], 'windows': len(original), 'images_checked': images_checked,
                          'max_float32_label_quantization_error_rad': max_quantization_error}
        print(f'Native adapter audit {split}: {results[split]}', flush=True)
    return {'passed': True, 'splits': results, 'all_numeric_rows_compared': True,
            'all_images_compared': all_images, 'actual_timestamps_preserved': True,
            'teacher_reference_not_sent_actions': True, 'training_performed': False,
            'model_test_split_evaluated': False, 'hardware_accessed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', nargs='?', type=Path, default=ROOT / 'datasets/teacher_lerobot_v1')
    parser.add_argument('--all-images', action='store_true')
    args = parser.parse_args()
    print(json.dumps(audit(args.dataset, args.all_images), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
