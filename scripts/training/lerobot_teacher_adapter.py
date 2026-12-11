#!/usr/bin/env python3
"""Local LeRobot v3 export and explicit-time ACT batches. No robot/network I/O.

The observations are irregular. NEVER use LeRobot's row-offset action sampler
on this dataset: every row already stores its own +50..800ms reference chunk.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from prepare_teacher_dataset import digest, json_write, require, SOURCE_SAMPLING
from teacher_dataset import TeacherTrajectoryDataset, checked_file

ROOT = Path(__file__).resolve().parents[2]
PINNED_LEROBOT = '0.7.1'
CAMERAS = ('workspace', 'wrist')
CHUNK = 'supervision.future_reference'
TARGET_TIMES = 'provenance.target_times_ns'
ANCHOR = 'provenance.anchor_ns'
SOURCE_INDEX = 'provenance.source_frame_index'
READ_END = 'provenance.state_read_end_ns'
ARRIVALS = 'provenance.camera_arrivals_ns'
SPLITS = ('train', 'validation', 'test')


def offline_cache():
    cache = ROOT / '.cache-act'
    for key, value in {'HF_HOME': str(cache / 'huggingface'),
                       'HF_DATASETS_CACHE': str(cache / 'datasets'),
                       'TORCH_HOME': str(cache / 'torch'),
                       'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
                       'HF_HUB_DISABLE_TELEMETRY': '1', 'TOKENIZERS_PARALLELISM': 'false'}.items():
        os.environ[key] = value


def native_class():
    require(importlib.metadata.version('lerobot') == PINNED_LEROBOT,
            f'请使用独立环境中的lerobot=={PINNED_LEROBOT}')
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    return LeRobotDataset


def numeric(dtype, shape, names=None):
    return {'dtype': dtype, 'shape': tuple(shape), 'names': names}


def feature_spec(height, width, horizon):
    joints = [f'id{i}_reference_rad' for i in range(1, 7)]
    return {'observation.state': numeric('float32', (6,), joints),
            'action': numeric('float32', (6,), joints),
            CHUNK: numeric('float32', (horizon, 6)),
            TARGET_TIMES: numeric('int64', (horizon,)), ANCHOR: numeric('int64', (1,)),
            SOURCE_INDEX: numeric('int64', (1,)), READ_END: numeric('int64', (1,)),
            ARRIVALS: numeric('int64', (2,)),
            **{f'observation.images.{c}': {'dtype': 'image', 'shape': (height, width, 3),
                                         'names': ['height', 'width', 'channels']} for c in CAMERAS}}


def explicit_targets(sample, horizon, step_ns):
    """Validate time identity independently of neighboring retained rows."""
    require(type(sample['anchor_ns']) is int, '锚点需为整数纳秒')
    expected = sample['anchor_ns'] + np.arange(1, horizon + 1, dtype=np.int64) * step_ns
    require(sample['target_times_ns'] == expected.tolist(), '未来目标时间不符，不能用相邻行拼接动作')
    state = np.asarray(sample['observation']['reference_state_rad'], dtype=np.float32)
    future = np.asarray(sample['future_reference_rad'], dtype=np.float32)
    require(state.shape == (6,) and future.shape == (horizon, 6)
            and np.isfinite(state).all() and np.isfinite(future).all(), '参考状态/目标无效')
    return state, future, expected


def export(source, output):
    offline_cache()
    Native = native_class()
    from PIL import Image
    source, output = Path(source).resolve(), Path(output).resolve()
    require(not output.exists(), 'LeRobot输出已存在，禁止覆盖')
    require(not output.is_relative_to(source) and not source.is_relative_to(output), '源与输出目录不能互相包含')
    source_hash = digest(source / 'dataset.json')
    original = json.loads((source / 'dataset.json').read_text())
    require(original['schema_version'] == 2 and original['observation_sampling'] == SOURCE_SAMPLING,
            '只适配已修正实际观测锚点的V3数据')
    cfg = original['config']
    horizon, step_ns = cfg['horizon_steps'], 1_000_000_000 // cfg['grid_hz']
    height, width = cfg['image_size_hw']
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + '.building-', dir=output.parent))
    manifest = {'schema_version': 1, 'lerobot_version': PINNED_LEROBOT,
                'kind': 'lerobot_teacher_explicit_future_chunks', 'deployment_ready': False,
                'source_dataset_original_path': str(source), 'source_dataset_sha256': source_hash,
                'source_dataset_relative': os.path.relpath(source, output),
                'observation_state_role': original['observation_state_role'],
                'action_delivery': original['action_delivery'], 'future_offsets_s': original['future_offsets_s'],
                'horizon_steps': horizon, 'future_label_hz': cfg['grid_hz'],
                'timestamp_semantics': 'actual_source_anchor_seconds_since_original_episode_start_float32; exact_ns_in_provenance',
                'fps_metadata_semantics': 'future_label_nominal_hz_NOT_uniform_observation_rate',
                'action_semantics': 'first_future_reference_at_plus_50ms_NOT_sent_command',
                'act_training_target': CHUNK,
                'requires_explicit_chunk_adapter': True, 'delta_timestamps_must_be_none': True,
                'image_storage': 'lossless_png_embedded_in_parquet_no_video_resampling',
                'normalization': 'V3_train_only_state_and_all_future_targets; fixed_ImageNet_RGB_statistics',
                'splits': {}, 'exporter_sha256': digest(Path(__file__))}
    try:
        for name in ('dataset.json', 'normalization.json', 'robot_snapshot.json', 'split_episodes.json'):
            shutil.copyfile(source / name, staging / ('source_' + name))
        for split in SPLITS:
            reader = TeacherTrajectoryDataset(source, split, normalize=False)
            groups = OrderedDict()
            for i, sample in enumerate(reader.samples):
                groups.setdefault(sample['episode_id'], []).append((i, sample))
            repo_id = f'local/teacher_v3_{split}'
            native = Native.create(repo_id=repo_id, root=staging / split, fps=cfg['grid_hz'],
                                   features=feature_spec(height, width, horizon), use_videos=False,
                                   robot_type='custom_six_axis_teacher_reference_not_student_feedback')
            mappings = []
            try:
                for ep_index, (episode_id, samples) in enumerate(groups.items()):
                    # Public save_episode(episode_data=...) preserves real timestamps;
                    # add_frame() would manufacture frame_index/fps instead.
                    buffer = {key: [] for key in native.meta.features}
                    buffer.update(size=len(samples), task=[cfg['task']] * len(samples), episode_index=ep_index)
                    with tempfile.TemporaryDirectory(prefix='episode-images-', dir=staging) as images_dir:
                        for frame_index, (source_sample_index, sample) in enumerate(samples):
                            state, future, targets = explicit_targets(sample, horizon, step_ns)
                            buffer['frame_index'].append(frame_index)
                            buffer['timestamp'].append(sample['time_s'])
                            values = {'observation.state': state, 'action': future[0], CHUNK: future,
                                      TARGET_TIMES: targets, ANCHOR: np.array([sample['anchor_ns']], dtype=np.int64),
                                      SOURCE_INDEX: np.array([sample['source_frame_index']], dtype=np.int64),
                                      READ_END: np.array([sample['state_read_end_ns']], dtype=np.int64),
                                      ARRIVALS: np.array([sample['observation']['images'][c]['arrival_ns'] for c in CAMERAS], dtype=np.int64)}
                            for key, value in values.items():
                                buffer[key].append(value)
                            for camera in CAMERAS:
                                rgb = np.rint(reader._image(sample, camera).transpose(1, 2, 0) * 255).astype(np.uint8)
                                path = Path(images_dir) / f'{frame_index}_{camera}.png'
                                Image.fromarray(rgb).save(path)
                                buffer[f'observation.images.{camera}'].append(str(path))
                            mappings.append({'source_episode_id': episode_id, 'source_sample_index': source_sample_index,
                                             'source_frame_index': sample['source_frame_index'], 'anchor_ns': sample['anchor_ns'],
                                             'native_episode_index': ep_index, 'native_frame_index': frame_index})
                        native.save_episode(episode_data=buffer)
                    print(f'{split} [{ep_index+1}/{len(groups)}] {episode_id}: {len(samples)}', flush=True)
            finally:
                native.finalize()
            (staging / f'{split}_source_index.jsonl').write_text(''.join(json.dumps(x, separators=(',', ':')) + '\n' for x in mappings))
            manifest['splits'][split] = {'repo_id': repo_id, 'episodes': len(groups), 'windows': len(mappings)}
        require(digest(source / 'dataset.json') == source_hash, '转换期间V3清单改变')
        shutil.copyfile(Path(__file__), staging / 'adapter_source.py')
        manifest['artifacts'] = {str(p.relative_to(staging)): digest(p) for p in sorted(staging.rglob('*')) if p.is_file()}
        json_write(staging / 'adaptation.json', manifest)
        require(not output.exists(), '输出目录在转换期间被创建，停止')
        staging.rename(output)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)  # only the new staging tree owned by this invocation


class ExplicitFutureACTDataset:
    """Native LeRobot rows -> ACT batches, without row-offset temporal queries."""
    def __init__(self, root, split='train', verify=True):
        offline_cache()
        require(split in ('train', 'validation'), 'ACT小批量测试禁止加载留测集')
        self.root = Path(root).resolve()
        self.manifest = json.loads((self.root / 'adaptation.json').read_text())
        require(self.manifest['requires_explicit_chunk_adapter'] is True
                and self.manifest['delta_timestamps_must_be_none'] is True
                and self.manifest['deployment_ready'] is False, '适配语义/离线边界异常')
        artifacts = self.manifest['artifacts']
        if verify:
            for name, sha in artifacts.items():
                checked_file(self.root, name, sha)
        self.stats = json.loads(checked_file(self.root, 'source_normalization.json', artifacts['source_normalization.json']))
        require(self.stats['computed_from'] == 'train_only_retained_windows', '归一化不能混入验证或留测')
        self.native = native_class()(self.manifest['splits'][split]['repo_id'], root=self.root / split,
                                     delta_timestamps=None, video_backend='pyav')
        require(self.native.delta_timestamps is None, '禁止按相邻保留行生成未来标签')
        require(len(self.native) == self.manifest['splits'][split]['windows'], '原生数据行数不符')
        self.split = split

    def __len__(self):
        return len(self.native)

    def __getitem__(self, index):
        import torch
        row = self.native[index]
        h = self.manifest['horizon_steps']
        action = row[CHUNK].reshape(h, 6)
        require(torch.equal(row['action'], action[0]), '原生action不是本窗口首个未来参考目标')
        return {'observation.state': row['observation.state'],
                **{f'observation.images.{c}': row[f'observation.images.{c}'] for c in CAMERAS},
                'action': action, 'action_is_pad': torch.zeros(h, dtype=torch.bool)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'datasets/teacher_bc_v3')
    parser.add_argument('--output', type=Path, default=ROOT / 'datasets/teacher_lerobot_v1')
    args = parser.parse_args()
    result = export(args.source, args.output)
    print(json.dumps(result['splits'], ensure_ascii=False, indent=2))
    print('仅本地数据适配；ACT必须读取显式未来块，不可直接使用默认delta_timestamps采样。')


if __name__ == '__main__':
    main()
