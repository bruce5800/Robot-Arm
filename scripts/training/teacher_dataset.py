#!/usr/bin/env python3
"""Read the immutable local derived dataset as numpy samples (no torch/hardware).

Compatible with a map-style training loader. Image transforms are applied here,
not to source files. The source state is a teacher reference, not student feedback.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import numpy as np


def checked_file(root, relative, expected_hash):
    root = Path(root).resolve()
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError('必须使用相对文件引用')
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'文件路径越界或缺失：{relative}')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f'文件内容已改变：{path}')
    return raw


class TeacherTrajectoryDataset:
    def __init__(self, root, split='train', *, normalize=True, image_cache_size=32):
        if split not in ('train', 'validation', 'test'):
            raise ValueError('split必须为train、validation或test')
        self.root = Path(root).resolve()
        self.manifest = json.loads((self.root / 'dataset.json').read_text())
        if self.manifest.get('schema_version') not in (1, 2) or self.manifest.get('kind') != 'derived_teacher_future_trajectory':
            raise ValueError('不支持的数据集格式')
        if self.manifest['schema_version'] == 2 and (
                self.manifest.get('observation_sampling') != 'each_source_prepared_once'
                or self.manifest['config'].get('observation_sampling') != 'each_source_prepared_once'):
            raise ValueError('V3实际观测锚点声明不一致')
        if self.manifest.get('deployment_ready') is not False:
            raise ValueError('派生数据不得声明部署已验证')
        self.source = (self.root / self.manifest['source_root_relative']).resolve()
        artifacts = self.manifest['artifacts']
        for name, fingerprint in artifacts.items():
            checked_file(self.root, name, fingerprint)
        self.samples = [json.loads(line) for line in checked_file(self.root, f'{split}.jsonl', artifacts[f'{split}.jsonl']).decode().splitlines() if line.strip()]
        self.stats = json.loads(checked_file(self.root, 'normalization.json', artifacts['normalization.json']))
        splits = json.loads(checked_file(self.root, 'split_episodes.json', artifacts['split_episodes.json']))
        if any(set(splits[a]) & set(splits[b]) for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test'))):
            raise ValueError('episode跨集合泄漏')
        allowed = set(splits[split])
        if any(sample['episode_id'] not in allowed for sample in self.samples):
            raise ValueError('样本不属于声明的episode划分')
        if self.manifest['schema_version'] == 2:
            previous = {}
            for sample in self.samples:
                source_index = sample['source_frame_index']
                if (type(source_index) is not int or source_index < 0
                        or sample.get('anchor_index') != source_index
                        or source_index <= previous.get(sample['episode_id'], -1)
                        or 'grid_index' in sample):
                    raise ValueError('实际观测锚点重复、乱序或被误标为固定网格')
                previous[sample['episode_id']] = source_index
        for episode_id in allowed:
            if Path(episode_id).name != episode_id:
                raise ValueError('episode路径无效')
            episode_path = self.source / episode_id
            if episode_path.is_symlink():
                raise ValueError('episode来源不能为软链接')
            for name, hash_value in self.manifest['source_fingerprints'][episode_id].items():
                checked_file(episode_path, name, hash_value)
        self.normalize = normalize
        self.image_cache_size = max(0, int(image_cache_size))
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.samples)

    def _image(self, sample, channel):
        import cv2
        image = sample['observation']['images'][channel]
        key = (sample['episode_id'], image['path'], image['sha256'], image['rotation_clockwise_deg'])
        if key not in self.cache:
            raw = checked_file(self.source / sample['episode_id'], image['path'], image['sha256'])
            frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError('图像无法解码')
            rotation = image['rotation_clockwise_deg']
            if rotation not in (0, 90, 180, 270):
                raise ValueError('旋转参数无效')
            if rotation:
                frame = np.rot90(frame, -rotation // 90)
            h, w = self.manifest['config']['image_size_hw']
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
            frame = np.ascontiguousarray(frame[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255
            if not self.image_cache_size:
                return frame
            self.cache[key] = frame
            while len(self.cache) > self.image_cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key].copy()

    def __getitem__(self, index):
        sample = self.samples[index]
        reference = np.array(sample['observation']['reference_state_rad'], dtype=np.float32)
        action = np.array(sample['future_reference_rad'], dtype=np.float32)
        if self.normalize:
            reference = (reference - np.asarray(self.stats['state']['mean'], dtype=np.float32)) / np.asarray(self.stats['state']['std'], dtype=np.float32)
            action = (action - np.asarray(self.stats['action']['mean'], dtype=np.float32)) / np.asarray(self.stats['action']['std'], dtype=np.float32)
        item = {'observation.images.workspace': self._image(sample, 'workspace'),
                'observation.images.wrist': self._image(sample, 'wrist'),
                'observation.reference_state': reference, 'action': action,
                'episode_id': sample['episode_id'],
                'anchor_index': sample.get('anchor_index', sample.get('grid_index')),
                'source_frame_index': sample['source_frame_index'], 'anchor_ns': sample['anchor_ns']}
        if 'grid_index' in sample:
            item['grid_index'] = sample['grid_index']
        return item

    def denormalize_action(self, action):
        action = np.asarray(action, dtype=np.float32)
        if not self.normalize:
            return action
        return action * np.asarray(self.stats['action']['std'], dtype=np.float32) + np.asarray(self.stats['action']['mean'], dtype=np.float32)
