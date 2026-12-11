#!/usr/bin/env python3
"""Bounded offline ACT training/inference smoke test; no hardware or test split.

Uses the real pinned LeRobot ACTPolicy, full default transformer dimensions,
ImageNet ResNet18, 16 explicit future reference steps and one-step replanning.
Not a full training run and not a deployable checkpoint.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import random
import resource
import shutil
import time

import numpy as np

from lerobot_teacher_adapter import ExplicitFutureACTDataset, CAMERAS, offline_cache, ROOT
from prepare_teacher_dataset import digest, json_write, require


def prepare_batch(rows, stats, device, *, targets):
    """Same normalization for train/inference; never pass future labels to infer."""
    import torch
    batch = {}
    for camera in CAMERAS:
        key = f'observation.images.{camera}'
        images = torch.stack([torch.as_tensor(row[key]) for row in rows]).float()
        require(images.ndim == 4 and images.shape[1] == 3, '原生图像需为RGB BCHW')
        require(bool(torch.isfinite(images).all()) and float(images.min()) >= 0 and float(images.max()) <= 1, '原生图像不在[0,1]')
        mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
        std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
        batch[key] = ((images - mean) / std).to(device)
    state = torch.stack([torch.as_tensor(row['observation.state']) for row in rows]).float()
    batch['observation.state'] = ((state - torch.tensor(stats['state']['mean'])) / torch.tensor(stats['state']['std'])).to(device)
    if targets:
        action = torch.stack([torch.as_tensor(row['action']) for row in rows]).float()
        batch['action'] = ((action - torch.tensor(stats['action']['mean'])) / torch.tensor(stats['action']['std'])).to(device)
        batch['action_is_pad'] = torch.stack([row['action_is_pad'] for row in rows]).to(device)
    require(all(bool(x.isfinite().all()) for x in batch.values()), '非有限模型输入')
    return batch


def validate_settings(cfg):
    require(cfg['schema_version'] == 1 and cfg['deployment_ready'] is False, '配置版本或离线边界异常')
    for key, low, high in (('steps', 1, 200), ('batch_size', 1, 8), ('train_samples', 2, 64),
                           ('validation_samples', 1, 64), ('warmup', 1, 20), ('inference_repeats', 5, 100)):
        require(type(cfg[key]) is int and low <= cfg[key] <= high, f'{key}超出小批量测试预算')
    require(cfg['batch_size'] <= cfg['train_samples'], 'batch不能超过小样本数')
    require(cfg['device'] in ('mps', 'cpu'), '本机测试只允许显式MPS或CPU，不静默回退')
    require(type(cfg['threads']) is int and 1 <= cfg['threads'] <= 12, '线程数无效')
    require(type(cfg['learning_rate']) in (int, float) and math.isfinite(cfg['learning_rate'])
            and 0 < cfg['learning_rate'] <= 1e-3, '小批量测试学习率无效')


def synchronize(device):
    if device == 'mps':
        import torch
        torch.mps.synchronize()


def latency_summary(values):
    return dict(zip(('min_ms', 'median_ms', 'p95_ms', 'p99_ms', 'max_ms'),
                    map(float, np.percentile(values, [0, 50, 95, 99, 100]))))


def run(cfg, dataset_path, output):
    validate_settings(cfg)
    offline_cache()
    import torch
    import draccus
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    require(cfg['device'] != 'mps' or torch.backends.mps.is_available(), '当前进程无法访问MPS，拒绝静默回退CPU')
    require((ROOT / '.cache-act/torch/hub/checkpoints/resnet18-f37072fd.pth').is_file(),
            '缺少ImageNet ResNet18缓存；请先显式运行cache_act_backbone.py下载，不在离线训练中联网')
    output, dataset_path = Path(output).resolve(), Path(dataset_path).resolve()
    require(not output.exists(), '测试输出已存在，禁止覆盖')
    torch.set_num_threads(cfg['threads'])
    torch.manual_seed(cfg['seed']); random.seed(cfg['seed']); np.random.seed(cfg['seed'])
    train = ExplicitFutureACTDataset(dataset_path, 'train')
    validation = ExplicitFutureACTDataset(dataset_path, 'validation', verify=False)
    n = min(cfg['train_samples'], len(train))
    indices = np.linspace(0, len(train) - 1, n, dtype=int).tolist()
    val_indices = np.linspace(0, len(validation) - 1, min(cfg['validation_samples'], len(validation)), dtype=int).tolist()
    rows = [train[i] for i in indices]
    shape = tuple(rows[0]['observation.images.workspace'].shape)
    h = train.manifest['horizon_steps']
    act_config = ACTConfig(device=cfg['device'], chunk_size=h, n_action_steps=1,
        input_features={'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(6,)),
                        **{f'observation.images.{c}': PolicyFeature(type=FeatureType.VISUAL, shape=shape) for c in CAMERAS}},
        output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
        optimizer_lr=cfg['learning_rate'], optimizer_lr_backbone=cfg['learning_rate'])
    policy = ACTPolicy(act_config).to(cfg['device'])
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=cfg['learning_rate'], weight_decay=1e-4)
    stats = train.stats
    output.mkdir(parents=True)
    start = time.monotonic()
    manifest_hash = digest(dataset_path / 'adaptation.json')
    setting = {'settings': cfg, 'dataset': str(dataset_path), 'adaptation_sha256': manifest_hash,
               'source_dataset_sha256': train.manifest['source_dataset_sha256'],
               'policy': draccus.encode(act_config), 'parameter_count': sum(p.numel() for p in policy.parameters()),
               'packages': {p: importlib.metadata.version(p) for p in ('lerobot', 'torch', 'torchvision', 'numpy', 'datasets', 'pyarrow')},
               'platform': platform.platform(), 'train_indices': indices, 'validation_indices': val_indices,
               'normalization': stats, 'rgb_normalization': 'fixed_ImageNet_mean_std',
               'test_split_used': False, 'hardware_accessed': False, 'deployment_ready': False,
               'smoke_only': True, 'backbone_sha256': digest(ROOT / '.cache-act/torch/hub/checkpoints/resnet18-f37072fd.pth')}
    json_write(output / 'run_config.json', setting)

    def evaluate_rows(selected, dataset):
        model_rows = [dataset[i] for i in selected]
        # Inference batch contains NO future action, mask, timestamps or target images.
        observation = prepare_batch(model_rows, stats, cfg['device'], targets=False)
        with torch.no_grad():
            normalized = policy.predict_action_chunk(observation).cpu()
        predicted = normalized.numpy() * np.asarray(stats['action']['std']) + np.asarray(stats['action']['mean'])
        actual = np.stack([r['action'].numpy() for r in model_rows])
        current = np.stack([r['observation.state'].numpy() for r in model_rows])
        error = np.abs(predicted - actual) * 180 / np.pi
        return {'mae_deg': float(error.mean()), 'first_step_mae_deg': float(error[:, 0].mean()),
                'hold_mae_deg': float((np.abs(current[:, None, :] - actual) * 180 / np.pi).mean()),
                'windows': len(selected)}, predicted

    history = []
    try:
        initial, _ = evaluate_rows(indices, train)
        first_parameter = next(policy.parameters()).detach().cpu().clone()
        for step in range(cfg['steps']):
            chosen = [rows[(step * cfg['batch_size'] + i) % n] for i in range(cfg['batch_size'])]
            synchronize(cfg['device']); tick = time.perf_counter()
            batch = prepare_batch(chosen, stats, cfg['device'], targets=True)
            policy.train(); optimizer.zero_grad(set_to_none=True)
            loss, details = policy(batch)
            require(bool(torch.isfinite(loss)), 'ACT出现非有限loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            require(bool(torch.isfinite(norm)), 'ACT梯度非有限')
            optimizer.step(); synchronize(cfg['device'])
            history.append({'step': step+1, 'loss': float(loss.detach().cpu()),
                            **{k: float(v) for k, v in details.items()},
                            'gradient_norm_before_clip': float(norm.detach().cpu()),
                            'elapsed_s': time.perf_counter() - tick})
            if step == 0 or (step+1) % 10 == 0:
                print(f'ACT step {step+1}/{cfg["steps"]}: {history[-1]}', flush=True)
        require(not torch.equal(first_parameter, next(policy.parameters()).detach().cpu()), 'ACT参数没有更新')
        final, _ = evaluate_rows(indices, train)
        val_metrics, val_prediction = evaluate_rows(val_indices, validation)
        json_write(output / 'history.json', history)
        policy.save_pretrained(output / 'checkpoint')
        checkpoint = output / 'checkpoint/model.safetensors'
        json_write(output / 'checkpoint/LOCAL_OFFLINE_ONLY.json', {
            'smoke_only': True, 'deployment_ready': False, 'hardware_accessed': False,
            'action_delivery': 'derived_teacher_future_reference_NOT_sent_command',
            'future_offsets_s': train.manifest['future_offsets_s'],
            'normalization': stats, 'dataset_adaptation_sha256': manifest_hash,
            'robot_snapshot': json.loads((dataset_path / 'source_robot_snapshot.json').read_text()),
            'checkpoint_sha256': digest(checkpoint)})
        # Reload with no pretrained download: checkpoint includes the learned backbone.
        reload_config = ACTConfig.from_pretrained(output / 'checkpoint')
        reload_config.pretrained_backbone_weights = None
        from safetensors.torch import load_file
        reloaded = ACTPolicy(reload_config).to(cfg['device'])
        reloaded.load_state_dict(load_file(checkpoint, device='cpu'), strict=True)
        sample_row = validation[val_indices[0]]
        obs = prepare_batch([sample_row], stats, cfg['device'], targets=False)
        with torch.no_grad():
            before = policy.predict_action_chunk(obs).cpu()
            after = reloaded.predict_action_chunk(obs).cpu()
        require(torch.allclose(before, after, atol=1e-6, rtol=1e-5), 'ACT检查点重载输出不一致')
        del reloaded, optimizer, first_parameter
        if cfg['device'] == 'mps': torch.mps.empty_cache()
        policy.reset()
        with torch.no_grad():
            for _ in range(cfg['warmup']): policy.select_action(obs)
            synchronize(cfg['device'])
            model_times, end_to_end = [], []
            for i in range(cfg['inference_repeats']):
                synchronize(cfg['device']); tick = time.perf_counter()
                result = policy.select_action(obs)
                synchronize(cfg['device']); model_times.append((time.perf_counter()-tick)*1000)
                require(result.shape == (1, 6) and bool(torch.isfinite(result).all()), 'ACT单步推理无效')
                synchronize(cfg['device']); tick = time.perf_counter()
                fresh = validation[val_indices[i % len(val_indices)]]
                observed = prepare_batch([fresh], stats, cfg['device'], targets=False)
                action = policy.select_action(observed).cpu().numpy()
                _ = action * np.asarray(stats['action']['std']) + np.asarray(stats['action']['mean'])
                synchronize(cfg['device']); end_to_end.append((time.perf_counter()-tick)*1000)
        memory = {'process_peak_rss_gib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3}
        if cfg['device'] == 'mps':
            memory.update(mps_current_allocated_gib=torch.mps.current_allocated_memory()/1024**3,
                          mps_driver_allocated_gib=torch.mps.driver_allocated_memory()/1024**3)
        result = {'passed': True, 'smoke_only': True, 'deployment_ready': False,
                  'optimizer_steps': len(history), 'batch_size': cfg['batch_size'], 'device': cfg['device'],
                  'parameter_count': setting['parameter_count'], 'elapsed_s': time.monotonic()-start,
                  'train_initial': initial, 'train_final': final, 'small_validation_diagnostic': val_metrics,
                  'training_step_ms': latency_summary([x['elapsed_s']*1000 for x in history]),
                  'inference_model_only': latency_summary(model_times), 'inference_with_local_decode': latency_summary(end_to_end),
                  'inference_repeats': cfg['inference_repeats'], 'memory': memory,
                  'checkpoint_reloaded_output_matches': True, 'checkpoint_sha256': digest(checkpoint),
                  'inference_inputs': sorted(obs), 'test_split_used': False, 'hardware_accessed': False,
                  'network_access_during_test': False,
                  'note': '小批量梯度/重载/推理兼容性检查，不是全量收敛、抓取成功率或实时执行验收；延迟不含实机相机/串口'}
        np.savez_compressed(output / 'small_validation_prediction.npz', prediction_rad=val_prediction, indices=val_indices)
        json_write(output / 'result.json', result)
        for filename in ('test_act_local.py', 'lerobot_teacher_adapter.py'):
            shutil.copyfile(Path(__file__).with_name(filename), output / filename)
        require(digest(dataset_path / 'adaptation.json') == manifest_hash, '测试期间数据集清单改变')
        return result
    except BaseException as exc:
        json_write(output / 'failed.json', {'error': repr(exc), 'steps_completed': len(history), 'deployment_ready': False})
        if history: json_write(output / 'history.json', history)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/act_local_smoke.json')
    parser.add_argument('--dataset', type=Path, default=ROOT / 'datasets/teacher_lerobot_v1')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(json.loads(args.config.read_text()), args.dataset, args.output), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
