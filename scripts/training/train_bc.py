#!/usr/bin/env python3
"""Offline future-trajectory BC. Defaults to a small TRAIN-only overfit check.

No serial/camera imports, motion deployment, network calls or pretrained downloads.
Formal training uses validation for checkpoint selection and never opens test.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import time
import uuid
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from bc_model import FutureChunkBC
from teacher_dataset import TeacherTrajectoryDataset

ROOT = Path(__file__).resolve().parents[2]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def device_for(name):
    require(name in ('auto', 'cpu', 'mps', 'cuda'), '设备需为auto/cpu/mps/cuda')
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    require(name != 'mps' or torch.backends.mps.is_available(), 'MPS不可用，不静默切换设备')
    require(name != 'cuda' or torch.cuda.is_available(), 'CUDA不可用，不静默切换设备')
    return torch.device(name)


def validate_settings(config):
    require(config.get('schema_version') == 1 and config.get('deployment_ready') is False, '配置版本无效，离线训练不能声明可部署')
    require(config.get('mode') in ('overfit', 'train'), 'mode必须为overfit或train')
    for key in ('seed', 'threads', 'epochs', 'batch_size', 'overfit_samples', 'overfit_steps'):
        require(type(config.get(key)) is int and config[key] > 0, f'{key}必须为正整数')
    require(config['threads'] <= 32 and config['batch_size'] <= 256, '线程/批大小超出本地基线限制')
    for key in ('learning_rate', 'weight_decay', 'overfit_max_loss_ratio'):
        value = config.get(key)
        require(type(value) in (float, int) and math.isfinite(value) and value >= 0, f'{key}必须为非负有限数')
    require(0 < config['learning_rate'] <= .1 and 0 < config['overfit_max_loss_ratio'] < 1, '学习率或过拟合检查阈值无效')


def batch_to_device(batch, device):
    keys = ('observation.images.workspace', 'observation.images.wrist', 'observation.reference_state', 'action')
    return [torch.as_tensor(batch[key], dtype=torch.float32, device=device) for key in keys]


def predict(model, batch, device):
    workspace, wrist, state, target = batch_to_device(batch, device)
    return model(workspace, wrist, state), target


def checkpoint(model, dataset, output, *, mode, step, epoch, metrics):
    robot = json.loads((dataset.root / 'robot_snapshot.json').read_text())
    value = {'schema_version': 1, 'model_type': 'dual_cnn_future_chunk_bc',
             'model_spec': {'horizon': model.horizon},
             'model_state': {name: weight.detach().cpu().clone() for name, weight in model.state_dict().items()},
             'dataset_manifest_sha256': fingerprint(dataset.root / 'dataset.json'),
             'normalization': dataset.stats, 'robot_snapshot': robot,
             'image_channels': dataset.manifest['config']['camera_channels'],
             'image_size_hw': dataset.manifest['config']['image_size_hw'],
             'future_offsets_s': dataset.manifest['future_offsets_s'],
             'observation_state_role': dataset.manifest['observation_state_role'],
             'action_delivery': 'derived_future_reference_NOT_sent_commands',
             'epoch': epoch, 'global_step': step, 'metrics': metrics, 'torch_version': str(torch.__version__),
             'smoke_only': mode == 'overfit', 'deployment_ready': False}
    temporary = Path(output).with_suffix('.writing')
    torch.save(value, temporary)
    temporary.replace(output)


@torch.no_grad()
def evaluate(model, dataset, device, batch_size):
    model.eval()
    predicted, expected, hold = [], [], []
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0):
        output, target = predict(model, batch, device)
        predicted.append(output.cpu().numpy())
        expected.append(target.cpu().numpy())
        normalized_state = batch['observation.reference_state'].numpy()
        state = normalized_state * np.asarray(dataset.stats['state']['std']) + np.asarray(dataset.stats['state']['mean'])
        hold.append(np.repeat(state[:, None, :], model.horizon, axis=1))
    p, y, held = np.concatenate(predicted), np.concatenate(expected), np.concatenate(hold)
    error_rad = dataset.denormalize_action(p) - dataset.denormalize_action(y)
    abs_deg = np.abs(error_rad) * 180 / np.pi
    hold_error = np.abs(held - dataset.denormalize_action(y)) * 180 / np.pi
    return {'normalized_mse': float(np.mean((p - y) ** 2)), 'mean_absolute_error_deg': float(abs_deg.mean()),
            'per_joint_mae_deg': abs_deg.mean(axis=(0, 1)).tolist(),
            'first_future_step_mae_deg': float(abs_deg[:, 0].mean()),
            'last_future_step_mae_deg': float(abs_deg[:, -1].mean()),
            'hold_current_reference_baseline_mae_deg': float(hold_error.mean()), 'windows': len(dataset)}


def run(config, dataset_path, output):
    validate_settings(config)
    output, dataset_path = Path(output).resolve(), Path(dataset_path).resolve()
    require(not output.exists(), '训练输出已存在，禁止覆盖；请指定新的目录')
    train = TeacherTrajectoryDataset(dataset_path, 'train')
    require(not output.is_relative_to(train.root) and not output.is_relative_to(train.source), '训练输出不能写入派生或原始数据目录')
    device = device_for(config['device'])
    torch.set_num_threads(config['threads'])
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    model = FutureChunkBC(train.manifest['config']['horizon_steps']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    loss_fn = nn.MSELoss()
    output.mkdir(parents=True)
    write_json(output / 'run_config.json', {'settings': config, 'dataset': str(train.root),
               'dataset_manifest_sha256': fingerprint(train.root / 'dataset.json'),
               'device': str(device), 'platform': platform.platform(), 'torch_version': str(torch.__version__),
               'numpy_version': str(np.__version__), 'parameter_count': sum(p.numel() for p in model.parameters()),
               'deployment_ready': False, 'hardware_accessed': False, 'test_split_used': False,
               'trainer_sha256': fingerprint(Path(__file__)), 'model_code_sha256': fingerprint(Path(__file__).with_name('bc_model.py'))})
    start = time.monotonic()
    print(f'Mode={config["mode"]} device={device} train_windows={len(train)} output={output}', flush=True)
    try:
        if config['mode'] == 'overfit':
            count = min(config['overfit_samples'], len(train))
            indices = np.linspace(0, len(train) - 1, count, dtype=int).tolist()
            samples = [train[i] for i in indices]
            batch = {key: np.stack([sample[key] for sample in samples]) for key in
                     ('observation.images.workspace', 'observation.images.wrist', 'observation.reference_state', 'action')}
            write_json(output / 'overfit_selection.json', [
                {'index': i, 'episode_id': sample['episode_id'],
                 'anchor_index': sample.get('anchor_index', sample.get('grid_index'))}
                for i, sample in zip(indices, samples)])
            images_a, images_b, state, target = batch_to_device(batch, device)
            with torch.no_grad():
                initial = float(loss_fn(model(images_a, images_b, state), target).item())
            losses = []
            model.train()
            for step in range(1, config['overfit_steps'] + 1):
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(images_a, images_b, state), target)
                require(bool(torch.isfinite(loss).item()), '训练出现非有限损失，停止')
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if step == 1 or step % 25 == 0 or step == config['overfit_steps']:
                    losses.append({'step': step, 'normalized_mse': float(loss.item())})
                    print(f'overfit step={step} mse={losses[-1]["normalized_mse"]:.6f}', flush=True)
            model.eval()
            with torch.no_grad():
                final = float(loss_fn(model(images_a, images_b, state), target).item())
            ratio = final / max(initial, 1e-12)
            result = {'mode': 'overfit', 'passed': ratio <= config['overfit_max_loss_ratio'],
                      'initial_normalized_mse': initial, 'final_normalized_mse': final, 'loss_ratio': ratio,
                      'samples': count, 'steps': config['overfit_steps'], 'device': str(device),
                      'elapsed_s': time.monotonic() - start, 'training_split_only': True,
                      'formal_training_performed': False, 'validation_split_used': False, 'test_split_used': False,
                      'smoke_only': True, 'deployment_ready': False}
            checkpoint(model, train, output / 'overfit_smoke.pt', mode='overfit', step=config['overfit_steps'], epoch=0, metrics=result)
            write_json(output / 'loss_history.json', losses)
            # Ensure the saved format reloads with the restricted weights-only loader.
            loaded = torch.load(output / 'overfit_smoke.pt', map_location='cpu', weights_only=True)
            require(loaded['smoke_only'] and loaded['deployment_ready'] is False, '检查点安全语义丢失')
            replica = FutureChunkBC(model.horizon)
            replica.load_state_dict(loaded['model_state'], strict=True)
            result['checkpoint_roundtrip_verified'] = True
            write_json(output / 'result.json', result)
            return result
        validation = TeacherTrajectoryDataset(dataset_path, 'validation')
        loader = DataLoader(train, batch_size=config['batch_size'], shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(config['seed']))
        best, step, history = math.inf, 0, []
        for epoch in range(1, config['epochs'] + 1):
            model.train()
            total, examples = 0.0, 0
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                prediction, target = predict(model, batch, device)
                loss = loss_fn(prediction, target)
                require(bool(torch.isfinite(loss).item()), '训练出现非有限损失，停止')
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += float(loss.item()) * len(target)
                examples += len(target)
                step += 1
            metrics = evaluate(model, validation, device, config['batch_size'])
            row = {'epoch': epoch, 'global_step': step, 'train_normalized_mse': total / examples,
                   'validation': metrics, 'elapsed_s': time.monotonic() - start}
            history.append(row)
            if metrics['normalized_mse'] < best:
                best = metrics['normalized_mse']
                checkpoint(model, train, output / 'best.pt', mode='train', step=step, epoch=epoch, metrics=metrics)
            write_json(output / 'history.json', history)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        result = {'mode': 'train', 'epochs': config['epochs'], 'global_step': step,
                  'best_validation_normalized_mse': best, 'test_split_used': False,
                  'elapsed_s': time.monotonic() - start, 'deployment_ready': False,
                  'note': '离线预测误差不等于抓取成功率，当前无实机推理入口'}
        write_json(output / 'result.json', result)
        return result
    except BaseException as exc:
        write_json(output / 'failed.json', {'error': str(exc), 'type': type(exc).__name__, 'deployment_ready': False})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/bc_training_v1.json')
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--mode', choices=('overfit', 'train'))
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'))
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--overfit-steps', type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    for key in ('mode', 'device', 'epochs', 'overfit_steps'):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    dataset = args.dataset if args.dataset is not None else ROOT / config['dataset']
    name = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
    output = args.output or ROOT / 'runs' / f'bc_v1_{config["mode"]}_{name}'
    result = run(config, dataset, output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(result.get('passed') is False)


if __name__ == '__main__':
    raise SystemExit(main())
