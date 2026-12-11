#!/usr/bin/env python3
"""Static repository validation only: never import hardware programs or open devices."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    errors = []
    required = ('README.md', 'requirements.txt', 'configs/robot.example.json',
                'vendor/feetech_sdk/scservo_sdk/__init__.py',
                'vendor/feetech_sdk/LICENSE', 'scripts/teleop/six_axis_follow.py',
                'tests/fixtures/robot.json', 'docs/hardware_status.md',
                'docs/behavior_cloning_readiness.md')
    for name in required:
        if not (ROOT / name).is_file():
            errors.append(f'缺少必要文件：{name}')
    sources = list((ROOT / 'scripts').rglob('*.py')) + list((ROOT / 'tests').rglob('*.py'))
    sources += [ROOT / f'apps/{name}_playground/{name}_bridge.py' for name in ('teacher', 'student')]
    for path in sources:
        try:
            ast.parse(path.read_text(), filename=str(path))
        except (SyntaxError, OSError) as exc:
            errors.append(str(exc))
    example = json.loads((ROOT / 'configs/robot.example.json').read_text())
    if any(j.get('verified') or j.get('teacher_zero') is not None
           or j.get('student_zero') is not None for j in example['joints']):
        errors.append('分享配置必须保持未标定且未验证')
    for path in (ROOT / 'archive/hardware_experiments').rglob('*.py'):
        text = path.read_text()
        if '--allow-archived-hardware' not in text[:650] or '__name__ != "__main__"' not in text[:650]:
            errors.append(f'历史硬件脚本缺少入口门槛：{path.name}')
        try:
            ast.parse(text, filename=str(path))
        except SyntaxError as exc:
            errors.append(str(exc))
    manifest = json.loads((ROOT / 'docs/reorganization_manifest_2026-11-27.json').read_text())
    for item in manifest['moves']:
        path = ROOT / item['new']
        if not path.exists():
            errors.append(f'迁移目标丢失：{item["new"]}')
        # Raw measurements, backups and pictures must remain byte-identical.
        if item['sha256_before'] and item['new'].startswith(('data/', 'archive/backups/')):
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256_before']:
                errors.append(f'原始记录内容改变：{item["new"]}')
    local = ROOT / 'configs/robot.local.json'
    if local.exists():
        config = json.loads(local.read_text())
        if config['teacher_port'] == config['student_port']:
            errors.append('本机教师/学生端口重复')
        original = next(m for m in manifest['moves'] if m['new'] == 'configs/robot.local.json')
        if hashlib.sha256(local.read_bytes()).hexdigest() != original['sha256_before']:
            print('提示：本机配置在迁移后发生变化，请核对是否为预期校准。')
    else:
        print('提示：无本机配置；测试仍可运行，接硬件前需复制并标定example。')
    if errors:
        print('\n'.join('ERROR: ' + err for err in errors))
        return 1
    print(f'静态检查通过：{len(sources)}个活动/测试Python文件；迁移记录、离线边界及原始产物完整。')
    print('未访问串口、摄像头或网络。')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
