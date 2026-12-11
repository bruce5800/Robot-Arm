#!/usr/bin/env python3
"""Explicit one-time download of official ImageNet ResNet18, no user-data upload."""
import hashlib
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
os.environ['TORCH_HOME'] = str(ROOT / '.cache-act/torch')


def main():
    from torchvision.models import ResNet18_Weights
    weights = ResNet18_Weights.IMAGENET1K_V1
    weights.get_state_dict(progress=True, check_hash=True)
    path = ROOT / '.cache-act/torch/hub/checkpoints/resnet18-f37072fd.pth'
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if not sha.startswith('f37072fd'):
        raise ValueError('ResNet18官方文件哈希不符')
    print(f'Official ImageNet ResNet18 cached: {path}\nsha256={sha}')


if __name__ == '__main__':
    main()
