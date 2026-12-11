"""Small dual-camera CNN + reference-state MLP future-trajectory BC baseline.

This is not ACT/VLA, uses no external pretrained weights, and has no robot I/O.
"""
import torch
from torch import nn


class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(), nn.Linear(768, 128), nn.ReLU())

    def forward(self, image):
        return self.features(image)


class FutureChunkBC(nn.Module):
    def __init__(self, horizon=16):
        super().__init__()
        if type(horizon) is not int or not 1 <= horizon <= 100:
            raise ValueError('horizon需为1–100整数')
        self.horizon = horizon
        self.workspace = ImageEncoder()
        self.wrist = ImageEncoder()
        self.head = nn.Sequential(nn.Linear(128 * 2 + 6, 256), nn.ReLU(),
                                  nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, horizon * 6))

    def forward(self, workspace, wrist, reference_state):
        if workspace.ndim != 4 or wrist.ndim != 4 or workspace.shape[1] != 3 or wrist.shape[1] != 3:
            raise ValueError('双相机输入必须为BCHW RGB')
        if reference_state.ndim != 2 or reference_state.shape[1] != 6:
            raise ValueError('参考状态输入必须为B×6')
        features = torch.cat((self.workspace(workspace), self.wrist(wrist), reference_state), dim=-1)
        return self.head(features).reshape(-1, self.horizon, 6)
