"""A small network to start from. Train it in a few minutes, compare it with PULSE, then try to improve it."""
import torch
import torch.nn as nn

from radarhpe.archs.base_model import BaseRadarHPEModel
from radarhpe.utils.registry import MODEL_REGISTRY


def _block(channels_in, channels_out):
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(inplace=True),
    )


@MODEL_REGISTRY.register(name='simple_cnn')
class SimpleCNN(BaseRadarHPEModel):
    """Treats one RAD frame as a range-angle image with one channel per Doppler band."""

    paper = 'none (example of this toolbox)'
    datasets = ('mmRadPose',)

    def __init__(self, num_joints: int = 26, doppler_bins: int = 16, width: int = 32, dropout: float = 0.3):
        super().__init__()
        self.num_joints = num_joints
        self.encoder = nn.Sequential(
            _block(doppler_bins, width),
            _block(width, 2 * width),
            _block(2 * width, 4 * width),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4 * width * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_joints * 3),
        )
        # The network predicts the difference from the average training pose, see `set_pose_stats`.
        self.register_buffer('pose_mean', torch.zeros(num_joints, 3))
        self.register_buffer('pose_scale', torch.ones(num_joints, 3))

    def set_pose_stats(self, mean, std):
        self.pose_mean.copy_(torch.as_tensor(mean))
        self.pose_scale.copy_(torch.as_tensor(std))

    def forward(self, rad):
        """``[B, range, angle, Doppler]`` -> ``[B, joints, 3]`` in mm."""
        features = self.encoder(rad.permute(0, 3, 1, 2))
        return self.head(features).view(-1, self.num_joints, 3) * self.pose_scale + self.pose_mean
