"""PULSE: Doppler Prompting for Stable mmWave-based Human Pose Estimation (ICML 2026, arXiv:2605.13233).

The network in ``radarhpe/archs/pulse/`` and the released weights come from the PULSE repository:
https://github.com/DandongExpress/Doppler-Prompting-for-Stable-mmWave-based-Human-Pose-Estimation
This file adapts it to the interface of the toolbox. To train PULSE itself, use that repository.
"""
import torch

from radarhpe.archs.base_model import BaseRadarHPEModel
from radarhpe.archs.pulse import PULSE, PULSEConfig
from radarhpe.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register(name='pulse_1f')
class PULSESingleFrame(BaseRadarHPEModel):
    """PULSE on the current frame.

    The released weights include a temporal stabiliser, a small second stage that sees the previous output. It is used
    by ``predict_sequence``, and by ``forward`` when ``previous`` is given.

    Args:
        stabilizer: include the second stage (needed for the released weights).
        **options: other settings of :class:`radarhpe.archs.pulse.PULSEConfig`, e.g. ``gate=False`` for an ablation.
    """

    paper = 'Zheng et al., Doppler Prompting for Stable mmWave-based Human Pose Estimation, ICML 2026'
    datasets = ('mmRadPose',)
    metrics = ('MPJPE', 'PA-MPJPE', 'MPJVE', 'AKV')
    num_joints = 26

    def __init__(self, stabilizer: bool = True, **options):
        super().__init__()
        self.net = PULSE(PULSEConfig(k_frames=self.k_frames, stabilizer=stabilizer, **options))

    def _network_input(self, rad):
        """``[B, (K,) range, angle, Doppler]`` -> ``[B, K, Doppler, range, azimuth, elevation]``."""
        rad = rad if rad.dim() == 5 else rad.unsqueeze(1)
        if rad.shape[1] != self.k_frames:
            raise ValueError(f'expected windows of {self.k_frames} frames, got {rad.shape[1]}')
        return rad.unflatten(3, (8, 8)).permute(0, 1, 5, 2, 3, 4)

    def forward(self, rad, previous=None):
        """``previous``: output for the previous frame ``[B, 26, 3]``, None at the start of a recording."""
        return self.net(self._network_input(rad), previous)

    @torch.no_grad()
    def predict_sequence(self, rad, batch_size=64):
        if self.net.stab is None:
            return super().predict_sequence(rad, batch_size)
        self.eval()
        outputs = [self.net.frame(self._network_input(w)) for w in self.windows(rad, batch_size)]
        pose, hidden = (torch.cat(parts) for parts in zip(*outputs))
        return self.net.stab(pose[:, None], hidden[:, None])[:, 0]

    def load_checkpoint(self, checkpoint):
        """Accept the files of the PULSE repository as well as checkpoints of this toolbox."""
        if 'model_cfg' not in checkpoint:
            return super().load_checkpoint(checkpoint)
        self.net = PULSE(PULSEConfig(**checkpoint['model_cfg']))
        if self.net.cfg.k_frames != self.k_frames:
            raise ValueError(f'the checkpoint has windows of {self.net.cfg.k_frames} frames, not {self.k_frames}')
        self.net.load_state_dict(checkpoint['model'])


@MODEL_REGISTRY.register(name='pulse_kf')
class PULSEMultiFrame(PULSESingleFrame):
    """PULSE on a window of the last 9 frames, with Doppler tokens averaged over time by their confidence."""

    k_frames = 9
