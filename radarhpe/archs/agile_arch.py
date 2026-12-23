"""Agile mmWave HPE: a front end from radar physics without learned parameters, and a small regressor (ICME 2026,
arXiv:2603.08236).

The network in ``radarhpe/archs/agile/`` and the released weights come from the repository of the paper:
https://github.com/DandongExpress/Agile-MmWave-Hpe
This file adapts it to the interface of the toolbox. To train Agile itself, use that repository.
"""
import numpy as np
import torch

from radarhpe.archs.agile import AgileMmWaveHPE, filter_step, rad_cube
from radarhpe.archs.base_model import BaseRadarHPEModel
from radarhpe.utils.registry import MODEL_REGISTRY

# Settings for mmRadPose (configs/mmradpose.yaml). Lengths in m, angles in degrees, speeds in m/s; kernels and
# pooling as (range, angle, Doppler).
SETTINGS = dict(
    num_joints=26,
    range_axis_m=[2.4, 5.0],
    spatial_bounds_m=[2.4, 5.0],
    spatial_bounds_deg=[-60, 60],
    velocity_bounds_mps=[0.05, 3.0],
    velocity_std_bounds_mps=[0.0, 3.0],
    local_window_radius=1,
    coarse_kernel=[9, 9, 9],
    medium_kernel=[5, 5, 5],
    pooling=[[4, 4, 4], [8, 8, 8], [16, 16, 16]],
    hidden_dims=[904, 904],
)
FILTER = dict(gain=0.5, dead_zone_mm=30)


@MODEL_REGISTRY.register(name='agile_hpe')
class AgileHPE(BaseRadarHPEModel):
    """Agile mmWave HPE on the current frame.

    It has its own radar processing, :meth:`to_rad`, which ``radarhpe.predict`` and ``radarhpe.evaluate`` use.

    Args:
        motion_filter: smooth the poses of a recording with the causal filter of the repository. It has no learned
            parameters and is not part of the paper. It uses the previous output, so this is no single-frame result.
        **options: other values for the entries of ``SETTINGS``.
    """

    paper = ('Zheng et al., Why Learn What Physics Already Knows? Realizing Agile mmWave-based Human Pose '
             'Estimation via Physics-Guided Preprocessing, ICME 2026')
    datasets = ('mmRadPose',)
    num_joints = 26

    def __init__(self, motion_filter: bool = False, **options):
        super().__init__()
        self.motion_filter = motion_filter
        unknown = set(options) - set(SETTINGS)
        if unknown:
            raise TypeError(f'unknown options {sorted(unknown)}; there are {sorted(SETTINGS)}')
        self.net = AgileMmWaveHPE({**SETTINGS, **options})

    def to_rad(self, radar):
        """Range-Doppler cubes ``[B, 12 antennas, 48 range, 48 Doppler, 2]`` -> ``[B, 64 range, 64 angle, 16 Doppler]``.

        The ranges cover only the region where the person stands, the angles are 32 azimuth and 32 elevation beams, and
        the Doppler axis has the 16 central bins.
        """
        return rad_cube(radar, self.net.config['range_axis_m'])

    def forward(self, rad):
        """``rad`` from :meth:`to_rad` -> ``[B, 26, 3]`` in mm."""
        return self.net(rad)

    def predict_sequence(self, rad, batch_size=64):
        poses = super().predict_sequence(rad, batch_size)
        if not self.motion_filter:
            return poses
        smooth, previous = [], None
        for pose in poses.cpu().numpy():
            previous = filter_step(pose, previous, **FILTER)
            smooth.append(previous)
        return torch.from_numpy(np.stack(smooth)).to(poses)

    def load_checkpoint(self, checkpoint):
        """Accept the files of the Agile repository as well as checkpoints of this toolbox."""
        if 'config' not in checkpoint:
            return super().load_checkpoint(checkpoint)
        self.net = AgileMmWaveHPE(checkpoint['config']['model'])
        self.net.load_state_dict(checkpoint['model'])
