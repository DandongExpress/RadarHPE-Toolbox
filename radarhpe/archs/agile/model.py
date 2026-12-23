# From the Agile mmWave HPE repository (models/agile_hpe.py, commit bb54c6f, Apache License 2.0, see LICENSE in this folder). Changed: only the imports:
# https://github.com/DandongExpress/Agile-MmWave-Hpe
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as functional

from .physics import HierarchicalMultiScaleFusion, MotionContinuityPreservation, SpatialStructurePreservation
from .pose_regressor import PoseRegressionNetwork
from .radar import DOPPLER_BIN_MPS, beam_angles


class AgileMmWaveHPE(nn.Module):
    """SSP -> MCP -> HMSF -> pooling -> PRN. Only the PRN is learned.

    Input: magnitudes [batch, range, angle, Doppler] from ``data.radar.rad_cube``. Output: joints [batch, joints, 3] in mm,
    relative to the pelvis.

    ``pooling`` gives the output size (range, angle, Doppler) of the average pooling in Equation (10), one per body scale. The
    coarse torso scale keeps few cells, the fine joint scale many. (1, 1, 1) for all scales is global pooling,
    None leaves a scale out.
    """

    def __init__(self, config: dict, range_cells: int = 64, angle_cells: int = 64, doppler_cells: int = 16) -> None:
        super().__init__()
        self.config, self.pooling = config, [size and tuple(size) for size in config["pooling"]]
        ranges = torch.linspace(*config["range_axis_m"], range_cells)
        self.ssp = SpatialStructurePreservation(ranges, beam_angles(), config["spatial_bounds_m"], config["spatial_bounds_deg"])
        self.mcp = MotionContinuityPreservation(
            doppler_cells, DOPPLER_BIN_MPS * doppler_cells / 2, config["velocity_bounds_mps"],
            config["velocity_std_bounds_mps"], config["local_window_radius"],
        )
        self.hmsf = HierarchicalMultiScaleFusion(config["coarse_kernel"], config["medium_kernel"])
        self.kernels = []
        for size in self.pooling:
            if size is None:
                self.kernels.append(None)
                continue
            if range_cells % size[0] or angle_cells % size[1] or doppler_cells % size[2]:
                raise ValueError(f"pooling size {size} does not divide the cube")
            self.kernels.append((doppler_cells // size[2], range_cells // size[0], angle_cells // size[1]))
        features = sum(r * a * d for r, a, d in filter(None, self.pooling)) + 3  # and the three motion descriptors of the MCP
        self.prn = PoseRegressionNetwork(features, config["hidden_dims"], config["num_joints"])
        # Mean and standard deviation of the features and of the poses of the training people.
        self.register_buffer("feature_mean", torch.zeros(features))
        self.register_buffer("feature_std", torch.ones(features))
        self.register_buffer("pose_mean", torch.zeros(config["num_joints"], 3))
        self.register_buffer("pose_std", torch.ones(config["num_joints"], 3))

    def front_end(self, radar_cube: Tensor) -> Tensor:
        """Physics-guided features [batch, features]. No learned parameters."""
        cube = self.ssp(radar_cube)
        # Logarithm relative to the mean of the frame. It keeps the order of the magnitudes, so the MCP sees the same dominant velocities.
        cube = torch.log1p(cube / (0.2 * cube.mean(dim=(1, 2, 3), keepdim=True) + 1e-6))
        cube, descriptors = self.mcp(cube)
        scales = self.hmsf(cube)
        pooled = [functional.avg_pool3d(scales[:, i : i + 1], k).flatten(1) for i, k in enumerate(self.kernels) if k]
        return torch.cat([*pooled, descriptors], dim=1)

    def regress(self, features: Tensor) -> Tensor:
        return self.prn((features - self.feature_mean) / self.feature_std) * self.pose_std + self.pose_mean

    def forward(self, radar_cube: Tensor) -> Tensor:
        if radar_cube.ndim != 4:
            raise ValueError("Expected radar_cube with shape [batch, range, angle, doppler].")
        return self.regress(self.front_end(radar_cube))
