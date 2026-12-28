"""RadarFieldKit: human sensing on edge devices, with a known worst-case time for every frame (arXiv:2608.14176; the
method is called PRISM in the paper).

The code in ``radarhpe/archs/radarfieldkit/`` and the released weights come from the repository of the paper:
https://github.com/DandongExpress/RadarFieldKit
This file adapts it to the interface of the toolbox. For training, timing and deadlines, use that repository.
"""
import numpy as np
import torch

from radarhpe.archs.base_model import BaseRadarHPEModel
from radarhpe.archs.radarfieldkit import PROFILES, Lattice, Pipeline, Regressor, build, rad_tensor
from radarhpe.utils.registry import MODEL_REGISTRY

NAMES = tuple(p.name.lower() for p in PROFILES)  # from the fastest to the most accurate

# Settings for mmRadPose, the same as in configs/mmradpose.yaml of the RadarFieldKit repository, with explanations
LATTICE = Lattice(
    range_bins=48, beams=8, elevations=8, doppler_bins=128, stored_doppler=48,
    range_resolution=0.148, doppler_resolution=0.0784, v_static=0.05,
    threshold_db=6, min_area=1, max_area=200, max_extent=(2.0, 2.0),
    slices=17, doppler_bands=8,
    boxes=(*((1, a, a + 1) for a in range(8)), (3, 0, 4), (3, 2, 6), (3, 4, 8), (5, 0, 8)),
)


@MODEL_REGISTRY.register(name='radarfieldkit')
class RadarFieldKit(BaseRadarHPEModel):
    """RadarFieldKit on the current frame, always on the CPU with one of its five profiles.

    It reads the range-Doppler cubes of the dataset directly, see :meth:`to_rad`.

    Args:
        profile: 'ultra-light', 'light', 'balanced', 'precise' or 'ultra-precise'. Released weights bring their own.
    """

    paper = ('Zheng et al., Physics-Bounded mmWave Sensing for Schedulable, Privacy-Preserving Human Pose Estimation, '
             'arXiv:2608.14176')
    datasets = ('mmRadPose',)
    num_joints = 26

    def __init__(self, profile: str = 'balanced'):
        super().__init__()
        if profile not in NAMES:
            raise ValueError(f"unknown profile '{profile}'; there are {', '.join(NAMES)}")
        self.profile = profile
        net = build(LATTICE.queries, LATTICE.values, self.num_joints)
        self._set(Regressor.from_torch(net).w)

    def _set(self, weights):
        # A parameter name must not contain a dot.
        self.weights = torch.nn.ParameterDict({
            k.replace('.', '/'): torch.nn.Parameter(torch.from_numpy(np.array(v, np.float32)), requires_grad=False)
            for k, v in weights.items()})

    def to_rad(self, radar):
        """Range-Doppler cubes ``[B, 12 antennas, 48 range, 48 Doppler, 2]``, unchanged. ``forward`` forms the beams."""
        return radar

    def forward(self, rad):
        """``rad`` from :meth:`to_rad` -> ``[B, 26, 3]`` in mm. Without a proposal, the average pose is returned."""
        regressor = Regressor({k.replace('/', '.'): v.detach().cpu().numpy() for k, v in self.weights.items()})
        pipeline = Pipeline(LATTICE, PROFILES[NAMES.index(self.profile)], regressor)
        poses = []
        for z in rad.detach().cpu().float().numpy():
            _, found = pipeline.run(rad_tensor(z[..., 0] + 1j * z[..., 1], LATTICE.beams, LATTICE.elevations))
            poses.append(found[0] if found else regressor.w['mean'])  # one person per recording: the strongest proposal
        return torch.from_numpy(np.stack(poses)).to(rad.device)

    def load_pretrained(self, source=True):
        """As in the base class; the files of the RadarFieldKit repository are NumPy archives."""
        from radarhpe.utils.download_util import resolve_weights
        path = resolve_weights(self.name, source)
        if path.suffix != '.npz':
            return super().load_pretrained(path)
        with np.load(path) as f:
            weights = {k: f[k] for k in f.files}
        if 'profile' in weights:  # released files name their profile
            self.profile = NAMES[int(weights.pop('profile'))]
        self._set(weights)
