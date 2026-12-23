"""MMVR (Rahman et al., ECCV 2024), after conversion to one of the layouts of ``BaseRadarPoseDataset``."""
from radarhpe.data.base_radar_dataset import BaseRadarPoseDataset
from radarhpe.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register(name='mmvr')
class MMVRDataset(BaseRadarPoseDataset):
    dataset_name = 'MMVR'
