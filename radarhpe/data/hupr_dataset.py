"""HuPR (Lee et al., WACV 2023), after conversion to one of the layouts of ``BaseRadarPoseDataset``."""
from radarhpe.data.base_radar_dataset import BaseRadarPoseDataset
from radarhpe.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register(name='hupr')
class HuPRDataset(BaseRadarPoseDataset):
    dataset_name = 'HuPR'
