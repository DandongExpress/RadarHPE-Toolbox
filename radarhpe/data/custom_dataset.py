"""Your own recordings, or any other data set, after conversion to one of the layouts of ``BaseRadarPoseDataset``."""
from radarhpe.data.base_radar_dataset import BaseRadarPoseDataset
from radarhpe.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register(name='custom')
class CustomDataset(BaseRadarPoseDataset):
    dataset_name = 'custom'
