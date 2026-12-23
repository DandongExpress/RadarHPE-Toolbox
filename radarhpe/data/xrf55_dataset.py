"""XRF55 (Wang et al., IMWUT 2024), after conversion to one of the layouts of ``BaseRadarPoseDataset``."""
from radarhpe.data.base_radar_dataset import BaseRadarPoseDataset
from radarhpe.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register(name='xrf55')
class XRF55Dataset(BaseRadarPoseDataset):
    dataset_name = 'XRF55'
