"""RadarHPE-Toolbox: mmWave radar human pose estimation, from the radar signal to 3D joints.

    import radarhpe

    sample = radarhpe.load_sample()                             # two short real recordings
    model = radarhpe.create_model('pulse_1f', pretrained=True)  # downloads the released weights (25 MB)
    print(radarhpe.evaluate(model, sample))
"""
from radarhpe.utils.download_util import saved_options
from radarhpe.utils.registry import DATASET_REGISTRY, METRIC_REGISTRY, MODEL_REGISTRY
from radarhpe.version import __version__


def list_models():
    """Names of all models."""
    return MODEL_REGISTRY.keys()


def list_datasets():
    """Names of all datasets."""
    return DATASET_REGISTRY.keys()


def list_metrics():
    """Names of all metrics."""
    return METRIC_REGISTRY.keys()


def create_model(name: str, pretrained=None, device: str = 'cpu', **options):
    """Create a model.

    Args:
        name: a name from :func:`list_models`.
        pretrained: True for the released weights, the name of a released file (``docs/ModelCard.md``), a local path, or
            a Hugging Face repository.
        device: torch device.
        **options: passed to the model. A checkpoint written by ``train.py`` brings its own options.
    """
    if name not in MODEL_REGISTRY:
        from radarhpe.utils.download_util import model_registry
        planned = model_registry()['planned'].get(name)
        if planned:
            raise KeyError(f"'{name}' is not in the toolbox yet; its code is at {planned['repository']}")
    if pretrained and pretrained is not True:
        options = {**saved_options(pretrained), **options}
    model = MODEL_REGISTRY.get(name)(**options)
    model.name = name
    if pretrained:
        model.load_pretrained(pretrained)
    return model.to(device).eval()


def create_dataset(name: str, **options):
    """Create a dataset, see :func:`list_datasets`."""
    return DATASET_REGISTRY.get(name)(**options)


def create_metric(name: str):
    """Return a metric function, see :func:`list_metrics`."""
    return METRIC_REGISTRY.get(name)


# These imports fill the registries.
from radarhpe import archs as _archs  # noqa: E402,F401
from radarhpe import data as _data  # noqa: E402,F401
from radarhpe import metrics as _metrics  # noqa: E402,F401
from radarhpe.data.mmradpose_dataset import load_sample  # noqa: E402
from radarhpe.evaluation import evaluate, predict  # noqa: E402

__all__ = [
    '__version__',
    'MODEL_REGISTRY', 'DATASET_REGISTRY', 'METRIC_REGISTRY',
    'list_models', 'list_datasets', 'list_metrics',
    'create_model', 'create_dataset', 'create_metric',
    'load_sample', 'predict', 'evaluate',
]
