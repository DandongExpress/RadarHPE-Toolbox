"""The public functions of the package and the registry behind them."""
import pytest

import radarhpe
from radarhpe.utils.registry import Registry


def test_everything_listed_can_be_created():
    for name in radarhpe.list_models():
        radarhpe.create_model(name)
    for name in radarhpe.list_metrics():
        assert callable(radarhpe.create_metric(name))
    assert {'pulse_1f', 'pulse_kf', 'agile_hpe', 'radarfieldkit', 'simple_cnn'} <= set(radarhpe.list_models())
    assert {'hupr', 'xrf55', 'mmradpose', 'mmvr'} <= set(radarhpe.list_datasets())


def test_models_that_are_not_ready_point_to_their_repository():
    with pytest.raises(KeyError, match='github.com/DandongExpress/PPPR'):
        radarhpe.create_model('pppr')
    with pytest.raises(KeyError, match='Available options'):
        radarhpe.create_model('this_model_does_not_exist')


def test_registry_rejects_duplicate_names():
    registry = Registry('test')
    registry.register(object(), name='twice')
    with pytest.raises(KeyError):
        registry.register(object(), name='twice')
