"""Models, data sample, evaluation and training on the CPU. Nothing is downloaded."""
import json
import sys
import types

import numpy as np
import pytest
import torch

import radarhpe
from radarhpe.archs.pulse import PULSE, PULSEConfig
from radarhpe.metrics import akv, mpjpe, mpjve, pa_mpjpe


@pytest.fixture(scope='module')
def sample():
    return radarhpe.load_sample()


def test_sample(sample):
    assert len(sample) == 120
    item = sample[70]
    assert item['rad'].shape == (64, 64, 16) and item['pose'].shape == (26, 3)
    assert item['recording'] == 'p2_an0_ac3_r0' and item['frame'] == 10
    assert torch.all(item['pose'][0] == 0)


def test_windows_do_not_cross_recordings(sample):
    windows = radarhpe.load_sample(k_frames=9)
    first = windows[60]['rad']  # first frame of the second recording
    assert first.shape == (9, 64, 64, 16)
    for k in range(9):
        assert torch.allclose(first[k], sample[60]['rad'], atol=1e-3)
    later = windows[75]['rad']
    assert torch.allclose(later[0], sample[67]['rad'], atol=1e-3)
    assert torch.allclose(later[8], sample[75]['rad'], atol=1e-3)


def test_split_is_by_person():
    root = radarhpe.load_sample().root
    assert len(radarhpe.create_dataset('mmradpose', root=root, split='test')) == 120
    assert len(radarhpe.create_dataset('mmradpose', root=root, split='test', test_people=(1,))) == 60
    assert len(radarhpe.create_dataset('mmradpose', root=root, split='train')) == 0


def test_pulse_input_has_the_axes_of_the_original(sample):
    from radarhpe.archs.pulse import spectrum
    radar, _ = sample.load([3, 80])
    model = radarhpe.create_model('pulse_1f')
    assert torch.equal(model._network_input(sample.to_rad(radar)), spectrum(radar)[:, None])


@pytest.mark.parametrize('name', ['pulse_1f', 'pulse_kf'])
def test_sequence_equals_frame_by_frame(sample, name):
    torch.manual_seed(0)
    model = radarhpe.create_model(name)
    rad = sample.to_rad(sample.load(range(60, 66))[0])
    together, previous = model.predict_sequence(rad, batch_size=4), None
    with torch.no_grad():
        for t, window in enumerate(model.windows(rad, 1)):
            previous = model(window, previous)
            assert torch.allclose(previous[0], together[t], atol=1e-2)


def test_checkpoint_of_the_pulse_repository(tmp_path, sample):
    cfg = PULSEConfig(stabilizer=True)
    net = PULSE(cfg).eval()
    torch.save({'model_cfg': cfg.to_dict(), 'model': net.state_dict()}, tmp_path / 'pulse.pt')
    model = radarhpe.create_model('pulse_1f', pretrained=str(tmp_path / 'pulse.pt'))
    rad = sample[5]['rad'][None]
    with torch.no_grad():
        assert torch.equal(model(rad), net(model._network_input(rad)))
    with pytest.raises(ValueError, match='windows'):
        radarhpe.create_model('pulse_kf', pretrained=str(tmp_path / 'pulse.pt'))


def test_wrong_weights_give_a_helpful_message():
    with pytest.raises(ValueError, match='no released weights'):
        radarhpe.create_model('simple_cnn', pretrained=True)
    with pytest.raises(FileNotFoundError, match='mmradpose_seed0'):
        radarhpe.create_model('pulse_1f', pretrained='missing.pth')


def test_metrics():
    true = torch.randn(5, 26, 3) * 100
    assert mpjpe(true, true) == 0
    assert mpjpe(true + torch.tensor([3.0, 4.0, 0.0]), true).item() == pytest.approx(5, abs=1e-3)
    angle = torch.tensor(0.7)
    rotation = torch.tensor([[angle.cos(), -angle.sin(), 0], [angle.sin(), angle.cos(), 0], [0, 0, 1]])
    moved = true @ rotation + 10
    assert pa_mpjpe(moved, true).item() < 1e-3
    assert pa_mpjpe(2 * moved, true).item() > 10
    assert pa_mpjpe(2 * moved, true, scale=True).item() < 1e-3
    assert pa_mpjpe(true * torch.tensor([-1.0, 1, 1]), true).item() > 10  # a mirror image is not a rotation
    walk = torch.arange(5.0)[:, None, None] * torch.tensor([3.0, 4.0, 0.0]) + true[:1]
    assert akv(walk).item() == pytest.approx(5, abs=1e-3)
    assert akv(true[:1].expand(5, -1, -1)).item() == 0
    assert mpjve(walk + 50, walk).item() == pytest.approx(0, abs=1e-3)


def test_evaluate_weights_every_frame_and_stays_inside_recordings(sample):
    true = torch.from_numpy(sample.pose)
    results = [(true[:60] + 1, true[:60]), (true[60:], true[60:])]
    metrics = radarhpe.evaluate(None, sample, results=results)
    assert metrics['MPJPE'] == pytest.approx(3 ** 0.5 / 2, abs=1e-3)
    assert metrics['MPJVE'] == pytest.approx(0, abs=1e-3)
    assert metrics['AKV'] == pytest.approx(metrics['AKV of the true motion'], abs=1e-3)
    assert metrics['frames'] == 120


def test_training_runs_and_continues(tmp_path, capsys):
    from train import load_config, train
    root = str(radarhpe.load_sample().root)
    changes = [f'dataset.root={root}', 'dataset.train_split=all', 'dataset.val_split=all', 'train.batch_size=16',
               'train.workers=0', 'train.epochs=3', 'model.options.width=8']
    cfg = load_config('options/train/simple_cnn_mmradpose.yml', changes)
    train(cfg, tmp_path, 'cpu')
    history = json.loads((tmp_path / 'history.json').read_text())
    assert len(history) == 3 and history[-1]['train MPJPE'] < history[0]['train MPJPE']
    train(cfg, tmp_path, 'cpu')
    assert 'continuing after epoch 3' in capsys.readouterr().out
    model = radarhpe.create_model('simple_cnn', pretrained=str(tmp_path / 'last.pth'))
    assert np.isfinite(radarhpe.evaluate(model, radarhpe.load_sample())['MPJPE'])


def test_agile_uses_its_own_radar_processing(sample):
    torch.manual_seed(0)
    model = radarhpe.create_model('agile_hpe')
    assert round(sum(p.numel() for p in model.parameters()) / 1e6, 1) == 5.1
    radar, _ = sample.load(range(60, 63))
    rad = model.to_rad(radar)
    assert rad.shape == (3, 64, 64, 16) and rad.min() >= 0  # magnitudes, not the logarithms of the dataset
    predicted, _ = radarhpe.predict(model, sample)[1]
    assert torch.allclose(predicted[:3], model.predict(rad), atol=1e-2)

    smooth = radarhpe.create_model('agile_hpe', motion_filter=True)
    smooth.load_state_dict(model.state_dict())
    filtered, _ = radarhpe.predict(smooth, sample)[1]
    assert torch.allclose(filtered[0], predicted[0], atol=1e-2)
    assert akv(filtered) <= akv(predicted)


def test_checkpoint_of_the_agile_repository(tmp_path, sample):
    from radarhpe.archs.agile import AgileMmWaveHPE
    from radarhpe.archs.agile_arch import SETTINGS
    config = {**SETTINGS, 'hidden_dims': [32, 32]}
    net = AgileMmWaveHPE(config).eval()
    weights = {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}
    torch.save({'config': {'model': config}, 'model': weights}, tmp_path / 'agile.pt')
    model = radarhpe.create_model('agile_hpe', pretrained=str(tmp_path / 'agile.pt'))
    assert model.net.config['hidden_dims'] == [32, 32]
    assert all(p.dtype == torch.float32 for p in model.parameters())
    rad = model.to_rad(sample.load([5])[0])
    assert torch.equal(model.predict(rad), model.net(rad))


def test_weights_from_hugging_face(tmp_path, monkeypatch):
    model = radarhpe.create_model('simple_cnn', width=32)
    torch.save(model.state_dict(), tmp_path / 'weights.pth')
    (tmp_path / 'config.json').write_text(json.dumps({'checkpoints': {'simple_cnn': ['weights.pth']}}))
    hub = types.SimpleNamespace(hf_hub_download=lambda repo_id, filename, cache_dir: str(tmp_path / filename))
    monkeypatch.setitem(sys.modules, 'huggingface_hub', hub)
    loaded = radarhpe.create_model('simple_cnn', pretrained='somebody/some-model')
    assert torch.equal(loaded.head[1].weight, model.head[1].weight)
    with pytest.raises(ValueError, match='only for: simple_cnn'):
        radarhpe.create_model('pulse_1f', pretrained='somebody/some-model')


def test_radarfieldkit_frame_by_frame_and_its_weights(tmp_path, sample):
    from radarhpe.archs.radarfieldkit import PROFILES
    torch.manual_seed(0)
    model = radarhpe.create_model('radarfieldkit', profile='light')
    radar, _ = sample.load(range(60, 63))
    poses = model.predict(model.to_rad(radar))
    assert poses.shape == (3, 26, 3)
    assert torch.allclose(poses[1:2], model.predict(radar[1:2]), atol=1e-2)
    empty = model.predict(torch.zeros_like(radar[:1]))  # nobody there: the average pose
    assert torch.equal(empty[0], model.weights['mean'])

    weights = {k.replace('/', '.'): v.numpy() for k, v in model.weights.items()}
    np.savez(tmp_path / 'net.npz', profile=np.float32(1), **weights)
    loaded = radarhpe.create_model('radarfieldkit', pretrained=str(tmp_path / 'net.npz'))
    assert loaded.profile == PROFILES[1].name.lower() == 'light'
    assert torch.equal(loaded.predict(radar), poses)
    with pytest.raises(ValueError, match='ultra-precise'):
        radarhpe.create_model('radarfieldkit', profile='fast')
