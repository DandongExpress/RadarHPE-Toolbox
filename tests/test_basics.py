"""Unit tests for radarhpe.basics (physics, I/O, CFAR, point clouds)."""
import numpy as np
import pytest
import torch

import radarhpe
from radarhpe.archs.pulse import range_doppler
from radarhpe.basics import (
    RadarConfig,
    as_complex,
    ca_cfar_2d,
    canonicalize_hupr,
    crop,
    detect_points,
    doppler_fft,
    heatmap_to_pointcloud,
    os_cfar_2d,
    polar_to_cartesian,
    range_fft,
    remove_static,
    synthesize_adc,
    synthesize_hupr_frame,
    synthesize_rad_cube,
    to_ra_map,
    to_rad_magnitude,
    to_rd_map,
)


def test_range_resolution_matches_bandwidth():
    cfg = RadarConfig(bandwidth_hz=3.125e9)
    assert cfg.range_resolution_m == pytest.approx(0.04795, rel=1e-3)


def test_synthesize_and_convert_layouts():
    cube = synthesize_hupr_frame(complex_output=True)
    assert cube.ndim == 4
    assert np.iscomplexobj(cube)

    canon = canonicalize_hupr(cube)
    assert canon.shape == (cube.shape[0], 64, 64, 8)
    assert not np.iscomplexobj(canon)
    ra = to_ra_map(cube)
    rd = to_rd_map(cube)
    rad = to_rad_magnitude(cube)
    assert ra.shape == (64, 64)
    assert rd.shape[0] == 64
    assert rad.shape[0] == 64 and rad.shape[1] == 64
    assert rad.ndim == 3


def test_rad_cube_roundtrip_axes():
    rad = synthesize_rad_cube()
    assert rad.shape == (64, 64, 16)
    # Feed (R,A,D) into canonicalize → (D,R,A,1)
    canon = canonicalize_hupr(rad)
    assert canon.shape[0] == 16
    assert canon.shape[1] == 64
    assert canon.shape[2] == 64


def test_ca_cfar_finds_bright_blob():
    img = np.ones((32, 32), dtype=np.float64) * 0.1
    img[10:13, 10:13] = 5.0
    result = ca_cfar_2d(img, guard=(1, 1), train=(4, 4), pfa=1e-3)
    assert result.detections[11, 11]
    assert len(result.peaks) >= 1


def test_os_cfar_runs():
    img = np.random.default_rng(0).rayleigh(0.1, size=(24, 24))
    img[8, 8] = 3.0
    result = os_cfar_2d(img, guard=(1, 1), train=(3, 3), threshold_scale=4.0)
    assert result.detections.shape == img.shape


def test_heatmap_to_pointcloud_synthetic():
    cube = synthesize_hupr_frame()
    cloud, cfar = heatmap_to_pointcloud(cube, top_k=32, pfa=1e-2)
    assert cloud.xyz.shape[1] == 3
    assert len(cloud.xyz) == len(cloud.ranges) == len(cloud.intensities)
    assert len(cloud.xyz) > 0
    assert cfar.detections.any()


def test_polar_to_cartesian_forward():
    xyz = polar_to_cartesian(
        ranges=np.array([2.0]),
        azimuths=np.array([0.0]),
        elevations=np.array([0.0]),
    )
    assert xyz.shape == (1, 3)
    np.testing.assert_allclose(xyz[0], [2.0, 0.0, 0.0], atol=1e-6)


def test_processing_chain_finds_known_targets():
    cfg = RadarConfig.mmradpose()
    targets = [
        dict(range_m=2.0, velocity_mps=0.6, azimuth_deg=20, elevation_deg=-16),
        dict(range_m=3.4, velocity_mps=-0.5, azimuth_deg=-30, elevation_deg=10, amplitude=0.7),
    ]
    rd = crop(doppler_fft(remove_static(range_fft(synthesize_adc(targets)))), cfg)
    for mode in ('os', 'ca'):
        cloud, _ = detect_points(rd, cfg, mode)
        for t in targets:
            i = np.argmin(np.abs(cloud.ranges - t['range_m']) + np.abs(cloud.dopplers - t['velocity_mps']))
            assert cloud.ranges[i] == pytest.approx(t['range_m'], abs=0.08)
            assert cloud.dopplers[i] == pytest.approx(t['velocity_mps'], abs=0.04)
            assert np.rad2deg(cloud.azimuths[i]) == pytest.approx(t['azimuth_deg'], abs=2.1)
            assert np.rad2deg(cloud.elevations[i]) == pytest.approx(t['elevation_deg'], abs=2.1)


def test_raw_sample_frame_equals_prepared_data():
    sample = radarhpe.load_sample()
    adc = torch.from_numpy(as_complex(np.load(sample.root / 'adc_frame.npy')).astype(np.complex64))
    prepared = sample.load([10])[0][0].float()
    assert torch.allclose(range_doppler(adc[None])[0], prepared, atol=0.5, rtol=2e-3)


def test_mmradpose_radar_settings():
    cfg = RadarConfig.mmradpose(num_range_bins=64, num_doppler_bins=128)  # table 3 of the dataset paper
    assert cfg.range_resolution_m == pytest.approx(0.148, abs=2e-3)
    assert cfg.max_range_m == pytest.approx(9.49, abs=0.1)
    assert cfg.max_velocity_mps == pytest.approx(5.02, abs=0.05)
    assert cfg.max_unambiguous_velocity_mps == pytest.approx(5.02, abs=0.05)


def test_all_synthetic_targets_are_detected():
    cloud, _ = heatmap_to_pointcloud(synthesize_hupr_frame())
    for distance, azimuth in ((3.5, -10), (4.2, 15), (5.0, 0)):
        assert np.min(np.abs(cloud.ranges - distance) + np.abs(np.rad2deg(cloud.azimuths) - azimuth) / 10) < 0.4


@pytest.mark.parametrize('cfar', [ca_cfar_2d, os_cfar_2d])
def test_cfar_keeps_the_false_alarm_rate(cfar):
    noise = np.random.default_rng(0).exponential(size=(200, 200))  # power of complex Gaussian noise
    rate = cfar(noise, train=(4, 4), pfa=1e-2).detections.mean()
    assert 0.007 < rate < 0.013
