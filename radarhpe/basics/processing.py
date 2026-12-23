"""The classical processing chain, step by step in NumPy: ADC samples -> range -> velocity -> angle -> point cloud.

The virtual antennas of the mmRadPose radar (TI IWR6843AOP, 3 transmitters x 4 receivers) are 12 points of a 4 x 4 grid
with half a wavelength between neighbours. ``ANTENNAS`` holds their (elevation, azimuth) positions.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from radarhpe.basics.cfar import CFARResult, cfar_2d, nms_peaks
from radarhpe.basics.physics import C, RadarConfig
from radarhpe.basics.pointcloud import PointCloud, polar_to_cartesian

ANTENNAS = np.array([(row, col) for row in range(4) for col in range(4) if not (row < 2 and col < 2)])


def as_complex(x: np.ndarray) -> np.ndarray:
    """Arrays saved as (real, imaginary) pairs on the last axis -> complex."""
    x = np.asarray(x)
    return x if np.iscomplexobj(x) else x[..., 0].astype(np.float32) + 1j * x[..., 1].astype(np.float32)


def range_fft(adc: np.ndarray) -> np.ndarray:
    """``[antennas, samples, chirps]`` -> ``[antennas, range, chirps]``. A more distant echo has a higher frequency."""
    window = np.hanning(adc.shape[1] + 2)[1:-1]
    return np.fft.fft(adc * window[:, None], axis=1) / window.sum()


def remove_static(x: np.ndarray) -> np.ndarray:
    """Subtract the mean over the chirps: walls reflect the same in every chirp, a moving person does not."""
    return x - x.mean(axis=-1, keepdims=True)


def doppler_fft(x: np.ndarray) -> np.ndarray:
    """``[antennas, range, chirps]`` -> ``[antennas, range, Doppler]`` with zero velocity in the middle."""
    window = np.hanning(x.shape[-1] + 2)[1:-1]
    return np.fft.fftshift(np.fft.fft(x * window, axis=-1), axes=-1) / window.sum()


def crop(rd: np.ndarray, cfg: RadarConfig) -> np.ndarray:
    """Keep the near range bins and the slow Doppler bins described by ``cfg``."""
    middle, half = rd.shape[-1] // 2, cfg.num_doppler_bins // 2
    return rd[..., :cfg.num_range_bins, middle - half:middle + half]


def steering_vectors(angles: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """``[angles, antennas]``: the phases an echo from every angle has at the antennas (half a wavelength per step)."""
    return np.exp(1j * np.pi * np.sin(angles)[:, None] * positions[None, :])


def beamform(rd: np.ndarray, cfg: RadarConfig, elevations: Optional[np.ndarray] = None) -> np.ndarray:
    """Range-Doppler data ``[12, range, Doppler]`` -> ``[Doppler, range, azimuth, elevation]``, the layout of HuPR.

    For every direction, the antenna signals are shifted so that an echo from there adds up. Used with the plots and the
    CFAR functions of this package. ``elevations`` (radians) defaults to nine directions between -40 and 40 degrees.
    """
    elevations = np.deg2rad(np.linspace(-40, 40, 9)) if elevations is None else elevations
    azimuth = steering_vectors(cfg.azimuth_axis(), ANTENNAS[:, 1]).conj()
    elevation = steering_vectors(elevations, ANTENNAS[:, 0]).conj()
    return np.einsum('nrd,an,en->drae', rd, azimuth, elevation, optimize=True) / len(ANTENNAS)


def detect_points(
    rd: np.ndarray,
    cfg: RadarConfig,
    mode: str = 'os',
    pfa: float = 1e-6,
    top_k: int = 64,
    max_angle_deg: float = 60.0,
    **cfar_options,
) -> Tuple[PointCloud, CFARResult]:
    """Range-Doppler data ``[12, range, Doppler]`` of one frame -> 3D point cloud with velocities.

    1. CFAR (false-alarm probability ``pfa``) finds the range-Doppler cells that stand out from their surroundings. The
       power is averaged over the antennas.
    2. For each of the ``top_k`` strongest cells, the direction with the highest beamforming output gives the angles.
    """
    power = (np.abs(rd) ** 2).mean(axis=0)
    result = cfar_2d(power, mode=mode, pfa=pfa, **cfar_options)
    peaks = nms_peaks(result.peaks, power[tuple(result.peaks.T)], radius=0, top_k=top_k).reshape(-1, 2)

    angles = np.deg2rad(np.arange(-max_angle_deg, max_angle_deg + 1, 2.0))
    grid = np.einsum('an,en->aen', steering_vectors(angles, ANTENNAS[:, 1]), steering_vectors(angles, ANTENNAS[:, 0]))
    spectrum = np.abs(np.einsum('aen,np->pae', grid.conj(), rd[:, peaks[:, 0], peaks[:, 1]])) ** 2
    best = spectrum.reshape(len(peaks), len(angles) ** 2).argmax(axis=1) if len(peaks) else np.zeros(0, int)
    azimuths, elevations = angles[best // len(angles)], angles[best % len(angles)]

    ranges = cfg.range_axis()[peaks[:, 0]]
    cloud = PointCloud(
        xyz=polar_to_cartesian(ranges, azimuths, elevations),
        ranges=ranges,
        azimuths=azimuths,
        elevations=elevations,
        dopplers=cfg.doppler_axis()[peaks[:, 1]],
        intensities=power[peaks[:, 0], peaks[:, 1]],
        indices=peaks,
    )
    return cloud, result


def synthesize_adc(targets: Sequence[dict], noise: float = 0.05, seed: int = 0) -> np.ndarray:
    """ADC samples ``[12, 64 samples, 128 chirps]`` of point targets, as the mmRadPose radar would see them.

    Every target is a dict with ``range_m`` and optionally ``velocity_mps`` (positive: moving away), ``azimuth_deg``
    (positive: left), ``elevation_deg`` (positive: up) and ``amplitude``. Useful to check the processing chain, because
    the right answer is known.
    """
    cfg = RadarConfig.mmradpose()
    samples, chirps = np.arange(64) / 64, np.arange(cfg.num_chirps) * cfg.chirp_period_s
    rng = np.random.default_rng(seed)
    shape = (len(ANTENNAS), len(samples), len(chirps))
    adc = noise * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    for t in targets:
        distance = t['range_m'] + t.get('velocity_mps', 0.0) * chirps
        beat = 2 * cfg.bandwidth_hz * t['range_m'] / C  # periods of the beat tone during one chirp
        tone = np.exp(2j * np.pi * beat * samples)
        phase = np.exp(4j * np.pi * distance / cfg.wavelength_m)
        array = (steering_vectors(np.deg2rad([t.get('azimuth_deg', 0.0)]), ANTENNAS[:, 1])
                 * steering_vectors(np.deg2rad([t.get('elevation_deg', 0.0)]), ANTENNAS[:, 0]))[0]
        adc += t.get('amplitude', 1.0) * np.einsum('n,s,c->nsc', array, tone, phase)
    return adc
