# From the RadarFieldKit repository (radarfieldkit/radar.py, MIT License), unchanged:
# https://github.com/DandongExpress/RadarFieldKit
"""mmRadPose radar data -> range-angle-Doppler tensors. TI IWR6843AOP, 60 GHz, 12 virtual antennas."""

from __future__ import annotations

import numpy as np

# mmRadPose stores a 4 x 4 grid of virtual antennas (elevation x azimuth); these 12 positions are filled.
VIRTUAL = [(row, col) for row in range(4) for col in range(4) if not (row < 2 and col < 2)]


def range_doppler(cube, range_bins=48, doppler_bins=48):
    """Raw complex samples [..., samples, chirps] -> [..., range_bins, doppler_bins], zero Doppler in the middle"""
    samples, chirps = cube.shape[-2:]
    window = np.hanning(samples + 2)[1:-1].astype(np.float32)
    z = np.fft.fft(cube * window[:, None], axis=-2)[..., :range_bins, :] / window.sum()
    z = np.fft.fftshift(np.fft.fft(z, axis=-1), axes=-1) / chirps
    middle = chirps // 2
    return z[..., middle - doppler_bins // 2 : middle + doppler_bins // 2].astype(np.complex64)


def rad_tensor(spectrum, beams=8, elevations=8):
    """Complex range-Doppler spectra [12 antennas, R, D], zero Doppler in the middle -> magnitudes [E, R, A, D].

    The zero-Doppler bin is removed, a Hann window over the chirps is applied in the Doppler domain, and FFTs over the antenna rows
    and columns form the beams. Eight beams per axis keep all information of four antennas.
    """
    z = np.array(spectrum, np.complex64)
    z[..., z.shape[-1] // 2] = 0
    z = 0.5 * z - 0.25 * (np.roll(z, 1, -1) + np.roll(z, -1, -1))
    array = np.zeros((4, 4, *z.shape[1:]), np.complex64)
    for i, (row, col) in enumerate(VIRTUAL):
        array[row, col] = z[i]
    beam = np.fft.fftshift(np.fft.fft2(array, (elevations, beams), axes=(0, 1)), axes=(0, 1))  # [E, A, R, D]
    return np.sqrt(beam.real**2 + beam.imag**2).transpose(0, 2, 1, 3).astype(np.float32)
