# From the Agile mmWave HPE repository (data/radar.py, commit bb54c6f, Apache License 2.0, see LICENSE in this folder), without changes:
# https://github.com/DandongExpress/Agile-MmWave-Hpe
"""Radar signal processing: raw samples -> range-Doppler spectra (once, stored) -> range-angle-Doppler cube (on the fly).

mmRadPose was recorded with a TI IWR6843AOP: 60 GHz, 1.02 GHz bandwidth, 3 x 4 antennas, 64 samples and 128 chirps per frame.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

RANGE_BIN_M = 0.148  # range resolution
DOPPLER_BIN_MPS = 0.0784  # velocity resolution
RANGE_CELLS, BEAMS, DOPPLER_CELLS = 64, 32, 16

# mmRadPose stores a 4 x 4 grid of virtual antennas (elevation x azimuth); these 12 positions are filled.
VIRTUAL = [(row, col) for row in range(4) for col in range(4) if not (row < 2 and col < 2)]


def range_doppler(samples: Tensor, range_bins: int = 48, doppler_bins: int = 48) -> Tensor:
    """Raw complex samples [B, 12, samples, chirps] -> [B, 12, range_bins, doppler_bins, 2 (re, im)], zero Doppler in the middle."""
    n, chirps = samples.shape[2:]
    window = torch.hann_window(n + 2, periodic=False, device=samples.device)[1:-1]
    z = torch.fft.fft(samples * window[:, None], dim=2)[:, :, :range_bins] / window.sum()
    z = torch.fft.fftshift(torch.fft.fft(z, dim=3), dim=3) / chirps
    middle = chirps // 2
    return torch.view_as_real(z[..., middle - doppler_bins // 2 : middle + doppler_bins // 2])


def beam_angles(device=None) -> Tensor:
    """Viewing direction of the 64 entries of the angle axis in degrees: 32 azimuth beams, then 32 elevation beams."""
    return torch.linspace(-60, 60, BEAMS, device=device).repeat(2)


@torch.no_grad()
def rad_cube(z: Tensor, range_axis_m=(2.4, 5.0)) -> Tensor:
    """[B, 12, range, Doppler, 2] from ``range_doppler`` -> magnitudes [B, 64 range, 64 angle, 16 Doppler].

    Static returns are removed. The 64 range cells are spread evenly over ``range_axis_m`` (a zoomed range FFT). The Doppler
    axis holds the 16 central bins, from -8 to +7 times ``DOPPLER_BIN_MPS``: people move slowly, finer bins matter more than fast ones.
    """
    device, bins, zero = z.device, z.shape[2], z.shape[3] // 2
    z = torch.view_as_complex(z.float().contiguous()).clone()
    z[..., zero] = 0
    z = 0.5 * z - 0.25 * (z.roll(1, -1) + z.roll(-1, -1))  # a Hann window over the chirps, applied in the Doppler domain
    z = z[..., zero - DOPPLER_CELLS // 2 : zero + DOPPLER_CELLS // 2]

    cells = torch.linspace(*range_axis_m, RANGE_CELLS, device=device) / RANGE_BIN_M
    offset = cells[:, None] - torch.arange(bins, device=device)
    samples = torch.arange(64, device=device, dtype=torch.float32)
    zoom = torch.exp(-2j * math.pi * offset[..., None] * samples / 64).mean(-1)  # [64 cells, range bins]
    z = torch.einsum("bard,cr->bacd", z, zoom)

    array = z.new_zeros(len(z), 4, 4, RANGE_CELLS, DOPPLER_CELLS)
    for i, (row, col) in enumerate(VIRTUAL):
        array[:, row, col] = z[:, i]
    phase = math.pi * torch.arange(4, device=device)[:, None] * torch.sin(torch.deg2rad(beam_angles(device)[:BEAMS]))
    steer = torch.exp(-1j * phase)  # [4 antennas, 32 beams]
    azimuth = torch.einsum("becrd,ca->berad", array[:, 2:], steer).abs().mean(1)  # the two full rows
    elevation = torch.einsum("becrd,ea->bcrad", array[:, :, 2:], steer).abs().mean(1)  # the two full columns
    return torch.cat([azimuth, elevation], 2)
