# From the RadarFieldKit repository (radarfieldkit/paip.py, MIT License), unchanged:
# https://github.com/DandongExpress/RadarFieldKit
"""PAIP: from a range-angle-Doppler tensor to at most M_max regions with one person each (Section V-B)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class Proposal:
    centre: tuple  # energy-weighted centroid in bins (range, beam)
    box: tuple  # (first range bin, last + 1, first beam, last + 1)
    energy: float


def active_map(tensor, lattice):
    """Steps 1 and 2: drop slow Doppler bins, add up the power of the others. [E, R, A, D] -> [R, A]"""
    moving = np.abs(lattice.velocity) > lattice.v_static
    first, last = np.flatnonzero(~moving)[[0, -1]]  # the static bins are contiguous, so two slices replace a mask
    low, high = tensor[..., :first], tensor[..., last + 1 :]
    return np.einsum("erad,erad->ra", low, low) + np.einsum("erad,erad->ra", high, high)


def components(power, lattice):
    """Step 3: connected regions of the active map that can be one human body, strongest first."""
    peak = power.max()
    if not peak > 0:
        return []
    mask = power > peak * 10 ** (-lattice.threshold_db / 10)
    label, count = ndimage.label(mask, structure=np.ones((3, 3), int))
    found = []
    for i, (rows, cols) in enumerate(ndimage.find_objects(label), 1):
        inside = label[rows, cols] == i
        area = int(inside.sum())
        length = (rows.stop - rows.start) * lattice.range_resolution
        width = (cols.stop - cols.start) * 2 / lattice.beams
        if not lattice.min_area <= area <= lattice.max_area or length > lattice.max_extent[0] or width > lattice.max_extent[1]:
            continue
        p = power[rows, cols] * inside
        energy = float(p.sum())
        r = float(p.sum(1) @ np.arange(rows.start, rows.stop)) / energy
        a = float(p.sum(0) @ np.arange(cols.start, cols.stop)) / energy
        found.append(Proposal((r, a), (rows.start, rows.stop, cols.start, cols.stop), energy))
    return sorted(found, key=lambda x: -x.energy)


def propose(tensor, lattice, max_people):
    """All four steps. Regions beyond ``max_people`` are dropped, weakest first."""
    return components(active_map(tensor, lattice), lattice)[:max_people]


def uniform_grid(lattice, max_people):
    """PRISM-NP: ``max_people`` equal boxes side by side over the field of view, whatever the frame shows."""
    edges = np.linspace(0, lattice.beams, max_people + 1).round().astype(int)
    middle = (lattice.range_bins - 1) / 2
    return [Proposal((middle, (a0 + a1 - 1) / 2), (0, lattice.range_bins, a0, a1), 0.0) for a0, a1 in zip(edges[:-1], edges[1:])]
