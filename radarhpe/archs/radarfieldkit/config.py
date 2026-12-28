# From the RadarFieldKit repository (radarfieldkit/config.py, MIT License), unchanged:
# https://github.com/DandongExpress/RadarFieldKit
"""Operating profiles (Table VII of the paper) and the description of a radar lattice."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Profile:
    name: str
    rho_s: float  # share of the range-angle plane that is processed per person
    rho_d: float  # share of the Doppler axis that is processed
    max_people: int


# Ordered: a later profile processes more, costs more and is more accurate.
PROFILES = (
    Profile("Ultra-Light", 0.08, 0.20, 1),
    Profile("Light", 0.12, 0.25, 2),
    Profile("Balanced", 0.18, 0.30, 3),
    Profile("Precise", 0.25, 0.35, 4),
    Profile("Ultra-Precise", 0.35, 0.40, 5),
)


@dataclass(frozen=True)
class Lattice:
    """The range-angle-Doppler grid of one radar, and the sizes of a human body on it. A tensor is [E, R, A, D]: A counts azimuth
    beams, uniform in sin(azimuth), and E elevation beams. Zero velocity is in the middle of the Doppler axis."""

    range_bins: int
    beams: int
    elevations: int  # 1 for a radar whose antennas form a single row
    doppler_bins: int  # length of the full Doppler axis, to which rho_d refers
    stored_doppler: int  # Doppler bins that the tensor holds, centred on zero velocity
    range_resolution: float  # m
    doppler_resolution: float  # m/s
    # PAIP
    v_static: float  # m/s; anything slower counts as static
    threshold_db: float  # a proposal is a region within this distance of the strongest cell
    min_area: int  # bins
    max_area: int  # bins
    max_extent: tuple  # (m along range, sin azimuth): largest footprint of one adult, including the width of a beam
    # PBIP
    slices: int  # range bins around the person at which boxes are placed
    boxes: tuple  # ((range bins, first beam, last beam + 1), ...): the boxes at every slice
    doppler_bands: int  # even; every box is read once per band and elevation beam

    @property
    def zero_doppler(self):
        return self.stored_doppler // 2

    @property
    def velocity(self):
        return (np.arange(self.stored_doppler) - self.zero_doppler) * self.doppler_resolution

    @property
    def queries(self):
        """N_q of the paper: the number of boxes per person"""
        return self.slices * len(self.boxes)

    @property
    def values(self):
        """Sums per box"""
        return self.doppler_bands * self.elevations

    @property
    def size(self):
        """RAD of the paper, with all angle cells"""
        return self.range_bins * self.beams * self.elevations * self.doppler_bins

    @property
    def person_area(self):
        """A_person of the paper: largest number of range-angle bins of one proposal"""
        r, a = self.max_extent
        rows, cols = np.ceil(r / self.range_resolution), np.ceil(a * self.beams / 2)
        return int(min(rows, self.range_bins) * min(cols, self.beams))


def load_config(path):
    import yaml

    with open(path) as f:
        c = yaml.safe_load(f)
    c["lattice"] = Lattice(**{k: _tuple(v) for k, v in c["lattice"].items()})
    return c


def _tuple(v):
    return tuple(_tuple(x) for x in v) if isinstance(v, list) else v
