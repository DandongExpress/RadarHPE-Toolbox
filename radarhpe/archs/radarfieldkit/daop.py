# From the RadarFieldKit repository (radarfieldkit/daop.py, MIT License), unchanged:
# https://github.com/DandongExpress/RadarFieldKit
"""DAOP: execution-time bounds of the profiles (Eq. 4) and the choice of a profile for a deadline (Eq. 2), Section V-A."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

import numpy as np

from .config import PROFILES

MARGIN = 1.05  # on top of the 99.9th percentile of the micro-benchmarks
QUANTILE = 99.9


@dataclass(frozen=True)
class WcetModel:
    """Eq. 4 with the constants already divided by F_platform, so that the result is in ms:
    T = c1 RAD + c2 M_max rho_s rho_d RAD + c3 M_max (A_person D + N_q) + T_sw
    Every person has its own support, so the second term is paid once per person (factor M_max)."""

    c1: float
    c2: float
    c3: float
    t_sw: float

    def bound(self, profile, lattice):
        rad, people = lattice.size, profile.max_people
        person = lattice.person_area * lattice.doppler_bins + lattice.queries
        return self.c1 * rad + self.c2 * people * profile.rho_s * profile.rho_d * rad + self.c3 * people * person + self.t_sw

    def table(self, lattice, profiles=PROFILES):
        return [self.bound(p, lattice) for p in profiles]

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))


def select_profile(table, deadline_ms):
    """Index of the most accurate profile whose bound fits the deadline; None if not even the first one does (the frame is dropped).
    ``table`` holds the bounds in ms, in increasing order. It never looks at the frame or at measured times."""
    best = None
    for i, bound in enumerate(table):
        if bound <= deadline_ms:
            best = i
    return best


def calibrate(systems, frames, repeats=3):
    """Constants of Eq. 4 for this machine. ``systems``: one Pipeline per profile; ``frames``: tensors with many people. Every stage is
    timed on every frame, the 99.9th percentile plus 5 % is divided by the loop count of the stage, and the largest constant over
    the profiles is kept."""
    c1, c2, c3, lookup = [], [], [], []
    for system in systems:
        lattice, profile = system.lattice, system.profile
        times = np.array([system.run(f, stages=True)[1] for _ in range(repeats) for f in frames])  # [N, (scan, per table, per person)]
        scan, table, person = np.percentile(times, QUANTILE, axis=0) * MARGIN
        c1.append(scan / lattice.size)
        c2.append(table / (profile.rho_s * profile.rho_d * lattice.size))
        c3.append(person / (lattice.person_area * lattice.doppler_bins + lattice.queries))
    for _ in range(10000):
        t = time.perf_counter()
        select_profile([1, 2, 3, 4, 5], 4.5)
        lookup.append((time.perf_counter() - t) * 1e3)
    return WcetModel(max(c1), max(c2), max(c3), float(np.percentile(lookup, QUANTILE) * MARGIN))
