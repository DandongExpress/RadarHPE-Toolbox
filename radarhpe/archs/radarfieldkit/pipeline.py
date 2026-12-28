# From the RadarFieldKit repository (radarfieldkit/pipeline.py, MIT License), unchanged:
# https://github.com/DandongExpress/RadarFieldKit
"""The complete system for one frame, and the four ablations of the paper."""

from __future__ import annotations

import time

import numpy as np

from .daop import select_profile
from .paip import propose, uniform_grid
from .pbip import BoxQueries, PrefixSum, SlidingWindow, Support

BALANCED = 2
# variant -> (proposals, operator, restricted to the support)
VARIANTS = {
    "full": ("paip", "prefix", True),
    "ND": ("paip", "prefix", True),  # always the Balanced profile, see Scheduler
    "NP": ("grid", "prefix", True),
    "SWG": ("paip", "window", True),
    "NB": ("paip", "window", False),
}


class Pipeline:
    """PAIP, PBIP and the regressor of one profile."""

    def __init__(self, lattice, profile, regressor=None, variant="full"):
        self.lattice, self.profile, self.regressor = lattice, profile, regressor
        self.proposals, self.operator, bounded = VARIANTS[variant]
        self.scope = profile if bounded else None
        self.queries = BoxQueries(lattice, Support.of(self.scope, lattice, 0).doppler)

    def people(self, tensor):
        if self.proposals == "grid":
            return uniform_grid(self.lattice, self.profile.max_people)
        return propose(tensor, self.lattice, self.profile.max_people)

    def aggregate(self, tensor, person):
        """The structure that answers the box queries of one person."""
        support = Support.of(self.scope, self.lattice, person.centre[0])
        block = support.cut(tensor)
        return support, PrefixSum(block) if self.operator == "prefix" else SlidingWindow(block, self.queries.size)

    def run(self, tensor, stages=False):
        """tensor [E, R, A, D] -> (proposals, poses). Without a regressor the box sums take the place of the poses.
        With ``stages``: (that, (ms for PAIP, ms per table, ms per person for queries and regressor))."""
        clock = time.perf_counter
        t0 = clock()
        people = self.people(tensor)
        t1 = clock()
        out, table = [], 0.0
        for p in people:
            t = clock()
            support, structure = self.aggregate(tensor, p)
            table += clock() - t
            sums = self.queries(structure, p.centre, support)
            out.append(self.regressor(sums) if self.regressor else sums)
        if not stages:
            return people, out
        n, rest = max(1, len(people)), clock() - t1 - table
        return (people, out), ((t1 - t0) * 1e3, table / n * 1e3, rest / n * 1e3)


class Scheduler:
    """All profiles in memory; DAOP picks one before every frame. ``fixed`` = 2 gives the ablation ND (always Balanced)."""

    def __init__(self, systems, wcet_table, fixed=None):
        self.systems, self.table, self.fixed = systems, list(wcet_table), fixed
        if np.any(np.diff(self.table) < 0):
            raise ValueError("the bounds must not decrease from one profile to the next")

    def run(self, tensor, deadline_ms):
        """-> (profile index, proposals, poses); (None, [], []) if no profile fits and the frame is dropped"""
        i = select_profile(self.table, deadline_ms) if self.fixed is None else self.fixed
        return (None, [], []) if i is None else (i, *self.systems[i].run(tensor))
