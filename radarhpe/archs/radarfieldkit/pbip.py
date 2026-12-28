# From the RadarFieldKit repository (radarfieldkit/pbip.py, MIT License), unchanged:
# https://github.com/DandongExpress/RadarFieldKit
"""PBIP: sums over boxes in constant time inside a bounded part of the tensor (Section V-C), and the sliding window it replaces."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Support:
    """Omega_s x Omega_d of one person: ``ranges`` (first, last + 1), all beams, and the kept Doppler bins. Its size is fixed by the
    profile before the frame arrives. The static bins are left out, and approaching and receding motion lie next to each other, so
    that the kept bins form one contiguous axis."""

    ranges: tuple
    doppler: np.ndarray

    @classmethod
    def of(cls, profile, lattice, centre):
        """``centre``: range bin of the person. ``profile`` None: no restriction (PRISM-NB)."""
        c = lattice
        length = c.range_bins if profile is None else max(1, round(profile.rho_s * c.range_bins))
        keep = c.stored_doppler if profile is None else round(profile.rho_d * c.doppler_bins)
        first = int(np.clip(round(centre) - (length - 1) // 2, 0, c.range_bins - length))
        moving = np.flatnonzero(np.abs(c.velocity) > c.v_static)
        nearest = np.argsort(np.abs(moving - c.zero_doppler), kind="stable")[:keep]
        return cls((first, first + length), np.sort(moving[nearest]))

    def cut(self, tensor):
        """The kept elements only, copied into one dense block [E, R, A, D]."""
        d, block = self.doppler, tensor[:, slice(*self.ranges)]
        gap = np.flatnonzero(np.diff(d) > 1)
        if len(gap) == 1:  # two slices are faster than an index list
            i = gap[0]
            return np.concatenate([block[..., d[0] : d[i] + 1], block[..., d[i + 1] : d[-1] + 1]], -1)
        return block[..., d]


def doppler_edges(doppler, zero, bands):
    """Edges of the bands on the axis of kept Doppler bins. Narrow next to zero velocity, where most human motion is, and wider
    outside. No band mixes approaching and receding motion."""
    middle, half = int((doppler < zero).sum()), bands // 2
    up = len(doppler) - middle

    def side(n):
        e = set(np.round(np.geomspace(1, n + 1, half + 1) - 1).astype(int).tolist())
        for i in range(n):  # rounding can merge narrow bands: take the next free bins instead
            if len(e) == half + 1:
                break
            e.add(i)
        return np.array(sorted(e))

    return np.concatenate([middle - side(middle)[::-1], middle + side(up)[1:]])


class PrefixSum:
    """Summed-volume table S (Eq. 9). ``sums`` answers any box with eight corner values (Eq. 10)."""

    def __init__(self, block):
        e, r, a, d = block.shape
        self.table = np.zeros((e, r + 1, a + 1, d + 1))
        body = self.table[:, 1:, 1:, 1:]
        np.cumsum(block, axis=3, dtype=np.float64, out=body)
        np.cumsum(body, axis=2, out=body)
        np.cumsum(body, axis=1, out=body)

    def sums(self, low, size, edges):
        """Boxes with lower corner ``low`` and ``size`` [Q, 2] in (range, beam), cut at the border, for every Doppler band
        between two ``edges`` -> [Q, E, bands]"""
        s, limit = self.table, np.array(self.table.shape[1:3]) - 1
        (r0, a0), (r1, a1) = np.clip(low, 0, limit).T, np.clip(low + size, 0, limit).T
        at = [s[:, r, a][:, :, edges] for r, a in ((r1, a1), (r0, a1), (r1, a0), (r0, a0))]  # four corners at all band edges
        plane = at[0] - at[1] - at[2] + at[3]  # [E, Q, edges]
        return np.maximum(plane[..., 1:] - plane[..., :-1], 0).transpose(1, 0, 2)


class SlidingWindow:
    """The operator that PBIP replaces: at every position, visit all range-angle cells under the window. Gives the same sums as
    PrefixSum. Used by PRISM-NB (whole tensor) and PRISM-SWG (inside the support)."""

    def __init__(self, block, sizes):
        e, r, a, d = block.shape
        self.maps = {}
        for nr, na in {tuple(map(int, s)) for s in sizes}:
            padded = np.zeros((e, r + 2 * (nr - 1), a + 2 * (na - 1), d), block.dtype)
            padded[:, nr - 1 : nr - 1 + r, na - 1 : na - 1 + a] = block
            rows, cols = r + nr - 1, a + na - 1  # every position at which the window touches the block
            out = np.zeros((e, rows, cols, d))
            for i in range(nr):
                for j in range(na):
                    out += padded[:, i : i + rows, j : j + cols]
            self.maps[nr, na] = out

    def sums(self, low, size, edges):
        out = np.zeros((len(low), next(iter(self.maps.values())).shape[0], len(edges) - 1))
        for (nr, na), m in self.maps.items():
            use = np.flatnonzero((size == (nr, na)).all(1))
            at = low[use] + (nr - 1, na - 1)
            inside = ((at >= 0) & (at < m.shape[1:3])).all(1)
            v = m[:, at[inside, 0], at[inside, 1]]  # [E, Q, D]
            out[use[inside]] = np.add.reduceat(v, edges[:-1], axis=-1).transpose(1, 0, 2)
        return out


class BoxQueries:
    """The fixed set of N_q boxes of one person, anchored at the range of the proposal (adaptation A3)."""

    def __init__(self, lattice, doppler):
        c = lattice
        self.edges = doppler_edges(doppler, c.zero_doppler, c.doppler_bands)
        slices = np.repeat(np.arange(c.slices) - c.slices // 2, len(c.boxes))
        bins, first, last = np.tile(np.array(c.boxes, int), (c.slices, 1)).T
        self.low = np.stack([slices - bins // 2, first], 1)  # from the range bin of the person, first beam
        self.size = np.stack([bins, last - first], 1)

    def __call__(self, structure, centre, support):
        """Box sums from a PrefixSum or a SlidingWindow -> [N_q, E * bands]"""
        low = self.low + (round(centre[0]) - support.ranges[0], 0)
        return structure.sums(low, self.size, self.edges).reshape(len(low), -1)
