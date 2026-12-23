from __future__ import annotations

from collections import Counter
from functools import cached_property
from typing import TYPE_CHECKING, Iterable

import numpy as np

from .energy import eedf

if TYPE_CHECKING:
    from ..particles import ElectronCascadeResult


class Diagnostics:
    def __init__(self, cascades: Iterable[ElectronCascadeResult]):
        self.cascades = tuple(cascades)

    @cached_property
    def trajectories(self):
        return tuple(t for c in self.cascades for t in c.trajectories)

    @cached_property
    def collisions(self):
        return tuple(event for t in self.trajectories for event in t.collisions)

    @cached_property
    def ionizations(self):
        return tuple(e for e in self.collisions if e.kind == "ionization")

    @cached_property
    def positions_m(self):
        return np.asarray([e.position for e in self.ionizations], dtype=float).reshape(-1, 2)

    def summary(self):
        primary = len(self.cascades)
        tracks = self.trajectories
        kinds = Counter(e.kind for e in self.collisions)
        status = Counter(t.status for t in tracks)
        duration = sum(t.time[-1] - t.time[0] for t in tracks)
        return {
            "primary_electrons": primary,
            "tracked_electrons": len(tracks),
            "tracked_secondaries": sum(max(0, len(c.trajectories) - 1) for c in self.cascades),
            "elastic": kinds["elastic"],
            "excitations": kinds["excitation"],
            "ionizations": kinds["ionization"],
            "ionizations_per_primary": kinds["ionization"] / primary if primary else None,
            "mean_track_time_ns": float(duration * 1e9 / len(tracks)) if tracks else None,
            "completed": status["completed"],
            "left_domain": status["left_domain"],
            "thermalized": status["thermalized"],
            "truncated_cascades": sum(c.truncated for c in self.cascades),
            "evaluations": sum(t.evaluations for t in tracks),
        }

    def ionization_map(self, bins=(80, 60), bounds_m=None):
        x, y = self.positions_m.T
        return np.histogram2d(x, y, bins=bins, range=bounds_m)

    def ionization_profile(self, bins=80, x_range_m=None):
        return np.histogram(self.positions_m[:, 0], bins=bins, range=x_range_m)

    def eedf(self, bins=100, energy_range=None):
        return eedf(self.trajectories, bins, energy_range)
