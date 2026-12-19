from dataclasses import dataclass, field

import numpy as np


@dataclass
class CrossSectionTable:
    energy_ev: np.ndarray
    sigma_m2: np.ndarray

    def __post_init__(self):
        self.energy_ev = np.asarray(self.energy_ev, dtype=float)
        self.sigma_m2 = np.asarray(self.sigma_m2, dtype=float)
        self.validate()

    def validate(self) -> None:
        if self.energy_ev.ndim != 1 or self.sigma_m2.ndim != 1:
            raise ValueError("Cross-section data must be one-dimensional.")

        if len(self.energy_ev) != len(self.sigma_m2) or len(self.energy_ev) < 2:
            raise ValueError("Invalid cross-section table.")

        if not np.all(np.isfinite(self.energy_ev)) or not np.all(
            np.isfinite(self.sigma_m2)
        ):
            raise ValueError("Cross-section data must contain only finite values.")

        if np.any(np.diff(self.energy_ev) <= 0):
            raise ValueError("Energy values must be strictly increasing.")

        if np.any(self.energy_ev < 0) or np.any(self.sigma_m2 < 0):
            raise ValueError("Energy and cross sections must be nonnegative.")

    def get(self, energy_ev: float) -> float:
        return float(
            np.interp(
                energy_ev,
                self.energy_ev,
                self.sigma_m2,
                left=0.0,
                right=0.0,
            )
        )


@dataclass
class ExcitationChannel:
    name: str
    threshold_ev: float
    cross_section: CrossSectionTable


@dataclass
class ArgonCollisionData:
    elastic: CrossSectionTable
    excitations: list[ExcitationChannel]
    ionization: CrossSectionTable
    ionization_threshold_ev: float
    total_energy_ev: np.ndarray = field(init=False, repr=False)
    total_sigma_m2: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        if not self.excitations:
            raise ValueError("At least one argon excitation channel is required.")
        channels = [
            (self.elastic, 0.0),
            *((c.cross_section, c.threshold_ev) for c in self.excitations),
            (self.ionization, self.ionization_threshold_ev),
        ]
        grid = []
        for table, threshold in channels:
            if not np.isfinite(threshold) or threshold < 0:
                raise ValueError("Invalid collision threshold.")
            lower = max(threshold, table.energy_ev[0])
            upper = table.energy_ev[-1]
            if lower > upper:
                raise ValueError("Collision threshold exceeds the table range.")
            grid.append(table.energy_ev)
            if lower > 0:
                grid.append([np.nextafter(lower, 0.0), lower])
            grid.append([np.nextafter(upper, np.inf)])

        self.total_energy_ev = np.unique(np.concatenate(grid))
        self.total_sigma_m2 = np.zeros_like(self.total_energy_ev)
        for table, threshold in channels:
            sigma = np.interp(
                self.total_energy_ev, table.energy_ev, table.sigma_m2, left=0.0, right=0.0
            )
            sigma[self.total_energy_ev < threshold] = 0.0
            self.total_sigma_m2 += sigma

    def cross_sections(self, energy_ev: float) -> np.ndarray:
        excitation_values = [
            channel.cross_section.get(energy_ev)
            if energy_ev >= channel.threshold_ev
            else 0.0
            for channel in self.excitations
        ]
        ionization = (
            self.ionization.get(energy_ev)
            if energy_ev >= self.ionization_threshold_ev
            else 0.0
        )
        return np.asarray(
            [self.elastic.get(energy_ev), *excitation_values, ionization],
            dtype=float,
        )

    def total_cross_section(self, energy_ev: float) -> float:
        return float(
            np.interp(
                energy_ev,
                self.total_energy_ev,
                self.total_sigma_m2,
                left=0.0,
                right=0.0,
            )
        )
