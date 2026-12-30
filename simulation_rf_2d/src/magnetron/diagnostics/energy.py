import numpy as np

from ..constants import ELECTRON_MASS, ELEMENTARY_CHARGE


def energy_intervals(trajectory):
    time = trajectory.time
    velocity = trajectory.velocity
    dt = np.diff(time)
    if np.any(dt < 0):
        raise ValueError("Trajectory times must be nondecreasing.")
    energy = np.einsum("ij,ij->i", velocity, velocity) * (
        0.5 * ELECTRON_MASS / ELEMENTARY_CHARGE
    )
    end = energy[1:].copy()
    for event in trajectory.collisions:
        index = np.searchsorted(time, event.time)
        if 0 < index < len(time) and time[index] == event.time:
            end[index - 1] = event.energy_before_ev
    return 0.5 * (energy[:-1] + end), dt


def eedf(trajectories, bins=100, energy_range=None):
    if energy_range is None and np.isscalar(bins):
        peak = max(
            (energy_intervals(t)[0].max(initial=0.0) for t in trajectories),
            default=0.0,
        )
        energy_range = (0.0, peak or 1.0)
    edges = np.histogram_bin_edges([], bins=bins, range=energy_range)
    widths = np.diff(edges)
    if not np.all(np.isfinite(edges)) or np.any(widths <= 0):
        raise ValueError("Energy edges must be finite and strictly increasing.")
    residence = np.zeros_like(widths, dtype=float)
    for trajectory in trajectories:
        energy, dt = energy_intervals(trajectory)
        residence += np.histogram(energy, bins=edges, weights=dt)[0]
    total = residence.sum()
    if total > 0:
        residence /= total * widths
    return residence, edges
