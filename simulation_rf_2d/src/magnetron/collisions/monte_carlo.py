from dataclasses import dataclass

import numpy as np

from ..constants import ELECTRON_MASS, ELEMENTARY_CHARGE
from .cross_sections import ArgonCollisionData


@dataclass
class ParticleBirth:
    time: float
    position: np.ndarray
    velocity: np.ndarray
    species: str


@dataclass
class CollisionEvent:
    time: float
    position: np.ndarray
    energy_before_ev: float
    energy_after_ev: float
    kind: str
    process_name: str = ""


def _energy_ev(velocity: np.ndarray) -> float:
    speed = np.linalg.norm(velocity)
    return float(0.5 * ELECTRON_MASS * speed**2 / ELEMENTARY_CHARGE)


def _random_direction(rng: np.random.Generator) -> np.ndarray:
    z = rng.uniform(-1.0, 1.0)
    phi = rng.uniform(0.0, 2.0 * np.pi)
    radius = np.sqrt(1.0 - z**2)

    return np.array(
        [
            radius * np.cos(phi),
            radius * np.sin(phi),
            z,
        ]
    )


def _velocity_from_energy(energy_ev: float, direction: np.ndarray) -> np.ndarray:
    energy_ev = max(0.0, energy_ev)
    speed = np.sqrt(2.0 * energy_ev * ELEMENTARY_CHARGE / ELECTRON_MASS)
    return speed * direction


def handle_collision(
    data: ArgonCollisionData,
    rng: np.random.Generator,
    time: float,
    state: np.ndarray,
    collisions: list[CollisionEvent],
    products: list[ParticleBirth],
) -> np.ndarray:
    state = state.copy()
    position = state[:2].copy()
    velocity = state[2:5].copy()
    energy_before = _energy_ev(velocity)

    cross_sections = data.cross_sections(energy_before)
    total = float(np.sum(cross_sections))
    if total <= 0.0:
        return state

    probabilities = cross_sections / total
    process_index = int(rng.choice(len(cross_sections), p=probabilities))

    if process_index == 0:
        kind = "elastic"
        process_name = "elastic"
        energy_after = energy_before

    elif process_index <= len(data.excitations):
        kind = "excitation"
        channel = data.excitations[process_index - 1]
        process_name = channel.name
        energy_after = max(0.0, energy_before - channel.threshold_ev)
        products.append(
            ParticleBirth(
                time=time,
                position=position.copy(),
                velocity=np.zeros(3),
                species="Ar*",
            )
        )

    else:
        kind = "ionization"
        process_name = "ionization"
        available_energy = max(
            0.0,
            energy_before - data.ionization_threshold_ev,
        )
        energy_after = 0.5 * available_energy
        secondary_energy = 0.5 * available_energy

        secondary_velocity = _velocity_from_energy(
            secondary_energy,
            _random_direction(rng),
        )
        products.append(
            ParticleBirth(
                time=time,
                position=position.copy(),
                velocity=secondary_velocity,
                species="electron",
            )
        )
        products.append(
            ParticleBirth(
                time=time,
                position=position.copy(),
                velocity=np.zeros(3),
                species="Ar+",
            )
        )

    new_direction = _random_direction(rng)
    state[2:5] = _velocity_from_energy(energy_after, new_direction)

    collisions.append(
        CollisionEvent(
            time=time,
            position=position,
            energy_before_ev=energy_before,
            energy_after_ev=energy_after,
            kind=kind,
            process_name=process_name,
        )
    )

    return state
