from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import isfinite
from typing import Callable

import numpy as np

from ..collisions import (
    ArgonCollisionData,
    ArgonGas,
    CollisionEvent,
    ParticleBirth,
    handle_collision,
)
from .integrators import ElectronDynamics, boris, dop853


@dataclass
class TrajectoryResult:
    time: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    status: str
    message: str
    collisions: list[CollisionEvent] = field(default_factory=list)
    products: list[ParticleBirth] = field(default_factory=list)
    evaluations: int = 0


@dataclass
class ElectronCascadeResult:
    trajectories: list[TrajectoryResult] = field(default_factory=list)
    truncated: bool = False

    @property
    def collisions(self) -> list[CollisionEvent]:
        return [
            collision
            for trajectory in self.trajectories
            for collision in trajectory.collisions
        ]

    @property
    def ionizations(self) -> list[CollisionEvent]:
        return [
            collision for collision in self.collisions if collision.kind == "ionization"
        ]


@dataclass
class _Track:
    time: float
    state: np.ndarray
    times: list[np.ndarray] = field(init=False)
    states: list[np.ndarray] = field(init=False)
    collisions: list[CollisionEvent] = field(default_factory=list)
    products: list[ParticleBirth] = field(default_factory=list)
    status: str = "completed"
    evaluations: int = 0
    collision_depth: float | None = None

    def __post_init__(self):
        self.times = [np.array([self.time])]
        self.states = [self.state.reshape(5, 1)]

    def result(self):
        messages = {
            "completed": "Trajectory reached the requested duration.",
            "left_domain": "Trajectory left the simulation domain.",
            "thermalized": "Electron energy became very low in this simplified model.",
        }
        states = np.concatenate(self.states, axis=1).T
        return TrajectoryResult(
            time=np.concatenate(self.times),
            position=states[:, :2],
            velocity=states[:, 2:5],
            status=self.status,
            message=messages[self.status],
            collisions=self.collisions,
            products=self.products,
            evaluations=self.evaluations,
        )


class ElectronTrajectory:
    def __init__(
        self,
        electric_field: Callable,
        magnetic_field: Callable,
        inside_domain: Callable | None = None,
        gas: ArgonGas | None = None,
        collision_data: ArgonCollisionData | None = None,
        seed: int | None = None,
    ):
        self.electric_field = electric_field
        self.magnetic_field = magnetic_field
        self.inside_domain = inside_domain
        self.gas = gas
        self.collision_data = collision_data
        self.rng = np.random.default_rng(seed)

        if (gas is None) != (collision_data is None):
            raise ValueError("Provide both gas and collision_data.")

        self.gas_density = gas.number_density() if gas is not None else None

    def solve(
        self,
        initial_position,
        initial_velocity,
        duration,
        *,
        max_step,
        method="dop853",
        rtol=1e-8,
        atol=1e-10,
    ) -> TrajectoryResult:
        if not isfinite(duration) or duration <= 0:
            raise ValueError("Duration must be positive.")

        method = self._validate_integrator(method, max_step)
        dynamics = self._dynamics()
        track = self._start_track(dynamics, 0.0, initial_position, initial_velocity)
        self._advance_track(track, dynamics, duration, max_step, method, rtol, atol)
        return track.result()

    @staticmethod
    def _validate_integrator(method, max_step):
        if not max_step > 0:
            raise ValueError("max_step must be positive.")
        method = method.lower()
        if method not in ("dop853", "boris"):
            raise ValueError("Method must be 'dop853' or 'boris'.")
        return method

    def _dynamics(self):
        return ElectronDynamics(
            self.electric_field, self.magnetic_field, self.inside_domain,
            self.collision_data, self.gas_density,
        )

    @staticmethod
    def _start_track(dynamics, time, position, velocity):
        x, y = map(float, position)
        vx, vy, vz = map(float, velocity)
        state = np.array([x, y, vx, vy, vz], dtype=float)
        if not np.isfinite(state).all():
            raise ValueError("Initial state must be finite.")
        if not dynamics.inside(x, y):
            raise ValueError("Initial position is outside the simulation domain.")
        return _Track(time, state)

    def _advance_track(self, track, dynamics, stop, max_step, method, rtol, atol):
        while track.status == "completed" and track.time < stop:
            if self.collision_data is not None and track.collision_depth is None:
                if np.linalg.norm(track.state[2:5]) < 1e3:
                    track.status = "thermalized"
                    break
                track.collision_depth = -np.log(
                    max(self.rng.random(), np.finfo(float).tiny)
                )

            args = (dynamics, track.state, track.time, stop, max_step, track.collision_depth)
            if method == "boris":
                segment = boris(*args)
            else:
                segment = dop853(*args, rtol=rtol, atol=atol)

            track.evaluations += segment.evaluations
            first_new = np.searchsorted(segment.time, track.time, side="right")
            if first_new < segment.time.size:
                track.times.append(segment.time[first_new:])
                track.states.append(segment.states[:, first_new:])
            track.time = float(segment.time[-1])
            track.state = segment.states[:, -1]
            track.collision_depth = segment.remaining_collision_depth
            if segment.status != "collision":
                track.status = segment.status
                break

            track.state = handle_collision(
                self.collision_data, self.rng, track.time, track.state,
                track.collisions, track.products,
            )
            track.states[-1][:, -1] = track.state

    def solve_cascade(
        self,
        initial_position,
        initial_velocity,
        duration,
        *,
        max_step,
        method="dop853",
        max_electrons=1000,
        rtol=1e-8,
        atol=1e-10,
    ) -> ElectronCascadeResult:
        if self.gas is None:
            raise ValueError("Electron cascades require gas and collision data.")
        if not isfinite(duration) or duration <= 0:
            raise ValueError("Duration must be positive.")
        if not max_step > 0:
            raise ValueError("max_step must be positive.")
        if max_electrons < 1:
            raise ValueError("max_electrons must be at least 1.")

        pending = deque(
            [
                (
                    0.0,
                    np.asarray(initial_position, dtype=float),
                    np.asarray(initial_velocity, dtype=float),
                )
            ]
        )
        cascade = ElectronCascadeResult()

        while pending and len(cascade.trajectories) < max_electrons:
            birth_time, position, velocity = pending.popleft()
            remaining_time = duration - birth_time
            if remaining_time <= 0:
                continue

            trajectory = self.solve(
                position,
                velocity,
                remaining_time,
                max_step=max_step,
                method=method,
                rtol=rtol,
                atol=atol,
            )
            trajectory.time += birth_time

            for collision in trajectory.collisions:
                collision.time += birth_time

            for product in trajectory.products:
                product.time += birth_time
                if product.species == "electron" and product.time < duration:
                    pending.append((product.time, product.position, product.velocity))

            cascade.trajectories.append(trajectory)

        cascade.truncated = bool(pending)
        return cascade


class ElectronPopulation:
    """Advance the electron cascades to each shared synchronization time."""

    def __init__(
        self, solver, launches, *, max_step, method="dop853", max_electrons=1000,
        rtol=1e-8, atol=1e-10,
    ):
        if solver.gas is None:
            raise ValueError("Electron cascades require gas and collision data.")
        if max_electrons < 1:
            raise ValueError("max_electrons must be positive.")
        self._solver = solver
        self._method = solver._validate_integrator(method, max_step)
        self._dynamics = solver._dynamics()
        self._max_step = max_step
        self._max_electrons = max_electrons
        self._rtol = rtol
        self._atol = atol
        self._time = 0.0
        self._cascades = [
            [solver._start_track(self._dynamics, 0.0, position, velocity)]
            for position, velocity in launches
        ]
        self._truncated = [False] * len(self._cascades)

    def advance(self, start, stop):
        if start != self._time or not isfinite(stop) or stop <= start:
            raise ValueError("Electron population requires consecutive time intervals.")

        for index, tracks in enumerate(self._cascades):
            # Iterating by index allows electrons born during this interval to
            # advance from their birth time to the same synchronization point.
            track_index = 0
            while track_index < len(tracks):
                track = tracks[track_index]
                track_index += 1
                first_new_product = len(track.products)
                self._solver._advance_track(
                    track, self._dynamics, stop, self._max_step, self._method,
                    self._rtol, self._atol,
                )
                for product in track.products[first_new_product:]:
                    if product.species != "electron":
                        continue
                    if len(tracks) == self._max_electrons:
                        self._truncated[index] = True
                        continue
                    tracks.append(self._solver._start_track(
                        self._dynamics, product.time, product.position, product.velocity
                    ))
        self._time = stop

    def results(self):
        return [
            ElectronCascadeResult([track.result() for track in tracks], truncated)
            for tracks, truncated in zip(self._cascades, self._truncated, strict=True)
        ]
