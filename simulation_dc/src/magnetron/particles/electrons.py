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
        x0, y0 = map(float, initial_position)
        vx0, vy0, vz0 = map(float, initial_velocity)

        if not isfinite(duration) or duration <= 0:
            raise ValueError("Duration must be positive.")
        if not max_step > 0:
            raise ValueError("max_step must be positive.")

        state = np.array([x0, y0, vx0, vy0, vz0], dtype=float)

        method = method.lower()
        if method not in ("dop853", "boris"):
            raise ValueError("Method must be 'dop853' or 'boris'.")
        if not np.isfinite(state).all():
            raise ValueError("Initial state must be finite.")
        dynamics = ElectronDynamics(
            self.electric_field, self.magnetic_field, self.inside_domain,
            self.collision_data, self.gas_density,
        )
        if not dynamics.inside(x0, y0):
            raise ValueError("Initial position is outside the simulation domain.")

        times = [np.array([0.0])]
        states = [state.reshape(5, 1)]
        collisions = []
        products = []
        current_time = 0.0
        status = "completed"
        evaluations = 0

        while current_time < duration:
            collision_threshold = None
            if self.collision_data is not None:
                if np.linalg.norm(state[2:5]) < 1e3:
                    status = "thermalized"
                    break
                collision_threshold = -np.log(max(self.rng.random(), np.finfo(float).tiny))

            args = (dynamics, state, current_time, duration, max_step, collision_threshold)
            if method == "boris":
                segment = boris(*args)
            else:
                segment = dop853(*args, rtol=rtol, atol=atol)

            evaluations += segment.evaluations
            start = np.searchsorted(segment.time, current_time, side="right")
            if start < segment.time.size:
                times.append(segment.time[start:])
                states.append(segment.states[:, start:])
            current_time = float(segment.time[-1])
            status = segment.status
            if status != "collision":
                break

            state = handle_collision(
                self.collision_data,
                self.rng,
                current_time,
                segment.states[:, -1],
                collisions,
                products,
            )
            states[-1][:, -1] = state
            status = "completed"

        messages = {
            "completed": "Trajectory reached the requested duration.",
            "left_domain": "Trajectory left the simulation domain.",
            "thermalized": "Electron energy became very low in this simplified model.",
        }

        states_array = np.concatenate(states, axis=1).T
        return TrajectoryResult(
            time=np.concatenate(times),
            position=states_array[:, :2],
            velocity=states_array[:, 2:5],
            status=status,
            message=messages[status],
            collisions=collisions,
            products=products,
            evaluations=evaluations,
        )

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
