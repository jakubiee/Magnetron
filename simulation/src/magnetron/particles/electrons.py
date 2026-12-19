from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import isfinite
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

from ..collisions import (
    ArgonCollisionData,
    ArgonGas,
    CollisionEvent,
    ParticleBirth,
    handle_collision,
)
from ..constants import ELECTRON_CHARGE_TO_MASS, ELECTRON_MASS, ELEMENTARY_CHARGE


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

    def _inside(self, x: float, y: float) -> bool:
        return self.inside_domain is None or bool(self.inside_domain(x, y))

    def _rhs(self, time: float, state: np.ndarray) -> np.ndarray:
        x, y, vx, vy, vz = state[:5]
        derivative = np.empty_like(state)
        derivative[0] = vx
        derivative[1] = vy
        if not self._inside(x, y):
            derivative[2:] = 0.0
            return derivative

        ex, ey, ez = self.electric_field(x, y)
        bx, by, bz = self.magnetic_field(x, y)
        if not all(map(isfinite, (ex, ey, ez, bx, by, bz))):
            raise ValueError(f"Non-finite field encountered at x={x}, y={y}.")

        derivative[2] = ELECTRON_CHARGE_TO_MASS * (ex + vy * bz - vz * by)
        derivative[3] = ELECTRON_CHARGE_TO_MASS * (ey + vz * bx - vx * bz)
        derivative[4] = ELECTRON_CHARGE_TO_MASS * (ez + vx * by - vy * bx)

        if self.collision_data is not None:
            velocity = state[2:5]
            speed = np.sqrt(np.dot(velocity, velocity))
            energy_ev = 0.5 * ELECTRON_MASS * speed**2 / ELEMENTARY_CHARGE
            sigma = self.collision_data.total_cross_section(energy_ev)
            derivative[5] = self.gas_density * sigma * speed
        return derivative

    def solve(
        self,
        initial_position,
        initial_velocity,
        duration,
        *,
        max_step,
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

        if not self._inside(x0, y0):
            raise ValueError("Initial position is outside the simulation domain.")

        def left_domain(time, event_state):
            return 1.0 if self._inside(event_state[0], event_state[1]) else -1.0

        left_domain.terminal = True
        left_domain.direction = -1

        def collision_reached(time, event_state):
            return event_state[5] - collision_threshold

        collision_reached.terminal = True
        collision_reached.direction = 1

        events = [left_domain] if self.inside_domain is not None else []
        if self.collision_data is not None:
            events.append(collision_reached)

        times = [np.array([0.0])]
        states = [state.reshape(5, 1)]
        collisions = []
        products = []
        current_time = 0.0
        status = "completed"
        evaluations = 0

        while current_time < duration:
            initial = state
            if self.collision_data is not None:
                if np.linalg.norm(state[2:5]) < 1e3:
                    status = "thermalized"
                    break
                collision_threshold = -np.log(max(self.rng.random(), np.finfo(float).tiny))
                initial = np.append(state, 0.0)

            solution = solve_ivp(
                self._rhs,
                (current_time, duration),
                initial,
                method="DOP853",
                max_step=max_step,
                rtol=rtol,
                atol=atol,
                events=events or None,
            )
            if not solution.success:
                raise RuntimeError(solution.message)

            evaluations += solution.nfev
            start = np.searchsorted(solution.t, current_time, side="right")
            if start < solution.t.size:
                times.append(solution.t[start:])
                states.append(solution.y[:5, start:])
            current_time = float(solution.t[-1])
            if self.inside_domain is not None and solution.t_events[0].size:
                status = "left_domain"
                break
            if solution.status == 0:
                break

            state = handle_collision(
                self.collision_data,
                self.rng,
                current_time,
                solution.y[:5, -1],
                collisions,
                products,
            )
            states[-1][:, -1] = state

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
