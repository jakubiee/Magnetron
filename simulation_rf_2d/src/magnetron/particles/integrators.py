from dataclasses import dataclass
from math import hypot, isfinite
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

from ..collisions import ArgonCollisionData
from ..constants import ELECTRON_CHARGE_TO_MASS, ELECTRON_MASS, ELEMENTARY_CHARGE


@dataclass
class Segment:
    time: np.ndarray
    states: np.ndarray
    status: str
    evaluations: int
    remaining_collision_depth: float | None = None


@dataclass
class ElectronDynamics:
    electric_field: Callable
    magnetic_field: Callable
    inside_domain: Callable | None
    collision_data: ArgonCollisionData | None
    gas_density: float | None

    def inside(self, x, y):
        return self.inside_domain is None or bool(self.inside_domain(x, y))

    def fields(self, x, y):
        ex, ey, ez = self.electric_field(x, y)
        bx, by, bz = self.magnetic_field(x, y)
        if not all(map(isfinite, (ex, ey, ez, bx, by, bz))):
            raise ValueError(f"Non-finite field encountered at x={x}, y={y}.")
        return ex, ey, ez, bx, by, bz

    def rate(self, speed):
        energy = 0.5 * ELECTRON_MASS * speed**2 / ELEMENTARY_CHARGE
        return self.gas_density * self.collision_data.total_cross_section(energy) * speed

    def rhs(self, time, state):
        x, y, vx, vy, vz = state[:5]
        derivative = np.empty_like(state)
        derivative[:2] = vx, vy
        if not self.inside(x, y):
            derivative[2:] = 0.0
            return derivative

        ex, ey, ez, bx, by, bz = self.fields(x, y)
        derivative[2] = ELECTRON_CHARGE_TO_MASS * (ex + vy * bz - vz * by)
        derivative[3] = ELECTRON_CHARGE_TO_MASS * (ey + vz * bx - vx * bz)
        derivative[4] = ELECTRON_CHARGE_TO_MASS * (ez + vx * by - vy * bx)
        if self.collision_data is not None:
            velocity = state[2:5]
            derivative[5] = self.rate(np.sqrt(np.dot(velocity, velocity)))
        return derivative


def dop853(dynamics, state, start, stop, max_step, threshold, *, rtol, atol):
    def left_domain(time, point):
        return 1.0 if dynamics.inside(point[0], point[1]) else -1.0

    def collision(time, point):
        return point[5] - threshold

    left_domain.terminal = collision.terminal = True
    left_domain.direction = -1
    collision.direction = 1
    events = [left_domain] if dynamics.inside_domain is not None else []
    if threshold is not None:
        events.append(collision)
        state = np.append(state, 0.0)

    solution = solve_ivp(
        dynamics.rhs, (start, stop), state, method="DOP853",
        max_step=max_step, rtol=rtol, atol=atol, events=events or None,
    )
    if not solution.success:
        raise RuntimeError(solution.message)

    status = "completed"
    if solution.status == 1:
        exited = dynamics.inside_domain is not None and solution.t_events[0].size
        status = "left_domain" if exited else "collision"
    remaining_depth = None
    if threshold is not None and status == "completed":
        remaining_depth = threshold - float(solution.y[5, -1])
    return Segment(
        solution.t, solution.y[:5], status, solution.nfev, remaining_depth
    )


def _rotate(vx, vy, vz, fields, dt):
    ex, ey, ez, bx, by, bz = fields
    half = 0.5 * ELECTRON_CHARGE_TO_MASS * dt
    ux, uy, uz = vx + half * ex, vy + half * ey, vz + half * ez
    tx, ty, tz = half * bx, half * by, half * bz
    px = ux + uy * tz - uz * ty
    py = uy + uz * tx - ux * tz
    pz = uz + ux * ty - uy * tx
    scale = 2.0 / (1.0 + tx * tx + ty * ty + tz * tz)
    return (
        ux + scale * (py * tz - pz * ty) + half * ex,
        uy + scale * (pz * tx - px * tz) + half * ey,
        uz + scale * (px * ty - py * tx) + half * ez,
    )


def boris(dynamics, state, start, stop, max_step, threshold):
    if not isfinite(max_step):
        raise ValueError("Boris requires a finite max_step.")
    x, y, vx, vy, vz = map(float, state)
    time = start
    samples = [(time, x, y, vx, vy, vz)]
    evaluations = 0
    status = "completed"
    rate = dynamics.rate(hypot(vx, vy, vz)) if threshold is not None else 0.0
    event_tol = max(min(max_step, stop - start) * 1e-7, 4 * np.spacing(stop))
    step = max_step

    while time < stop:
        dt = min(step, stop - time)
        if time + dt <= time:
            raise RuntimeError("Boris step is too small to advance time.")
        mx, my = x + 0.5 * dt * vx, y + 0.5 * dt * vy
        if not dynamics.inside(mx, my):
            if dt <= event_tol:
                status = "left_domain"
                break
            step = 0.5 * dt
            continue

        fields = dynamics.fields(mx, my)
        evaluations += 1
        omega = abs(ELECTRON_CHARGE_TO_MASS) * hypot(*fields[3:])
        if omega * dt > 0.25:
            step = 0.24 / omega
            continue

        wx, wy, wz = _rotate(vx, vy, vz, fields, dt)
        nx, ny = mx + 0.5 * dt * wx, my + 0.5 * dt * wy
        if not dynamics.inside(nx, ny):
            if dt <= event_tol:
                status = "left_domain"
                break
            step = 0.5 * dt
            continue

        if threshold is not None:
            new_rate = dynamics.rate(hypot(wx, wy, wz))
            depth = 0.5 * dt * (rate + new_rate)
            if depth >= threshold:
                if dt > event_tol:
                    step = 0.5 * dt
                    continue
                status = "collision"
            threshold -= depth
            rate = new_rate

        time = stop if dt == stop - time else time + dt
        x, y, vx, vy, vz = nx, ny, wx, wy, wz
        samples.append((time, x, y, vx, vy, vz))
        if status == "collision":
            break
        step = min(max_step, 2 * dt, 0.24 / omega if omega else max_step)

    values = np.asarray(samples).T
    remaining_depth = threshold if status == "completed" else None
    return Segment(values[0], values[1:], status, evaluations, remaining_depth)
