from __future__ import annotations

from typing import TYPE_CHECKING
from pathlib import Path

import matplotlib.tri as mtri
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.interpolate import griddata

if TYPE_CHECKING:
    from .magnetostatic import SimulationResult
    from .electrostatic import ElectrostaticResult


def _interpolate_field(
    result: SimulationResult,
    function,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
):
    V = function.function_space
    dof_coordinates = V.tabulate_dof_coordinates()[:, :2]
    values = function.x.array.real

    if len(dof_coordinates) != len(values):
        raise ValueError(
            f"Mismatch between DOF coordinates ({len(dof_coordinates)}) "
            f"and field values ({len(values)})."
        )

    x_mesh, y_mesh = np.meshgrid(x_grid, y_grid)

    return griddata(
        dof_coordinates,
        values,
        (x_mesh, y_mesh),
        method="linear",
    )


def plot_magnetic_field(
    result: SimulationResult,
    output_path: str | Path,
    *,
    grid_shape: tuple[int, int] = (300, 250),
    target_diameter: float = 50.8,
    target_thickness: float = 3.0,
):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if min(grid_shape) < 2:
        raise ValueError("Both grid dimensions must be at least 2.")

    points = result.domain.geometry.x[:, :2]
    x, y = points[:, 0], points[:, 1]

    nx, ny = grid_shape
    x_grid = np.linspace(x.min(), x.max(), nx)
    y_grid = np.linspace(y.min(), y.max(), ny)
    x_mesh, y_mesh = np.meshgrid(x_grid, y_grid)

    bx = _interpolate_field(result, result.bx, x_grid, y_grid)
    by = _interpolate_field(result, result.by, x_grid, y_grid)
    b_magnitude = _interpolate_field(result, result.b_magnitude, x_grid, y_grid)

    figure, axis = plt.subplots(figsize=(12, 7))

    contour = axis.contourf(
        x_mesh,
        y_mesh,
        b_magnitude,
        levels=100,
        cmap="turbo",
    )

    bx_stream = np.nan_to_num(bx, nan=0.0)
    by_stream = np.nan_to_num(by, nan=0.0)

    axis.streamplot(
        x_grid,
        y_grid,
        bx_stream,
        by_stream,
        density=2.0,
        color="black",
        linewidth=0.7,
        arrowsize=0.8,
        arrowstyle="-|>",
    )

    # target = Rectangle(
    #     (-target_diameter / 2, 0),
    #     target_diameter,
    #     target_thickness,
    #     fill=False,
    #     edgecolor="black",
    #     linewidth=1.5,
    #     zorder=10,
    # )
    # axis.add_patch(target)

    colorbar = figure.colorbar(contour, ax=axis)
    colorbar.set_label("|B| [T]")

    axis.set_aspect("equal")
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.set_title("Magnetic field magnitude and field lines")

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)

    return output_path


def plot_electric_field(
    result: ElectrostaticResult,
    output_path: str | Path,
):
    from dolfinx import plot as dolfinx_plot

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    topology, _, _ = dolfinx_plot.vtk_mesh(
        result.domain,
        result.domain.topology.dim,
    )
    triangles = topology.reshape(-1, 4)[:, 1:]
    points = result.domain.geometry.x[:, :2]

    triangulation = mtri.Triangulation(
        points[:, 0],
        points[:, 1],
        triangles,
    )

    potential = result.potential.x.array
    e_magnitude = result.e_magnitude.x.array

    figure, axes = plt.subplots(1, 2, figsize=(15, 6))

    potential_plot = axes[0].tricontourf(
        triangulation,
        potential,
        levels=40,
        cmap="coolwarm",
    )
    figure.colorbar(
        potential_plot,
        ax=axes[0],
        label="Potential [V]",
    )
    axes[0].set_title("Electric potential")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].set_aspect("equal")

    field_plot = axes[1].tricontourf(
        triangulation,
        e_magnitude,
        levels=40,
        cmap="inferno",
    )
    figure.colorbar(
        field_plot,
        ax=axes[1],
        label="|E| [V/m]",
    )
    axes[1].set_title("Electric field magnitude")
    axes[1].set_xlabel("x [m]")
    axes[1].set_ylabel("y [m]")
    axes[1].set_aspect("equal")

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)

    return output_path


def plot_electron_trajectories(
    trajectories,
    output_path,
    *,
    ionizations,
):
    figure, axis = plt.subplots(figsize=(11, 6))

    for trajectory in trajectories:
        position = np.asarray(trajectory.position, dtype=float)
        if position.ndim != 2 or position.shape[1] != 2:
            raise ValueError("Trajectory positions must have shape (n, 2).")
        axis.plot(
            position[:, 0] * 1e3,
            position[:, 1] * 1e3,
            linewidth=0.8,
            alpha=0.6,
        )

    ionization_events = list(ionizations) if ionizations is not None else []
    if ionization_events:
        axis.scatter(
            [event.position[0] * 1e3 for event in ionization_events],
            [event.position[1] * 1e3 for event in ionization_events],
            color="red",
            s=20,
            label="Ionization",
            zorder=5,
        )
        axis.legend()

    axis.set_xlabel("x [mm]")
    axis.set_ylabel("y [mm]")
    axis.set_title("Electron trajectories in argon")
    axis.grid(True, alpha=0.3)
    axis.set_aspect("equal", adjustable="box")
    figure.tight_layout()

    saved_path = None
    if output_path is not None:
        saved_path = Path(output_path)
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(saved_path, dpi=200)

    plt.close(figure)
    return saved_path


def plot_ionization(diagnostics, geometry, *, bins=(80, 60), bounds_m=None):
    if bounds_m is None:
        bounds_m = ((-0.04, 0.04), (-0.03, 0.03))
    counts, x, y = diagnostics.ionization_map(bins, bounds_m)
    x, y = x * 1e3, y * 1e3
    width = geometry.target_diameter * 1e3
    height = geometry.target_thickness * 1e3
    figure, (axis, profile) = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True, height_ratios=(3, 1), layout="constrained"
    )
    image = axis.pcolormesh(
        x, y, counts.T, cmap="inferno", vmin=0, vmax=max(1, counts.max())
    )
    figure.colorbar(image, ax=[axis, profile], label="Ionizations per bin")
    axis.add_patch(Rectangle((-width / 2, 0), width, height, facecolor="silver"))
    axis.text(0, height / 2, "Target", ha="center", va="center", clip_on=True)
    axis.set_aspect("equal", adjustable="box")
    axis.set_anchor("S")
    axis.set(ylabel="y [mm]", title=f"Argon ionization · {int(counts.sum())} events in view")
    profile.stairs(counts.sum(axis=1), x, fill=True, color="steelblue")
    for edge in (-width / 2, width / 2):
        profile.axvline(edge, linestyle="--", color="0.4", linewidth=1)
    profile.set(xlim=(x[0], x[-1]), xlabel="x [mm]", ylabel="Ionizations")
    profile.set_ylim(bottom=0, top=max(1, counts.sum(axis=1).max() * 1.1))
    return figure


def plot_eedf(diagnostics, *, bins=100, energy_range=None, threshold_ev=None):
    density, edges = diagnostics.eedf(bins, energy_range)
    figure, axis = plt.subplots(figsize=(10, 4), layout="constrained")
    axis.stairs(density, edges, color="steelblue", fill=True, alpha=0.8)
    if threshold_ev is not None and edges[0] <= threshold_ev <= edges[-1]:
        axis.axvline(
            threshold_ev, color="firebrick", linestyle="--",
            label=f"Ionization threshold ({threshold_ev:g} eV)",
        )
        axis.legend()
    if not density.any():
        axis.text(0.5, 0.5, "No residence time in range", transform=axis.transAxes, ha="center")
    axis.set(
        title="Time-weighted electron energy distribution",
        xlabel="Energy [eV]", ylabel="Probability density [1/eV]", xlim=(edges[0], edges[-1]),
    )
    axis.set_ylim(bottom=0)
    return figure
