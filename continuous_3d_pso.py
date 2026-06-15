# -*- coding: utf-8 -*-
"""2D continuous PSO demo on a 3D surface z = f(x, y)."""

from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter


Point2D = tuple[float, float]
Objective2D = Callable[[float, float], float]


@dataclass(frozen=True)
class Pso3DConfig:
    lower_bound: float = -5.0
    upper_bound: float = 5.0
    swarm_size: int = 35
    iterations: int = 70
    inertia: float = 0.72
    cognitive: float = 1.45
    social: float = 1.55
    max_velocity: float | None = None

    def validate(self) -> None:
        if self.lower_bound >= self.upper_bound:
            raise ValueError("lower_bound must be less than upper_bound")
        if self.swarm_size <= 0:
            raise ValueError("swarm_size must be positive")
        if self.iterations <= 0:
            raise ValueError("iterations must be positive")
        if self.max_velocity is not None and self.max_velocity <= 0:
            raise ValueError("max_velocity must be positive or None")


@dataclass(frozen=True)
class Pso3DResult:
    best_position: Point2D
    best_value: float
    history: list[float]
    best_position_history: list[Point2D]
    particle_history: list[list[Point2D]]


def configure_console_encoding() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def objective(x: float, y: float) -> float:
    """A bumpy 3D surface with several local peaks."""

    wave = 2.5 * math.sin(1.25 * x) * math.cos(1.15 * y)
    peak = 4.0 * math.exp(-((x - 2.0) ** 2 + (y + 1.2) ** 2) / 3.0)
    shoulder = 2.2 * math.exp(-((x + 2.6) ** 2 + (y - 2.0) ** 2) / 2.2)
    bowl = -0.08 * (x * x + y * y)
    return wave + peak + shoulder + bowl


def clamp(value: float, lower_bound: float, upper_bound: float) -> float:
    return max(lower_bound, min(upper_bound, value))


def padded_range(values: list[float], ratio: float = 0.12) -> tuple[float, float]:
    lower = min(values)
    upper = max(values)
    span = upper - lower
    padding = max(span * ratio, 1e-6)
    return lower - padding, upper + padding


def marker_lift(z_grid: np.ndarray) -> float:
    return max((float(np.max(z_grid)) - float(np.min(z_grid))) * 0.07, 0.16)


def make_surface(
    func: Objective2D,
    config: Pso3DConfig,
    grid_size: int = 80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    axis = np.linspace(config.lower_bound, config.upper_bound, grid_size)
    x_grid, y_grid = np.meshgrid(axis, axis)
    z_grid = np.vectorize(func)(x_grid, y_grid)
    return x_grid, y_grid, z_grid


def particle_swarm_optimize_3d(
    func: Objective2D,
    config: Pso3DConfig | None = None,
    rng: random.Random | None = None,
) -> Pso3DResult:
    """Maximize z = f(x, y) with continuous PSO."""

    config = config or Pso3DConfig()
    config.validate()
    rng = rng or random.Random()

    span = config.upper_bound - config.lower_bound
    max_velocity = config.max_velocity or span * 0.18

    positions: list[Point2D] = [
        (
            rng.uniform(config.lower_bound, config.upper_bound),
            rng.uniform(config.lower_bound, config.upper_bound),
        )
        for _ in range(config.swarm_size)
    ]
    velocities: list[Point2D] = [
        (
            rng.uniform(-max_velocity, max_velocity),
            rng.uniform(-max_velocity, max_velocity),
        )
        for _ in range(config.swarm_size)
    ]

    personal_best_positions = positions[:]
    personal_best_values = [func(x, y) for x, y in positions]

    best_index = max(range(config.swarm_size), key=lambda i: personal_best_values[i])
    global_best_position = personal_best_positions[best_index]
    global_best_value = personal_best_values[best_index]

    best_history: list[float] = []
    best_position_history: list[Point2D] = []
    particle_history: list[list[Point2D]] = [positions[:]]

    for _ in range(config.iterations):
        updated_positions: list[Point2D] = []
        updated_velocities: list[Point2D] = []

        for i, (x, y) in enumerate(positions):
            vx, vy = velocities[i]
            pbest_x, pbest_y = personal_best_positions[i]
            gbest_x, gbest_y = global_best_position

            r1x = rng.random()
            r1y = rng.random()
            r2x = rng.random()
            r2y = rng.random()

            new_vx = (
                config.inertia * vx
                + config.cognitive * r1x * (pbest_x - x)
                + config.social * r2x * (gbest_x - x)
            )
            new_vy = (
                config.inertia * vy
                + config.cognitive * r1y * (pbest_y - y)
                + config.social * r2y * (gbest_y - y)
            )
            new_vx = clamp(new_vx, -max_velocity, max_velocity)
            new_vy = clamp(new_vy, -max_velocity, max_velocity)

            new_x = clamp(x + new_vx, config.lower_bound, config.upper_bound)
            new_y = clamp(y + new_vy, config.lower_bound, config.upper_bound)
            value = func(new_x, new_y)

            if value > personal_best_values[i]:
                personal_best_values[i] = value
                personal_best_positions[i] = (new_x, new_y)

                if value > global_best_value:
                    global_best_value = value
                    global_best_position = (new_x, new_y)

            updated_positions.append((new_x, new_y))
            updated_velocities.append((new_vx, new_vy))

        positions = updated_positions
        velocities = updated_velocities
        best_history.append(global_best_value)
        best_position_history.append(global_best_position)
        particle_history.append(positions[:])

    return Pso3DResult(
        best_position=global_best_position,
        best_value=global_best_value,
        history=best_history,
        best_position_history=best_position_history,
        particle_history=particle_history,
    )


def plot_result(
    result: Pso3DResult,
    config: Pso3DConfig,
    output_path: str | Path | None = None,
) -> Path:
    if output_path is None:
        output_path = Path(__file__).with_name("continuous_3d_pso_result.png")
    output_path = Path(output_path)

    x_grid, y_grid, z_grid = make_surface(objective, config)
    best_x, best_y = result.best_position
    lift = marker_lift(z_grid)
    final_positions = result.particle_history[-1]
    final_xs = [point[0] for point in final_positions]
    final_ys = [point[1] for point in final_positions]
    final_zs = [objective(x, y) + lift for x, y in final_positions]

    fig = plt.figure(figsize=(12, 5))
    surface_ax = fig.add_subplot(1, 2, 1, projection="3d")
    history_ax = fig.add_subplot(1, 2, 2)

    surface_ax.plot_surface(
        x_grid,
        y_grid,
        z_grid,
        cmap="viridis",
        alpha=0.24,
        linewidth=0,
        antialiased=True,
    )
    surface_ax.scatter(
        final_xs,
        final_ys,
        final_zs,
        s=95,
        color="#ff7a00",
        edgecolors="#111827",
        linewidths=1.0,
        depthshade=False,
        label="particles",
    )
    surface_ax.scatter(
        [best_x],
        [best_y],
        [result.best_value + lift * 1.6],
        color="#dc2626",
        edgecolors="#111827",
        linewidths=1.0,
        s=220,
        marker="*",
        depthshade=False,
        label="PSO best",
    )
    surface_ax.set_title("Surface z = f(x, y)")
    surface_ax.set_xlabel("x")
    surface_ax.set_ylabel("y")
    surface_ax.set_zlabel("z")
    surface_ax.view_init(elev=32, azim=-55)
    surface_ax.legend(loc="upper left")

    history_ax.plot(range(1, len(result.history) + 1), result.history, color="#2563eb")
    history_ax.set_ylim(*padded_range(result.history))
    history_ax.set_title("PSO Convergence")
    history_ax.set_xlabel("iteration")
    history_ax.set_ylabel("best z")
    history_ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def animate_result(
    result: Pso3DResult,
    config: Pso3DConfig,
    output_path: str | Path | None = None,
    fps: int = 10,
) -> Path:
    if output_path is None:
        output_path = Path(__file__).with_name("continuous_3d_pso_animation.gif")
    output_path = Path(output_path)

    x_grid, y_grid, z_grid = make_surface(objective, config, grid_size=65)
    z_min = float(np.min(z_grid))
    z_max = float(np.max(z_grid))
    lift = marker_lift(z_grid)

    fig = plt.figure(figsize=(12, 5))
    surface_ax = fig.add_subplot(1, 2, 1, projection="3d")
    history_ax = fig.add_subplot(1, 2, 2)

    surface_ax.plot_surface(
        x_grid,
        y_grid,
        z_grid,
        cmap="viridis",
        alpha=0.12,
        linewidth=0,
        antialiased=False,
    )
    particles = surface_ax.scatter(
        [],
        [],
        [],
        s=120,
        color="#ff7a00",
        edgecolors="#111827",
        linewidths=1.1,
        alpha=1.0,
        depthshade=False,
    )
    best_point = surface_ax.scatter(
        [],
        [],
        [],
        s=260,
        color="#dc2626",
        edgecolors="#111827",
        linewidths=1.0,
        marker="*",
        depthshade=False,
    )
    trails = [
        surface_ax.plot(
            [],
            [],
            [],
            color="#111827",
            alpha=0.45,
            linewidth=1.4,
        )[0]
        for _ in range(config.swarm_size)
    ]
    iteration_text = surface_ax.text2D(0.03, 0.95, "", transform=surface_ax.transAxes)

    surface_ax.set_xlim(config.lower_bound, config.upper_bound)
    surface_ax.set_ylim(config.lower_bound, config.upper_bound)
    surface_ax.set_zlim(z_min, z_max + lift * 2.2)
    surface_ax.set_title("Particles Moving on the Surface")
    surface_ax.set_xlabel("x")
    surface_ax.set_ylabel("y")
    surface_ax.set_zlabel("z")
    surface_ax.view_init(elev=32, azim=-55)

    history_ax.set_xlim(0, max(1, config.iterations))
    history_ax.set_ylim(*padded_range(result.history))
    history_ax.set_title("Convergence")
    history_ax.set_xlabel("iteration")
    history_ax.set_ylabel("best z")
    history_ax.grid(True, alpha=0.3)
    (history_line,) = history_ax.plot([], [], color="#2563eb", linewidth=2)

    def update(frame: int):
        positions = result.particle_history[frame]
        xs = [point[0] for point in positions]
        ys = [point[1] for point in positions]
        zs = [objective(x, y) + lift for x, y in positions]
        particles._offsets3d = (xs, ys, zs)

        trail_start = max(0, frame - 8)
        trail_frames = result.particle_history[trail_start : frame + 1]
        for particle_index, trail in enumerate(trails):
            trail_xs = [frame_positions[particle_index][0] for frame_positions in trail_frames]
            trail_ys = [frame_positions[particle_index][1] for frame_positions in trail_frames]
            trail_zs = [
                objective(x, y) + lift * 0.85
                for x, y in zip(trail_xs, trail_ys)
            ]
            trail.set_data(trail_xs, trail_ys)
            trail.set_3d_properties(trail_zs)

        if frame == 0:
            history_line.set_data([], [])
            current_best_index = max(range(len(zs)), key=lambda i: zs[i])
            best_x = xs[current_best_index]
            best_y = ys[current_best_index]
            best_z = zs[current_best_index] + lift * 0.6
        else:
            history_line.set_data(range(1, frame + 1), result.history[:frame])
            best_x, best_y = result.best_position_history[frame - 1]
            best_z = result.history[frame - 1] + lift * 1.6

        best_point._offsets3d = ([best_x], [best_y], [best_z])
        iteration_text.set_text(f"iteration: {frame}/{config.iterations}")
        return particles, best_point, history_line, iteration_text, *trails

    animation = FuncAnimation(
        fig,
        update,
        frames=len(result.particle_history),
        interval=1000 / max(1, fps),
        blit=False,
        repeat=True,
    )
    fig.tight_layout()
    animation.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D continuous PSO on z = f(x, y)")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--lower-bound", type=float, default=-5.0, help="search lower bound")
    parser.add_argument("--upper-bound", type=float, default=5.0, help="search upper bound")
    parser.add_argument("--swarm-size", type=int, default=35, help="number of particles")
    parser.add_argument("--iterations", type=int, default=70, help="number of iterations")
    parser.add_argument("--inertia", type=float, default=0.72, help="inertia weight")
    parser.add_argument("--cognitive", type=float, default=1.45, help="personal learning factor")
    parser.add_argument("--social", type=float, default=1.55, help="global learning factor")
    parser.add_argument("--max-velocity", type=float, default=None, help="velocity clamp")
    parser.add_argument("--output", type=Path, default=None, help="PNG output path")
    parser.add_argument("--animation-output", type=Path, default=None, help="GIF output path")
    parser.add_argument("--fps", type=int, default=10, help="GIF frame rate")
    parser.add_argument("--no-plot", action="store_true", help="skip PNG output")
    parser.add_argument("--no-animation", action="store_true", help="skip GIF output")
    return parser.parse_args()


def main() -> None:
    configure_console_encoding()
    args = parse_args()
    config = Pso3DConfig(
        lower_bound=args.lower_bound,
        upper_bound=args.upper_bound,
        swarm_size=args.swarm_size,
        iterations=args.iterations,
        inertia=args.inertia,
        cognitive=args.cognitive,
        social=args.social,
        max_velocity=args.max_velocity,
    )
    rng = random.Random(args.seed)

    result = particle_swarm_optimize_3d(objective, config, rng)
    best_x, best_y = result.best_position

    print("2D continuous PSO result")
    print(f"best x = {best_x:.6f}")
    print(f"best y = {best_y:.6f}")
    print(f"best z = {result.best_value:.6f}")

    if not args.no_plot:
        output_path = plot_result(result, config, args.output)
        print(f"PNG saved to {output_path}")

    if not args.no_animation:
        animation_path = animate_result(result, config, args.animation_output, args.fps)
        print(f"GIF saved to {animation_path}")


if __name__ == "__main__":
    main()
