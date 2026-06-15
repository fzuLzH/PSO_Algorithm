# -*- coding: utf-8 -*-
"""Binary/discrete PSO demo for a 0/1 knapsack problem."""

from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


@dataclass(frozen=True)
class Item:
    name: str
    weight: int
    value: int


@dataclass(frozen=True)
class BinaryPsoConfig:
    swarm_size: int = 35
    iterations: int = 80
    inertia: float = 0.72
    cognitive: float = 1.6
    social: float = 1.6
    max_velocity: float = 6.0
    capacity: int = 55

    def validate(self) -> None:
        if self.swarm_size <= 0:
            raise ValueError("swarm_size must be positive")
        if self.iterations <= 0:
            raise ValueError("iterations must be positive")
        if self.max_velocity <= 0:
            raise ValueError("max_velocity must be positive")
        if self.capacity <= 0:
            raise ValueError("capacity must be positive")


@dataclass(frozen=True)
class BinaryPsoResult:
    best_position: list[int]
    best_value: int
    best_weight: int
    history: list[int]
    particle_history: list[list[tuple[int, int]]]


DEFAULT_ITEMS = [
    Item("A", 4, 12),
    Item("B", 7, 18),
    Item("C", 9, 24),
    Item("D", 6, 16),
    Item("E", 13, 30),
    Item("F", 11, 28),
    Item("G", 5, 14),
    Item("H", 8, 22),
    Item("I", 10, 25),
    Item("J", 3, 9),
    Item("K", 12, 27),
    Item("L", 2, 7),
    Item("M", 14, 33),
    Item("N", 6, 15),
    Item("O", 15, 36),
    Item("P", 4, 10),
    Item("Q", 9, 21),
    Item("R", 7, 17),
]


def configure_console_encoding() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def position_stats(position: list[int], items: list[Item]) -> tuple[int, int]:
    weight = sum(bit * item.weight for bit, item in zip(position, items))
    value = sum(bit * item.value for bit, item in zip(position, items))
    return weight, value


def repair_position(position: list[int], items: list[Item], capacity: int) -> list[int]:
    """Keep the particle inside the feasible knapsack space."""

    repaired = position[:]
    weight, _ = position_stats(repaired, items)
    if weight <= capacity:
        return repaired

    selected = [i for i, bit in enumerate(repaired) if bit]
    selected.sort(key=lambda i: items[i].value / items[i].weight)

    for index in selected:
        repaired[index] = 0
        weight -= items[index].weight
        if weight <= capacity:
            break
    return repaired


def random_position(rng: random.Random, item_count: int) -> list[int]:
    return [1 if rng.random() < 0.5 else 0 for _ in range(item_count)]


def snapshot(positions: list[list[int]], items: list[Item]) -> list[tuple[int, int]]:
    return [position_stats(position, items) for position in positions]


def padded_range(values: list[float], ratio: float = 0.12) -> tuple[float, float]:
    lower = min(values)
    upper = max(values)
    span = upper - lower
    padding = max(span * ratio, 1.0)
    return lower - padding, upper + padding


def binary_particle_swarm_optimize(
    items: list[Item] | None = None,
    config: BinaryPsoConfig | None = None,
    rng: random.Random | None = None,
) -> BinaryPsoResult:
    """Solve a 0/1 knapsack problem with binary PSO."""

    items = items or DEFAULT_ITEMS
    config = config or BinaryPsoConfig()
    config.validate()
    rng = rng or random.Random()
    item_count = len(items)

    positions = [
        repair_position(random_position(rng, item_count), items, config.capacity)
        for _ in range(config.swarm_size)
    ]
    velocities = [
        [rng.uniform(-1.0, 1.0) for _ in range(item_count)]
        for _ in range(config.swarm_size)
    ]

    personal_best_positions = [position[:] for position in positions]
    personal_best_values = [position_stats(position, items)[1] for position in positions]

    best_index = max(range(config.swarm_size), key=lambda i: personal_best_values[i])
    global_best_position = personal_best_positions[best_index][:]
    global_best_value = personal_best_values[best_index]
    global_best_weight = position_stats(global_best_position, items)[0]

    best_history: list[int] = []
    particle_history: list[list[tuple[int, int]]] = [snapshot(positions, items)]

    for _ in range(config.iterations):
        for i in range(config.swarm_size):
            for d in range(item_count):
                r1 = rng.random()
                r2 = rng.random()
                velocities[i][d] = (
                    config.inertia * velocities[i][d]
                    + config.cognitive * r1 * (personal_best_positions[i][d] - positions[i][d])
                    + config.social * r2 * (global_best_position[d] - positions[i][d])
                )
                velocities[i][d] = clamp(
                    velocities[i][d],
                    -config.max_velocity,
                    config.max_velocity,
                )

                probability = sigmoid(velocities[i][d])
                positions[i][d] = 1 if rng.random() < probability else 0

            positions[i] = repair_position(positions[i], items, config.capacity)
            weight, value = position_stats(positions[i], items)

            if value > personal_best_values[i]:
                personal_best_values[i] = value
                personal_best_positions[i] = positions[i][:]

                if value > global_best_value:
                    global_best_value = value
                    global_best_position = positions[i][:]
                    global_best_weight = weight

        best_history.append(global_best_value)
        particle_history.append(snapshot(positions, items))

    return BinaryPsoResult(
        best_position=global_best_position,
        best_value=global_best_value,
        best_weight=global_best_weight,
        history=best_history,
        particle_history=particle_history,
    )


def plot_result(
    result: BinaryPsoResult,
    items: list[Item],
    config: BinaryPsoConfig,
    output_path: str | Path | None = None,
) -> Path:
    if output_path is None:
        output_path = Path(__file__).with_name("discrete_pso_result.png")
    output_path = Path(output_path)

    item_names = [item.name for item in items]
    item_values = [item.value for item in items]
    selected_colors = ["#16a34a" if bit else "#cbd5e1" for bit in result.best_position]

    fig, (best_ax, history_ax) = plt.subplots(1, 2, figsize=(11, 4.5))

    best_ax.bar(item_names, item_values, color=selected_colors)
    best_ax.set_title("Best Selected Items")
    best_ax.set_xlabel("item")
    best_ax.set_ylabel("value")
    best_ax.grid(True, axis="y", alpha=0.3)
    best_ax.text(
        0.02,
        0.95,
        f"value={result.best_value}, weight={result.best_weight}/{config.capacity}",
        transform=best_ax.transAxes,
        va="top",
    )

    history_ax.plot(range(1, len(result.history) + 1), result.history, color="#2563eb")
    history_ax.set_ylim(*padded_range([float(value) for value in result.history]))
    history_ax.set_title("Binary PSO Convergence")
    history_ax.set_xlabel("iteration")
    history_ax.set_ylabel("best value")
    history_ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def animate_result(
    result: BinaryPsoResult,
    config: BinaryPsoConfig,
    output_path: str | Path | None = None,
    fps: int = 10,
) -> Path:
    if output_path is None:
        output_path = Path(__file__).with_name("discrete_pso_animation.gif")
    output_path = Path(output_path)

    all_weights = [weight for frame in result.particle_history for weight, _ in frame]
    all_values = [value for frame in result.particle_history for _, value in frame]
    x_min, x_max = padded_range([0.0, float(max(all_weights + [config.capacity]))], 0.08)
    y_min, y_max = padded_range([0.0, float(max(all_values + result.history))], 0.08)

    fig, (swarm_ax, history_ax) = plt.subplots(1, 2, figsize=(11, 4.5))

    swarm_ax.set_xlim(x_min, x_max)
    swarm_ax.set_ylim(y_min, y_max)
    swarm_ax.axvline(config.capacity, color="#dc2626", linestyle="--", label="capacity")
    particles = swarm_ax.scatter([], [], s=45, color="#f97316", alpha=0.75, label="particles")
    best_point = swarm_ax.scatter([], [], s=110, color="#16a34a", marker="*", label="best")
    iteration_text = swarm_ax.text(0.02, 0.95, "", transform=swarm_ax.transAxes, va="top")
    swarm_ax.set_title("Swarm in Weight-Value Space")
    swarm_ax.set_xlabel("weight")
    swarm_ax.set_ylabel("value")
    swarm_ax.grid(True, alpha=0.3)
    swarm_ax.legend(loc="lower right")

    history_ax.set_xlim(0, max(1, config.iterations))
    history_ax.set_ylim(*padded_range([float(value) for value in result.history]))
    history_ax.set_title("Convergence")
    history_ax.set_xlabel("iteration")
    history_ax.set_ylabel("best value")
    history_ax.grid(True, alpha=0.3)
    (history_line,) = history_ax.plot([], [], color="#2563eb", linewidth=2)

    def update(frame: int):
        points = result.particle_history[frame]
        particles.set_offsets(points)

        if frame == 0:
            history_line.set_data([], [])
            best_so_far = max(points, key=lambda point: point[1])
        else:
            history_line.set_data(range(1, frame + 1), result.history[:frame])
            current_best_value = result.history[frame - 1]
            candidates = [point for point in points if point[1] == current_best_value]
            best_so_far = candidates[0] if candidates else (result.best_weight, current_best_value)

        best_point.set_offsets([best_so_far])
        iteration_text.set_text(f"iteration: {frame}/{config.iterations}")
        return particles, best_point, history_line, iteration_text

    animation = FuncAnimation(
        fig,
        update,
        frames=len(result.particle_history),
        interval=1000 / max(1, fps),
        blit=True,
        repeat=True,
    )
    fig.tight_layout()
    animation.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Binary PSO demo for 0/1 knapsack")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--swarm-size", type=int, default=35, help="number of particles")
    parser.add_argument("--iterations", type=int, default=80, help="number of iterations")
    parser.add_argument("--inertia", type=float, default=0.72, help="inertia weight")
    parser.add_argument("--cognitive", type=float, default=1.6, help="personal learning factor")
    parser.add_argument("--social", type=float, default=1.6, help="global learning factor")
    parser.add_argument("--max-velocity", type=float, default=6.0, help="velocity clamp")
    parser.add_argument("--capacity", type=int, default=55, help="knapsack capacity")
    parser.add_argument("--output", type=Path, default=None, help="PNG output path")
    parser.add_argument("--animation-output", type=Path, default=None, help="GIF output path")
    parser.add_argument("--fps", type=int, default=10, help="GIF frame rate")
    parser.add_argument("--no-plot", action="store_true", help="skip PNG output")
    parser.add_argument("--no-animation", action="store_true", help="skip GIF output")
    return parser.parse_args()


def main() -> None:
    configure_console_encoding()
    args = parse_args()
    config = BinaryPsoConfig(
        swarm_size=args.swarm_size,
        iterations=args.iterations,
        inertia=args.inertia,
        cognitive=args.cognitive,
        social=args.social,
        max_velocity=args.max_velocity,
        capacity=args.capacity,
    )
    rng = random.Random(args.seed)
    items = DEFAULT_ITEMS

    result = binary_particle_swarm_optimize(items, config, rng)

    selected = [
        item.name
        for bit, item in zip(result.best_position, items)
        if bit
    ]
    print("Binary/discrete PSO result")
    print(f"best value  = {result.best_value}")
    print(f"best weight = {result.best_weight}/{config.capacity}")
    print(f"selected    = {', '.join(selected)}")

    if not args.no_plot:
        output_path = plot_result(result, items, config, args.output)
        print(f"PNG saved to {output_path}")

    if not args.no_animation:
        animation_path = animate_result(result, config, args.animation_output, args.fps)
        print(f"GIF saved to {animation_path}")


if __name__ == "__main__":
    main()
