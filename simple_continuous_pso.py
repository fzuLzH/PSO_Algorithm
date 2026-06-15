# -*- coding: utf-8 -*-
"""一维连续函数的粒子群优化（PSO）示例。"""

from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


Objective = Callable[[float], float]


@dataclass(frozen=True)
class PsoConfig:
    """PSO 参数配置。"""

    lower_bound: float = -5.0
    upper_bound: float = 5.0
    swarm_size: int = 30
    iterations: int = 100
    inertia: float = 0.7
    cognitive: float = 1.5
    social: float = 1.5
    max_velocity: float | None = None

    def validate(self) -> None:
        if self.lower_bound >= self.upper_bound:
            raise ValueError("lower_bound 必须小于 upper_bound")
        if self.swarm_size <= 0:
            raise ValueError("swarm_size 必须为正整数")
        if self.iterations <= 0:
            raise ValueError("iterations 必须为正整数")
        if self.max_velocity is not None and self.max_velocity <= 0:
            raise ValueError("max_velocity 必须为正数或 None")


@dataclass(frozen=True)
class PsoResult:
    """PSO 搜索结果。"""

    best_x: float
    best_y: float
    history: list[float]
    particle_history: list[list[float]]


def configure_console_encoding() -> None:
    """尽量避免 Windows 控制台输出中文时出现乱码。"""

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def objective(x: float) -> float:
    """目标曲线函数。

    PSO 不要求目标函数可导，只需要能输入候选解并得到函数值。
    这里演示在连续搜索空间中最大化一条非线性曲线。
    """

    return math.sin(3 * x) * x - 0.1 * x * x


def clamp(value: float, lower_bound: float, upper_bound: float) -> float:
    return max(lower_bound, min(upper_bound, value))


def padded_range(values: list[float], ratio: float = 0.15) -> tuple[float, float]:
    lower = min(values)
    upper = max(values)
    span = upper - lower
    if span == 0:
        padding = max(abs(lower) * 0.01, 1e-6)
    else:
        padding = span * ratio
    return lower - padding, upper + padding


def particle_swarm_optimize(
    func: Objective,
    config: PsoConfig | None = None,
    rng: random.Random | None = None,
) -> PsoResult:
    """使用粒子群算法寻找一维连续函数的最大值。"""

    config = config or PsoConfig()
    config.validate()
    rng = rng or random.Random()

    span = config.upper_bound - config.lower_bound
    max_velocity = config.max_velocity or span * 0.2

    # 每个粒子代表一个候选解。position 是当前位置，velocity 是下一步移动方向和步长。
    positions = [
        rng.uniform(config.lower_bound, config.upper_bound)
        for _ in range(config.swarm_size)
    ]
    velocities = [rng.uniform(-max_velocity, max_velocity) for _ in range(config.swarm_size)]

    # pBest：每个粒子自己历史上找到过的最好位置。
    personal_best_positions = positions[:]
    personal_best_values = [func(x) for x in positions]

    # gBest：整个粒子群共享的当前最好位置，用来引导粒子向优秀区域靠近。
    best_index = max(range(config.swarm_size), key=lambda i: personal_best_values[i])
    global_best_position = personal_best_positions[best_index]
    global_best_value = personal_best_values[best_index]

    # 保存每一代的最优值，用于绘制 convergence curve（收敛曲线）。
    best_history: list[float] = []
    particle_history: list[list[float]] = [positions[:]]

    for _ in range(config.iterations):
        for i in range(config.swarm_size):
            r1 = rng.random()
            r2 = rng.random()

            # PSO 速度更新公式：
            # v = w*v + c1*r1*(pBest - x) + c2*r2*(gBest - x)
            velocities[i] = (
                config.inertia * velocities[i]
                + config.cognitive * r1 * (personal_best_positions[i] - positions[i])
                + config.social * r2 * (global_best_position - positions[i])
            )
            velocities[i] = clamp(velocities[i], -max_velocity, max_velocity)

            # 位置更新，并把飞出搜索区间的粒子拉回边界内。
            positions[i] = clamp(
                positions[i] + velocities[i],
                config.lower_bound,
                config.upper_bound,
            )

            value = func(positions[i])
            if value <= personal_best_values[i]:
                continue

            personal_best_values[i] = value
            personal_best_positions[i] = positions[i]

            if value > global_best_value:
                global_best_value = value
                global_best_position = positions[i]

        best_history.append(global_best_value)
        particle_history.append(positions[:])

    return PsoResult(global_best_position, global_best_value, best_history, particle_history)


def plot_result(
    result: PsoResult,
    config: PsoConfig,
    output_path: str | Path | None = None,
) -> Path:
    if output_path is None:
        output_path = Path(__file__).with_name("pso_result.png")
    output_path = Path(output_path)

    xs = [
        config.lower_bound + i * (config.upper_bound - config.lower_bound) / 500
        for i in range(501)
    ]
    ys = [objective(x) for x in xs]

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(xs, ys, label="f(x) = sin(3x) * x - 0.1x^2")
    plt.scatter([result.best_x], [result.best_y], color="red", label="PSO best")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title("Objective Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(result.history)
    plt.ylim(*padded_range(result.history))
    plt.xlabel("iteration")
    plt.ylabel("best value")
    plt.title("PSO Convergence")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def animate_result(
    result: PsoResult,
    config: PsoConfig,
    output_path: str | Path | None = None,
    fps: int = 10,
) -> Path:
    """生成粒子移动过程 GIF，便于观察 PSO 搜索动态。"""

    if output_path is None:
        output_path = Path(__file__).with_name("pso_animation.gif")
    output_path = Path(output_path)

    xs = [
        config.lower_bound + i * (config.upper_bound - config.lower_bound) / 600
        for i in range(601)
    ]
    ys = [objective(x) for x in xs]
    y_margin = (max(ys) - min(ys)) * 0.12
    y_min = min(ys) - y_margin
    y_max = max(ys) + y_margin

    fig, (curve_ax, history_ax) = plt.subplots(1, 2, figsize=(11, 4.5))

    curve_ax.plot(xs, ys, color="#2563eb", linewidth=2, label="objective")
    particles = curve_ax.scatter([], [], s=45, color="#f97316", alpha=0.85, label="particles")
    best_point = curve_ax.scatter([], [], s=90, color="#dc2626", marker="*", label="global best")
    iteration_text = curve_ax.text(
        0.02,
        0.95,
        "",
        transform=curve_ax.transAxes,
        va="top",
        fontsize=10,
    )
    curve_ax.set_xlim(config.lower_bound, config.upper_bound)
    curve_ax.set_ylim(y_min, y_max)
    curve_ax.set_xlabel("x")
    curve_ax.set_ylabel("f(x)")
    curve_ax.set_title("Particle Movement")
    curve_ax.grid(True, alpha=0.3)
    curve_ax.legend(loc="lower right")

    history_ax.set_xlim(0, max(1, config.iterations))
    history_ax.set_ylim(*padded_range(result.history))
    history_ax.set_xlabel("iteration")
    history_ax.set_ylabel("best value")
    history_ax.set_title("Convergence")
    history_ax.grid(True, alpha=0.3)
    (history_line,) = history_ax.plot([], [], color="#16a34a", linewidth=2)

    def update(frame: int):
        positions = result.particle_history[frame]
        values = [objective(x) for x in positions]
        particles.set_offsets(list(zip(positions, values)))

        if frame == 0:
            history_line.set_data([], [])
            current_best_index = max(range(len(values)), key=lambda i: values[i])
            current_best_x = positions[current_best_index]
            current_best_y = values[current_best_index]
        else:
            history_line.set_data(range(1, frame + 1), result.history[:frame])
            current_best_y = result.history[frame - 1]
            best_candidates = [
                x
                for x in positions
                if abs(objective(x) - current_best_y) < 1e-12
            ]
            current_best_x = best_candidates[0] if best_candidates else result.best_x

        best_point.set_offsets([(current_best_x, current_best_y)])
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
    parser = argparse.ArgumentParser(description="一维连续函数的 PSO 最大值搜索示例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--lower-bound", type=float, default=-5.0, help="搜索下界")
    parser.add_argument("--upper-bound", type=float, default=5.0, help="搜索上界")
    parser.add_argument("--swarm-size", type=int, default=30, help="粒子数量")
    parser.add_argument("--iterations", type=int, default=100, help="迭代次数")
    parser.add_argument("--inertia", type=float, default=0.7, help="惯性权重")
    parser.add_argument("--cognitive", type=float, default=1.5, help="个体学习因子")
    parser.add_argument("--social", type=float, default=1.5, help="社会学习因子")
    parser.add_argument("--max-velocity", type=float, default=None, help="最大速度")
    parser.add_argument("--output", type=Path, default=None, help="收敛图输出路径")
    parser.add_argument("--animation-output", type=Path, default=None, help="动态图输出路径")
    parser.add_argument("--fps", type=int, default=10, help="动态图帧率")
    parser.add_argument("--no-plot", action="store_true", help="不生成图片")
    parser.add_argument("--no-animation", action="store_true", help="不生成动态图")
    return parser.parse_args()


def main() -> None:
    configure_console_encoding()
    args = parse_args()
    config = PsoConfig(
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

    result = particle_swarm_optimize(objective, config, rng)

    print("粒子群优化（PSO）结果")
    print(f"best x     = {result.best_x:.6f}")
    print(f"best f(x)  = {result.best_y:.6f}")

    if not args.no_plot:
        output_path = plot_result(result, config, args.output)
        print(f"图片已保存到 {output_path}")

    if not args.no_animation:
        animation_path = animate_result(result, config, args.animation_output, args.fps)
        print(f"动态图已保存到 {animation_path}")


if __name__ == "__main__":
    main()
