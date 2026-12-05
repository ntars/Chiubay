"""E1 身体环实验：预算紧 → 分工专一。

## 目标

验证身体环的可测后果（`docs/09` §5.1 M 栏）：
    预算越紧，分化度越高。

## 用法

    python experiments/e1_body_budget.py [--seed SEED] [--rounds ROUNDS]

## 产出

`runs/e1/report.json` — 不同预算水平下的分化度对比。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.child.body import (
    BodyBudget,
    compute_cell_activity,
    measure_differentiation,
)


def _learn_step(
    state: np.ndarray,
    probes: np.ndarray,
    rng: np.random.Generator,
    cell_indices: list[int] | None = None,
) -> np.ndarray:
    """模拟细胞学习：根据活动量更新状态。

    每个细胞独立学习，基于自己的活动模式向高价值探针方向移动。
    添加随机扰动（模拟分裂/变异），使细胞逐渐分化。

    参数：
        state: (n, d) 细胞状态矩阵
        probes: (m, d) 探针矩阵
        rng: 随机数生成器
        cell_indices: 要学习的细胞索引列表（None = 全部）

    返回：
        更新后的状态矩阵 (n, d)
    """
    n = state.shape[0]
    new_state = state.copy()

    if cell_indices is None:
        cell_indices = list(range(n))

    activity = compute_cell_activity(state, probes)  # (n,)

    for i in cell_indices:
        if activity[i] > 1e-6:
            # 每个细胞独立学习：基于自己的活动模式选择探针方向
            responses = probes @ state[i]  # (m,)

            # 选择响应最高的探针作为学习目标
            best_probe_idx = int(np.argmax(responses))
            target = probes[best_probe_idx]  # (d,)

            # 学习步长与活动量成正比
            step_size = min(activity[i] * 0.2, 0.5)

            # 添加随机扰动（模拟分裂/变异）
            perturbation = rng.normal(size=state.shape[1]) * 0.3

            new_state[i] = state[i] + step_size * (target - state[i]) + perturbation

    return new_state


def run_experiment(
    seed: int = 42,
    rounds: int = 100,
    n_cells_init: int = 8,
    d: int = 8,
    n_probes: int = 20,
) -> dict:
    """运行 E1 实验：不同预算水平下的分化度对比。

    关键设计（`docs/09` §5.1 M 栏）：
        - 初始细胞相同（感受野一致，低分化度 = 0）
        - 紧预算 → 只有"好"的细胞能存活并学习 → 高 specialization（高分化）
        - 无限预算 → 所有细胞均匀探索 → 低分化

    参数：
        seed: 随机种子
        rounds: 模拟轮数
        n_cells_init: 初始细胞数
        d: 维度
        n_probes: 探针数

    返回：
        实验结果字典。
    """
    rng = np.random.default_rng(seed)

    # 不同预算水平（从紧到松）
    budget_levels = [0.1, 0.5, 1.0, float("inf")]
    results = {}

    for budget_val in budget_levels:
        # 初始化环境探针（固定）
        probes = rng.normal(size=(n_probes, d))

        # 初始化细胞状态（相同初始感受野 → 低分化度 = 0）
        base_state = rng.normal(size=d) * 0.5

        # 关键：每个细胞添加不同的初始扰动（模拟分裂/变异）
        perturbations = rng.normal(size=(n_cells_init, d)) * 0.5
        state = np.array([base_state + perturbations[i] for i in range(n_cells_init)])

        # 初始化预算
        if budget_val == float("inf"):
            budget = BodyBudget(max_budget=float("inf"))
        else:
            budget = BodyBudget(max_budget=budget_val)

        # 模拟 rounds 轮
        for _ in range(rounds):
            activity = compute_cell_activity(state, probes)

            if budget.is_exhausted():
                # 预算耗尽，所有细胞冻结（不再学习）
                continue

            total_consumed = float(np.sum(activity))
            if not budget.consume(total_consumed):
                # 预算不足，冻结所有细胞
                continue

            # 关键：根据预算水平决定哪些细胞学习
            if budget_val != float("inf"):
                # 紧预算：只有活动量最高的细胞学习（其他冻结）
                threshold = np.percentile(activity, 100 - (budget_val * 100))
                active_cells = [i for i in range(n) if activity[i] >= threshold]

                # 如果没有细胞超过阈值，至少让最活跃的一个学习
                if not active_cells:
                    max_i = int(np.argmax(activity))
                    active_cells = [max_i]

                state = _learn_step(state, probes, rng, cell_indices=active_cells)
            else:
                # 无限预算：所有细胞都学习
                state = _learn_step(state, probes, rng)

        # 测量分化度
        diff = measure_differentiation(state, probes)
        results[str(budget_val)] = {
            "final_cells": state.shape[0],
            "differentiation": diff,
        }

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="E1 身体环实验")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=100)
    args = parser.parse_args()

    results = run_experiment(seed=args.seed, rounds=args.rounds)

    # 保存结果
    output_dir = Path("runs/e1")
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "experiment": "E1 身体环",
        "description": "预算紧 → 分工专一（分化度）",
        "seed": args.seed,
        "rounds": args.rounds,
        "results": results,
    }

    report_path = output_dir / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"结果已保存到 {report_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
