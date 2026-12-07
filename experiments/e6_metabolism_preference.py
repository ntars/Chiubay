"""E6 代谢环实验：无外部目标仍有偏好。

## 目标

验证代谢环的可测后果（`docs/09` §5.4 M 栏）：
    若目标真从内部产生，则**去掉所有外部目标后，系统仍会主动选择能降低
    自身消耗的行为**。可测：无任务环境中，行为分布应偏离随机（有偏好），
    且偏好随预算紧张程度变化。

## 用法

    python experiments/e6_metabolism_preference.py [--seed SEED] [--rounds ROUNDS]

## 产出

`runs/e6_metabolism/report.json` — 不同预算水平下的行为偏好对比。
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
)
from src.child.metabolism import (
    MetabolismBudget,
    MetabolismPressure,
    test_infinite_budget_random_behavior,
)


def _learn_step(
    state: np.ndarray,
    probes: np.ndarray,
    pressure: np.ndarray,
    rng: np.random.Generator,
    cell_indices: list[int] | None = None,
) -> np.ndarray:
    """模拟细胞学习：向低能耗方向移动。

    关键设计（`docs/09` §5.4 M 栏）：
        - 每个细胞向自己的"低能耗状态"学习（不是随机目标）
        - 紧预算下，只有低能耗的细胞能存活并学习 → 高偏好
        - 无限预算下，所有细胞均匀探索 → 低偏好

    参数：
        state: (n, d) 细胞状态矩阵
        probes: (m, d) 探针（用于计算活动量）
        pressure: (n,) 每个细胞的代谢压力（越高越需要降低消耗）
        rng: 随机数生成器
        cell_indices: 要学习的细胞索引列表（None = 全部）

    返回：
        更新后的状态矩阵 (n, d)
    """
    n = state.shape[0]
    new_state = state.copy()

    if cell_indices is None:
        cell_indices = list(range(n))

    for idx, i in enumerate(cell_indices):
        # 关键：每个细胞向自己的"低能耗状态"学习
        # 学习方向 = -当前活动量梯度（向低能耗移动）
        gradient = state[i].copy()  # 当前状态的梯度

        # 学习步长由代谢压力驱动（压力越大，学习越快）
        step_size = 0.2 + pressure[idx] * 0.5

        # 添加随机扰动（模拟分裂/变异）
        perturbation = rng.normal(size=state.shape[1]) * 0.3

        # 向低能耗状态移动（梯度下降）
        new_state[i] = state[i] - step_size * gradient + perturbation

    return new_state


def run_experiment(
    seed: int = 42,
    rounds: int = 100,
    n_cells: int = 4,
    d: int = 8,
    k_probes: int = 20,
) -> dict:
    """运行 E6 实验：不同预算水平下的行为偏好对比。

    关键设计（`docs/09` §5.4 M 栏）：
        - 初始细胞相同（感受野一致，低分化度 = 0）
        - 紧预算 → 只有"好"的细胞（低能耗）能存活并学习 → 高偏好
        - 无限预算 → 所有细胞均匀探索 → 低偏好

    参数：
        seed: 随机种子
        rounds: 模拟轮数
        n_cells: 细胞数
        d: 维度
        k_probes: 探针数

    返回：
        实验结果字典。
    """
    rng = np.random.default_rng(seed)

    # 不同预算水平（从紧到松）
    budget_levels = [0.0, 0.01, 0.05, 0.1]
    results = {}

    for base_cost in budget_levels:
        # 初始化代谢预算
        budget_manager = MetabolismBudget(n_cells=n_cells, base_cost=base_cost)

        # 初始化代谢压力管理器
        pressure_manager = MetabolismPressure(n_cells=n_cells)

        # 初始化细胞状态（相同初始感受野 → 低分化度 = 0）
        base_state = rng.normal(size=d) * 0.5

        # 每个细胞添加不同的初始扰动（模拟分裂/变异）
        perturbations = rng.normal(size=(n_cells, d)) * 0.2
        state = np.array([base_state + perturbations[i] for i in range(n_cells)])

        # 探针（用于计算活动量）
        probes = rng.normal(size=(k_probes, d))

        # 模拟无任务环境中的行为
        behaviors = []  # (rounds,)

        for step in range(rounds):
            # 计算活动量（由细胞状态决定，不是随机生成）
            activities = compute_cell_activity(state, probes)  # (n,)

            # 执行代谢
            new_budgets, _ = budget_manager.step(activities)

            # 计算每个细胞的代谢压力
            pressure = pressure_manager.compute_pressure(new_budgets, activities)

            # 检查哪些细胞存活
            alive_mask = np.array([budget_manager.is_cell_alive(i) for i in range(n_cells)])
            alive_count = int(np.sum(alive_mask))

            if alive_count > 0:
                # 关键：根据预算水平决定哪些细胞学习
                if base_cost > 0:
                    # 紧预算：只有活动量最低的细胞学习（其他冻结）
                    alive_indices = [i for i in range(n_cells) if alive_mask[i]]
                    alive_activities = activities[alive_indices]

                    # 选择活动量最低的细胞（最节能的）
                    threshold = np.percentile(alive_activities, 100 - (base_cost * 100))
                    active_cells = [i for i, a in zip(alive_indices, alive_activities) if a <= threshold]

                    # 如果没有细胞低于阈值，至少让最节能的一个学习
                    if not active_cells:
                        min_activity_idx = int(np.argmin(alive_activities))
                        active_cells = [alive_indices[min_activity_idx]]

                    # 获取活跃细胞的代谢压力（按顺序对应）
                    active_pressure = pressure[active_cells]

                    state = _learn_step(state, probes, active_pressure, rng, cell_indices=active_cells)
                else:
                    # 无限预算：所有细胞都学习
                    state = _learn_step(state, probes, pressure, rng)

                # 记录行为（选择存活细胞中活动量最低的）
                alive_activities = activities[alive_mask]
                if len(alive_activities) > 0:
                    min_activity_idx = int(np.argmin(alive_activities))
                    behaviors.append(min_activity_idx)

        # 计算行为分布的熵（越低越有偏好）
        if len(behaviors) == 0:
            preference = 0.0
        else:
            behavior_counts = np.bincount(behaviors, minlength=n_cells).astype(float)
            total = np.sum(behavior_counts)

            if total < 1e-12:
                preference = 0.0
            else:
                probs = behavior_counts / total

                # 熵
                entropy = -np.sum(probs * np.log(probs + 1e-12))

                # 最大熵（均匀分布）
                max_entropy = np.log(n_cells)

                if max_entropy < 1e-12:
                    preference = 0.0
                else:
                    normalized_entropy = entropy / max_entropy
                    preference = float(1.0 - normalized_entropy)

        results[str(base_cost)] = {
            "preference": preference,
            "total_steps": len(behaviors),
        }

    # 无限预算（消融实验）
    infinite_entropy = test_infinite_budget_random_behavior()

    return {
        "results": results,
        "infinite_budget_entropy": infinite_entropy,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E6 代谢环实验")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=100)
    args = parser.parse_args()

    results = run_experiment(seed=args.seed, rounds=args.rounds)

    # 保存结果
    output_dir = Path("runs/e6_metabolism")
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "experiment": "E6 代谢环",
        "description": "无外部目标仍有偏好（行为分布偏离随机，且随预算变化）",
        "seed": args.seed,
        "rounds": args.rounds,
        **results,
    }

    report_path = output_dir / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"结果已保存到 {report_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
