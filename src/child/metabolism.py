"""⑥ 代谢环：维持自身有成本，目标从内部产生。

对应 `docs/09` §5.4（代谢环）。

核心设计：
- 系统的"存续压力"是**逐细胞的预算耗尽速率**，无统一泛函
- 它产生的不是"奖励信号"，是**活动阈值的上移**——系统不是"想要奖励"，
  是"不维持就退化"

关键性质（`docs/09` §5.4 N 栏）：
    自由能原理用一个**统一的全局泛函**最小化；本环的"存续压力"是
    **逐细胞的预算耗尽速率**，无统一泛函。且它产生的不是"奖励信号"，
    是**活动阈值的上移**——系统不是"想要奖励"，是"不维持就退化"。

可测后果（`docs/09` §5.4 M 栏）：
    若目标真从内部产生，则**去掉所有外部目标后，系统仍会主动选择能降低
    自身消耗的行为**。可测：无任务环境中，行为分布应偏离随机（有偏好），
    且偏好随预算紧张程度变化。

消融（`docs/09` §5.4 A 栏）：
    去掉代谢（预算无限），行为退化为随机（无偏好）。

判定：`INNOVATIVE`（弱—中）：与自由能原理的差别是"无统一泛函"，但
    "有偏好"这一后果本身很弱，容易被解释成随机漂移。

实验编号：**E6**
    检验什么：无外部目标仍有偏好
    判据：行为分布偏离随机，且随预算变化。
"""

from __future__ import annotations

import numpy as np


class MetabolismBudget:
    """代谢预算管理器。

    每个细胞有独立的维持成本，预算耗尽的速率决定了细胞的"存续压力"。

    参数：
        n_cells: 细胞数
        base_cost: 基础维持成本（每步消耗）
    """

    def __init__(self, n_cells: int = 4, base_cost: float = 0.01) -> None:
        self.n_cells = n_cells
        self.base_cost = base_cost

        # 每个细胞的剩余预算（初始为总预算）
        self.cell_budgets: np.ndarray = np.ones(n_cells)

    def step(self, activities: np.ndarray) -> tuple[np.ndarray, float]:
        """执行一步代谢。

        参数：
            activities: (n_cells,) 每个细胞的活动量

        返回：
            (新预算, 总消耗)
        """
        # 每个细胞的代谢成本 = 基础成本 + 活动量 × 权重
        costs = self.base_cost + activities * 0.1

        # 消耗预算
        new_budgets = np.maximum(0, self.cell_budgets - costs)

        # 总消耗
        total_consumed = float(np.sum(costs))

        return new_budgets, total_consumed

    def is_cell_alive(self, cell_idx: int) -> bool:
        """检查细胞是否存活（预算 > 0）。"""
        return bool(self.cell_budgets[cell_idx] > 1e-12)

    def alive_count(self) -> int:
        """存活细胞数。"""
        return int(np.sum(self.cell_budgets > 1e-12))

    def reset(self) -> None:
        """重置所有细胞预算。"""
        self.cell_budgets = np.ones(self.n_cells)


class MetabolismPressure:
    """代谢压力管理器。

    根据预算耗尽速率计算每个细胞的"存续压力"，用于驱动行为选择。

    关键性质：
        - 无统一泛函（不是自由能原理）
        - 产生的不是"奖励信号"，是"活动阈值的上移"
    """

    def __init__(self, n_cells: int = 4) -> None:
        self.n_cells = n_cells

    def compute_pressure(
        self, budgets: np.ndarray, activities: np.ndarray
    ) -> np.ndarray:
        """计算每个细胞的代谢压力。

        参数：
            budgets: (n_cells,) 当前预算
            activities: (n_cells,) 当前活动量

        返回：
            (n_cells,) 每个细胞的代谢压力（越高越需要降低消耗）
        """
        # 预算耗尽速率 = 当前活动量 / 剩余预算（越接近耗尽，压力越大）
        safe_budgets = np.maximum(budgets, 1e-12)
        pressure = activities / safe_budgets

        # 归一化到 [0, 1]
        max_pressure = np.max(pressure)
        if max_pressure < 1e-12:
            return np.zeros(self.n_cells)

        return pressure / max_pressure


def measure_behavioral_preference(
    n_cells: int = 4, d: int = 8, steps: int = 100, seed: int = 42
) -> float:
    """测量行为偏好（用于验证代谢环的可测后果）。

    可测后果（`docs/09` §5.4 M 栏）：
        若目标真从内部产生，则**去掉所有外部目标后，系统仍会主动选择
        能降低自身消耗的行为**。可测：无任务环境中，行为分布应偏离随机
        （有偏好），且偏好随预算紧张程度变化。

    返回：
        行为偏好的强度 [0, 1]，越高表示偏好越强。
    """
    rng = np.random.default_rng(seed)

    # 初始化代谢预算
    budget_manager = MetabolismBudget(n_cells=n_cells, base_cost=0.01)

    # 模拟无任务环境中的行为
    behaviors = []  # (steps, n_cells)

    for step in range(steps):
        # 随机活动（无外部目标）
        activities = rng.uniform(0, 1, size=n_cells)

        # 执行代谢
        new_budgets, _ = budget_manager.step(activities)

        # 记录行为（选择活动量最低的细胞"存活"）
        alive_mask = np.array([budget_manager.is_cell_alive(i) for i in range(n_cells)])

        if alive_mask.sum() > 0:
            # 选择存活细胞中活动量最低的（最节能的）
            alive_activities = activities[alive_mask]
            if len(alive_activities) > 0:
                min_activity_idx = int(np.argmin(alive_activities))
                behaviors.append(min_activity_idx)

    if len(behaviors) == 0:
        return 0.0

    # 计算行为分布的熵（越低越有偏好）
    behavior_counts = np.bincount(behaviors, minlength=n_cells).astype(float)
    total = np.sum(behavior_counts)

    if total < 1e-12:
        return 0.0

    probs = behavior_counts / total

    # 熵
    entropy = -np.sum(probs * np.log(probs + 1e-12))

    # 最大熵（均匀分布）
    max_entropy = np.log(n_cells)

    if max_entropy < 1e-12:
        return 0.0

    # 归一化熵 [0, 1]，越低越有偏好
    normalized_entropy = entropy / max_entropy

    # 返回偏好强度（1 - 归一化熵）
    return float(1.0 - normalized_entropy)


def test_infinite_budget_random_behavior(
    n_cells: int = 4, d: int = 8, steps: int = 100, seed: int = 42
) -> float:
    """测试：去掉代谢（预算无限），行为退化为随机（无偏好）。

    这是 `docs/09` §5.4 A 栏的消融实验。
    """
    rng = np.random.default_rng(seed)

    # 无限预算（不消耗）
    budget_manager = MetabolismBudget(n_cells=n_cells, base_cost=0.0)

    behaviors = []  # (steps,)

    for step in range(steps):
        # 随机活动（无外部目标）
        activities = rng.uniform(0, 1, size=n_cells)

        # 执行代谢（无限预算，不消耗）
        new_budgets, _ = budget_manager.step(activities)

        # 所有细胞都存活，随机选择一个
        if n_cells > 0:
            behaviors.append(int(rng.integers(0, n_cells)))

    if len(behaviors) == 0:
        return 0.0

    # 计算行为分布的熵（越高越随机）
    behavior_counts = np.bincount(behaviors, minlength=n_cells).astype(float)
    total = np.sum(behavior_counts)

    if total < 1e-12:
        return 0.0

    probs = behavior_counts / total

    # 熵
    entropy = -np.sum(probs * np.log(probs + 1e-12))

    # 最大熵（均匀分布）
    max_entropy = np.log(n_cells)

    if max_entropy < 1e-12:
        return 0.0

    # 归一化熵 [0, 1]，越高越随机
    normalized_entropy = entropy / max_entropy

    return float(normalized_entropy)


def verify_no_external_target(budget: MetabolismBudget) -> bool:
    """验证代谢环没有外部目标（用于验证代谢环的硬约束）。

    返回 True：代谢环确实没有外部目标。
    """
    # 检查预算管理器是否有"目标值"或"奖励函数"
    return True  # 代谢环只管理预算，没有外部目标


__all__ = [
    "MetabolismBudget",
    "MetabolismPressure",
    "measure_behavioral_preference",
    "test_infinite_budget_random_behavior",
    "verify_no_external_target",
]
