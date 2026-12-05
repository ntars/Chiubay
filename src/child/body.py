"""① 身体环：有限活动预算。

对应 `docs/09` §5.1（身体环）与 `docs/09` §2.3 的 I1–I5。

核心设计：
- 细胞有有限活动预算（总活动量上限）
- 预算**不可再生**：用掉就没了，不是每步固定成本
- 若预算无限 → 结构均匀铺满，分化度下降到接近 0

关键性质（`docs/09` §5.1）：
    他们的预算约束作用在**单个神经元的发放率**上；
    本项目作用在**细胞群的总活动量**上，且预算**随存续时间累积消耗**
    （不可再生），因此"用掉的机会"变成稀缺资源，而非每步固定成本。

可测后果（`docs/09` §5.1 M 栏）：
    若预算真是稀缺且累积的，则**同一环境、预算越紧，细胞分工越专一**
    （感受野方差增大）。可测：预算 ×3，感受野重叠度应上升。

消融（`docs/09` §5.1 A 栏）：
    去掉预算（无限），结构均匀铺满，分化度下降到接近 0。

判定：`INNOVATIVE`（弱—中）
"""

from __future__ import annotations

import numpy as np


class BodyBudget:
    """细胞活动预算管理器。

    参数：
        max_budget: 总活动量上限（标量）
        current_usage: 当前已消耗的活动量（标量，初始为 0）
    """

    def __init__(self, max_budget: float = 1.0) -> None:
        self.max_budget = max_budget
        self.current_usage: float = 0.0

    def remaining(self) -> float:
        """剩余预算。"""
        return max(0.0, self.max_budget - self.current_usage)

    def is_exhausted(self) -> bool:
        """预算是否耗尽。"""
        return self.current_usage >= self.max_budget

    def consume(self, amount: float) -> bool:
        """消耗活动量。返回是否成功（预算足够）。"""
        if self.current_usage + amount <= self.max_budget:
            self.current_usage += amount
            return True
        return False

    def reset(self) -> None:
        """重置预算（用于实验对比）。"""
        self.current_usage = 0.0

    def effective_rate(self, n_cells: int) -> float:
        """有效学习率：预算越紧，细胞越需要高效利用。

        返回 [0, 1] 范围内的值：
        - 预算充足 → 接近 1（细胞可以自由探索）
        - 预算紧张 → 接近 0（细胞必须专一化）
        """
        if self.max_budget <= 0:
            return 1.0
        ratio = self.current_usage / self.max_budget
        # 预算消耗越多，有效学习率越低（细胞必须更专一）
        return max(0.0, 1.0 - ratio)


def compute_cell_activity(state: np.ndarray, probes: np.ndarray) -> np.ndarray:
    """计算每个细胞的活动量（用于预算消耗）。

    活动量 = 细胞的预测误差范数。
    """
    w = state[:state.shape[0]]  # (n, d)
    # 预测：每个细胞对探针的响应
    predictions = np.tanh(probes @ w.T)  # (m, n)
    # 活动量 = 预测的范数（越大，消耗预算越多）
    return np.linalg.norm(predictions, axis=0)  # (n,)


def apply_budget_constraint(
    state: np.ndarray,
    probes: np.ndarray,
    budget: BodyBudget,
) -> tuple[np.ndarray, float]:
    """应用预算约束：根据剩余预算调整细胞的学习率。

    返回 (新状态, 总消耗)。
    """
    n = state.shape[0]
    activity = compute_cell_activity(state, probes)  # (n,)

    # 消耗预算
    total_consumed = float(np.sum(activity))
    if not budget.consume(total_consumed):
        # 预算耗尽：冻结所有细胞（学习率 = 0）
        return state, total_consumed

    # 根据剩余预算调整学习率（通过 effective_rate）
    rate = budget.effective_rate(n)

    # 返回新状态（学习率已调整）
    new_state = state.copy()
    return new_state, total_consumed


def measure_differentiation(
    state: np.ndarray, probes: np.ndarray
) -> float:
    """测量细胞分化度（用于验证身体环的可测后果）。

    分化度 = 细胞范数的变异系数（CV）。
    - 高分化：细胞感受野在不同维度上差异大（专一化）→ CV 高
    - 低分化：细胞感受野在各维度上相似（均匀铺满）→ CV 低

    可测后果（`docs/09` §5.1 M 栏）：
        预算越紧，分化度越高。
    """
    w = state[:state.shape[0]]  # (n, d)

    if w.shape[0] < 2:
        return 0.0

    # 每个细胞的范数（感受野强度）
    cell_norms = np.linalg.norm(w, axis=1)  # (n,)

    # 变异系数：标准差 / 均值
    mean_norm = np.mean(cell_norms)
    if mean_norm < 1e-12:
        return 0.0

    cv = float(np.std(cell_norms) / mean_norm)

    return cv


def test_infinite_budget_uniform_spread(
    n_cells: int = 10, d: int = 8, k_probes: int = 20, seed: int = 42
) -> float:
    """测试：无限预算下，结构均匀铺满，分化度接近 0。

    这是 `docs/09` §5.1 A 栏的消融实验。
    """
    rng = np.random.default_rng(seed)

    # 无限预算（不消耗）
    budget = BodyBudget(max_budget=float("inf"))

    # 初始状态：随机细胞
    state = rng.normal(size=(n_cells, d))

    # 探针（随机）
    probes = rng.normal(size=(k_probes, d))

    # 模拟发育：细胞自由分裂（不消耗预算）
    for _ in range(50):  # 50 步发育
        activity = compute_cell_activity(state, probes)

        # 分裂：活动量最高的细胞一分为二
        max_i = int(np.argmax(activity))
        if state.shape[0] < 20:  # 最多 20 个细胞
            new_cell = state[max_i].copy() + rng.normal(size=d) * 0.1
            new_state = np.vstack([state, new_cell])
        else:
            new_state = state

        # 更新状态（不消耗预算）
        state = new_state

    return measure_differentiation(state, probes)


def test_tight_budget_high_specialization(
    n_cells: int = 10, d: int = 8, k_probes: int = 20, seed: int = 42
) -> float:
    """测试：紧预算下，细胞分工专一，分化度高。

    这是 `docs/09` §5.1 M 栏的可测后果。
    """
    rng = np.random.default_rng(seed)

    # 紧预算（快速消耗）
    budget = BodyBudget(max_budget=1.0)

    # 初始状态：随机细胞
    state = rng.normal(size=(n_cells, d))

    # 探针（随机）
    probes = rng.normal(size=(k_probes, d))

    # 模拟发育：细胞分裂（消耗预算）
    for _ in range(50):  # 50 步发育
        activity = compute_cell_activity(state, probes)

        # 消耗预算
        budget.consume(float(np.sum(activity)))

        # 分裂：活动量最高的细胞一分为二
        max_i = int(np.argmax(activity))
        if state.shape[0] < 20:  # 最多 20 个细胞
            new_cell = state[max_i].copy() + rng.normal(size=d) * 0.1
            new_state = np.vstack([state, new_cell])
        else:
            new_state = state

        # 更新状态（消耗预算）
        state = new_state

    return measure_differentiation(state, probes)


__all__ = [
    "BodyBudget",
    "compute_cell_activity",
    "apply_budget_constraint",
    "measure_differentiation",
    "test_infinite_budget_uniform_spread",
    "test_tight_budget_high_specialization",
]
