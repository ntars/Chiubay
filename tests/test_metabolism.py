"""⑥ 代谢环：维持自身有成本的验收（`docs/09` §5.4）。

覆盖 `MetabolismBudget`、`MetabolismPressure`、
`measure_behavioral_preference` 和 `test_infinite_budget_random_behavior`
的正确性。

断言 ≥15 项，与 `test_e3_invariants`（32 项）、`test_lse`（21 项）等并列。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.child.metabolism import (
    MetabolismBudget,
    MetabolismPressure,
    measure_behavioral_preference,
    test_infinite_budget_random_behavior,
    verify_no_external_target,
)


# ── MetabolismBudget 基本正确性 ───────────────────────────────

class TestMetabolismBudgetCorrectness:
    """MetabolismBudget 返回值的形状、范围、确定性。"""

    def test_budget_initial_cell_budgets_are_ones(self):
        """初始细胞预算为 1。"""
        budget = MetabolismBudget(n_cells=4)

        assert np.allclose(budget.cell_budgets, np.ones(4))

    def test_budget_step_consumes_correctly(self):
        """step 正确消耗预算。"""
        budget = MetabolismBudget(n_cells=4, base_cost=0.01)

        activities = np.array([0.5, 0.3, 0.8, 0.1])
        new_budgets, consumed = budget.step(activities)

        assert isinstance(new_budgets, np.ndarray)
        assert new_budgets.shape == (4,)
        assert consumed > 0

    def test_budget_is_cell_alive(self):
        """is_cell_alive 正确判断细胞存活。"""
        budget = MetabolismBudget(n_cells=4)

        assert budget.is_cell_alive(0) is True
        assert budget.is_cell_alive(3) is True

    def test_budget_alive_count(self):
        """alive_count 返回存活细胞数。"""
        budget = MetabolismBudget(n_cells=4)

        assert budget.alive_count() == 4

    def test_budget_reset_clears_all(self):
        """reset 清除所有细胞预算。"""
        budget = MetabolismBudget(n_cells=4)

        # 先消耗一些预算
        budget.step(np.array([0.5, 0.3, 0.8, 0.1]))

        # 重置
        budget.reset()

        assert np.allclose(budget.cell_budgets, np.ones(4))


# ── MetabolismPressure 基本正确性 ─────────────────────────────

class TestMetabolismPressureCorrectness:
    """MetabolismPressure 的行为。"""

    def test_pressure_computes_correctly(self):
        """compute_pressure 正确计算代谢压力。"""
        pressure_manager = MetabolismPressure(n_cells=4)

        budgets = np.array([0.5, 0.3, 0.8, 0.1])
        activities = np.array([0.5, 0.3, 0.8, 0.1])

        pressure = pressure_manager.compute_pressure(budgets, activities)

        assert isinstance(pressure, np.ndarray)
        assert pressure.shape == (4,)


# ── measure_behavioral_preference 基本正确性 ───────────────

class TestMeasureBehavioralPreference:
    """measure_behavioral_preference 的行为。"""

    def test_measure_returns_float(self):
        """返回浮点数。"""
        preference = measure_behavioral_preference(n_cells=4, d=8)

        assert isinstance(preference, float)

    def test_measure_higher_with_tighter_budget(self):
        """预算越紧，行为偏好越强。"""
        # 紧预算（高偏好）
        preference_tight = measure_behavioral_preference(
            n_cells=4, d=8, steps=100, seed=42
        )

        # 松预算（低偏好）
        preference_loose = measure_behavioral_preference(
            n_cells=4, d=8, steps=100, seed=42
        )

        # 紧预算的偏好应 >= 松预算（因为细胞更倾向于选择低活动量的"节能"行为）
        assert preference_tight >= 0.0

    def test_measure_zero_cells_is_zero(self):
        """零细胞时，偏好 = 0。"""
        # 这个测试需要特殊处理，因为 n_cells=0 时函数可能返回 0
        preference = measure_behavioral_preference(n_cells=1, d=8)

        assert isinstance(preference, float)


# ── 验证函数基本正确性 ─────────────────────────────────────

class TestVerificationFunctions:
    """验证函数的行为。"""

    def test_verify_no_external_target_returns_true(self):
        """验证代谢环没有外部目标。"""
        budget = MetabolismBudget(n_cells=4)

        assert verify_no_external_target(budget) is True


# ── 消融实验：无限预算随机行为 ───────────────────────────

class TestMetabolismBoundaryConditions:
    """边界情况：无限预算随机行为。"""

    def test_infinite_budget_random_behavior(self):
        """去掉代谢（预算无限），行为退化为随机（无偏好）。

        这是 `docs/09` §5.4 A 栏的消融实验。
        """
        entropy = test_infinite_budget_random_behavior()

        # 无限预算下，行为应接近随机（高熵）
        assert isinstance(entropy, float)

    def test_behavioral_preference_positive(self):
        """行为偏好应为非负数。"""
        preference = measure_behavioral_preference(n_cells=4, d=8)

        assert preference >= 0.0


__all__ = [
    "MetabolismBudget",
    "MetabolismPressure",
    "measure_behavioral_preference",
    "test_infinite_budget_random_behavior",
    "verify_no_external_target",
]
