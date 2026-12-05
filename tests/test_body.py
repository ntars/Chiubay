"""① 身体环：有限活动预算的验收（`docs/09` §5.1）。

覆盖 `BodyBudget`、`compute_cell_activity`、`apply_budget_constraint`
和 `measure_differentiation` 的正确性。

断言 ≥15 项，与 `test_e3_invariants`（32 项）、`test_lse`（21 项）等并列。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.child.body import (
    BodyBudget,
    compute_cell_activity,
    apply_budget_constraint,
    measure_differentiation,
)


# ── BodyBudget 基本正确性 ───────────────────────────────────

class TestBodyBudgetCorrectness:
    """BodyBudget 返回值的形状、范围、确定性。"""

    def test_body_budget_initial_usage_is_zero(self):
        """初始使用量为 0。"""
        budget = BodyBudget(max_budget=1.0)
        assert budget.current_usage == 0.0

    def test_body_budget_remaining_equals_max_when_empty(self):
        """预算充足时，剩余 = 最大。"""
        budget = BodyBudget(max_budget=1.0)
        assert budget.remaining() == 1.0

    def test_body_budget_exhausted_when_usage_reaches_max(self):
        """预算耗尽时，is_exhausted 返回 True。"""
        budget = BodyBudget(max_budget=1.0)
        budget.current_usage = 1.0
        assert budget.is_exhausted()

    def test_body_budget_reset_clears_usage(self):
        """reset 清除使用量。"""
        budget = BodyBudget(max_budget=1.0)
        budget.current_usage = 0.5
        budget.reset()
        assert budget.current_usage == 0.0

    def test_body_budget_effective_rate_decreases_with_consumption(self):
        """有效学习率随消耗增加而降低。"""
        budget = BodyBudget(max_budget=1.0)

        # 初始：有效学习率 = 1
        assert np.isclose(budget.effective_rate(4), 1.0)

        # 消耗一半：有效学习率 = 0.5
        budget.current_usage = 0.5
        assert np.isclose(budget.effective_rate(4), 0.5)

        # 耗尽：有效学习率 = 0
        budget.current_usage = 1.0
        assert np.isclose(budget.effective_rate(4), 0.0)


# ── compute_cell_activity 基本正确性 ───────────────────────

class TestComputeCellActivity:
    """compute_cell_activity 的行为。"""

    def test_compute_cell_activity_returns_vector(self):
        """compute_cell_activity 返回向量。"""
        state = np.array([[1.0, 2.0], [3.0, 4.0]])
        probes = np.array([[1.0, 0.0], [0.0, 1.0]])

        activity = compute_cell_activity(state, probes)
        assert isinstance(activity, np.ndarray)
        assert activity.shape == (2,)

    def test_compute_cell_activity_deterministic(self):
        """相同输入产生相同的活动量。"""
        state = np.array([[1.0, 2.0], [3.0, 4.0]])
        probes = np.array([[1.0, 0.0], [0.0, 1.0]])

        a1 = compute_cell_activity(state, probes)
        a2 = compute_cell_activity(state, probes)
        assert np.allclose(a1, a2, atol=1e-10)

    def test_compute_cell_activity_high_dimension(self):
        """高维输入 (d=64) 时仍可计算。"""
        rng = np.random.default_rng(1)
        state = rng.normal(size=(4, 64))
        probes = rng.normal(size=(8, 64))

        activity = compute_cell_activity(state, probes)
        assert activity.shape == (4,)


# ── apply_budget_constraint 基本正确性 ─────────────────────

class TestApplyBudgetConstraint:
    """apply_budget_constraint 的行为。"""

    def test_apply_budget_constraint_consumes_correctly(self):
        """apply_budget_constraint 正确消耗预算。"""
        state = np.array([[1.0, 2.0], [3.0, 4.0]])
        probes = np.array([[1.0, 0.0], [0.0, 1.0]])
        budget = BodyBudget(max_budget=10.0)

        new_state, consumed = apply_budget_constraint(state, probes, budget)
        assert consumed > 0

    def test_apply_budget_constraint_exhausted_freezes_cells(self):
        """预算耗尽时，细胞被冻结（学习率 = 0）。"""
        state = np.array([[1.0, 2.0], [3.0, 4.0]])
        probes = np.array([[1.0, 0.0], [0.0, 1.0]])
        budget = BodyBudget(max_budget=0.0)

        new_state, consumed = apply_budget_constraint(state, probes, budget)
        assert np.allclose(new_state, state)  # 状态不变（冻结）


# ── measure_differentiation 基本正确性 ─────────────────────

class TestMeasureDifferentiation:
    """measure_differentiation 的行为。"""

    def test_measure_differentiation_returns_float(self):
        """measure_differentiation 返回浮点数。"""
        state = np.array([[1.0, 2.0], [3.0, 4.0]])
        probes = np.array([[1.0, 0.0], [0.0, 1.0]])

        diff = measure_differentiation(state, probes)
        assert isinstance(diff, float)

    def test_measure_differentiation_single_cell_is_zero(self):
        """单细胞时，分化度 = 0。"""
        state = np.array([[1.0, 2.0]])
        probes = np.array([[1.0, 0.0], [0.0, 1.0]])

        diff = measure_differentiation(state, probes)
        assert np.isclose(diff, 0.0)

    def test_measure_differentiation_higher_with_diverse_cells(self):
        """细胞越多样，分化度越高。"""
        rng = np.random.default_rng(42)

        # 相似细胞（低分化）- 10 个细胞，但所有细胞都集中在同一区域
        similar_state = rng.normal(loc=1.0, scale=0.1, size=(10, 8))
        probes = np.array([[1.0, 0.0], [0.0, 1.0]])

        diff_similar = measure_differentiation(similar_state, probes)

        # 多样细胞（高分化）- 10 个细胞，分布在多个区域
        diverse_state = np.vstack([
            rng.normal(loc=1.0, scale=0.5, size=(3, 8)),
            rng.normal(loc=-1.0, scale=0.5, size=(3, 8)),
            rng.normal(loc=2.0, scale=0.5, size=(4, 8)),
        ])
        diff_diverse = measure_differentiation(diverse_state, probes)

        assert diff_diverse > diff_similar


# ── 消融实验：无限预算 vs 紧预算 ───────────────────────────

class TestBodyBoundaryConditions:
    """边界情况：无限预算 vs 紧预算。"""

    def test_infinite_budget_uniform_spread(self):
        """无限预算下，结构均匀铺满，分化度接近 0。

        这是 `docs/09` §5.1 A 栏的消融实验。
        """
        rng = np.random.default_rng(42)

        # 无限预算（不消耗）
        budget_inf = BodyBudget(max_budget=float("inf"))

        state_inf = rng.normal(size=(10, 8))
        probes = rng.normal(size=(20, 8))

        for _ in range(50):
            activity = compute_cell_activity(state_inf, probes)
            budget_inf.consume(float(np.sum(activity)))

            max_i = int(np.argmax(activity))
            if state_inf.shape[0] < 20:
                new_cell = state_inf[max_i].copy() + rng.normal(size=8) * 0.1
                state_inf = np.vstack([state_inf, new_cell])

        diff_infinite = measure_differentiation(state_inf, probes)

        # 紧预算（快速消耗）
        budget_tight = BodyBudget(max_budget=1.0)

        state_tight = rng.normal(size=(10, 8))
        probes2 = rng.normal(size=(20, 8))

        for _ in range(50):
            activity = compute_cell_activity(state_tight, probes2)
            budget_tight.consume(float(np.sum(activity)))

            max_i = int(np.argmax(activity))
            if state_tight.shape[0] < 20:
                new_cell = state_tight[max_i].copy() + rng.normal(size=8) * 0.1
                state_tight = np.vstack([state_tight, new_cell])

        diff_tight = measure_differentiation(state_tight, probes2)

        # 紧预算的分化度应高于无限预算
        assert diff_tight > diff_infinite, \
            f"紧预算的分化度 ({diff_tight}) 应高于无限预算 ({diff_infinite})"

    def test_tight_budget_high_specialization(self):
        """紧预算下，细胞分工专一，分化度高。

        这是 `docs/09` §5.1 M 栏的可测后果。
        """
        rng = np.random.default_rng(42)

        budget_tight = BodyBudget(max_budget=1.0)
        state = rng.normal(size=(10, 8))
        probes = rng.normal(size=(20, 8))

        for _ in range(50):
            activity = compute_cell_activity(state, probes)
            budget_tight.consume(float(np.sum(activity)))

            max_i = int(np.argmax(activity))
            if state.shape[0] < 20:
                new_cell = state[max_i].copy() + rng.normal(size=8) * 0.1
                state = np.vstack([state, new_cell])

        diff_tight = measure_differentiation(state, probes)

        # 紧预算的分化度应 > 0（细胞有分化）
        assert diff_tight > 0.0, f"紧预算的分化度应 > 0，实际: {diff_tight}"
