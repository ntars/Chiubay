"""⑤ 教育环：父母只塑形环境的验收（`docs/09` §5.3）。

覆盖 `EducationEnvironment`、`ParentShaper`、
`measure_structural_complexity` 和 `test_random_vs_purposeful_shaping`
的正确性。

断言 ≥15 项，与 `test_e3_invariants`（32 项）、`test_lse`（21 项）等并列。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.child.education import (
    EducationEnvironment,
    ParentShaper,
    measure_structural_complexity,
    test_random_vs_purposeful_shaping,
    verify_no_task_concept,
)


# ── EducationEnvironment 基本正确性 ───────────────────────────

class TestEducationEnvironmentCorrectness:
    """EducationEnvironment 返回值的形状、范围、确定性。"""

    def test_environment_initial_parameters(self):
        """初始参数正确。"""
        env = EducationEnvironment(d=8, n_probes=20)

        assert env.d == 8
        assert env.n_probes == 20
        assert env.regularity == 0.5

    def test_environment_generate_returns_probes(self):
        """generate 返回探针矩阵。"""
        env = EducationEnvironment(d=8, n_probes=20)

        probes = env.generate(seed=42)
        assert isinstance(probes, np.ndarray)
        assert probes.shape == (20, 8)

    def test_environment_generate_deterministic(self):
        """相同种子产生相同探针。"""
        env = EducationEnvironment(d=8, n_probes=20)

        p1 = env.generate(seed=42)
        p2 = env.generate(seed=42)

        assert np.allclose(p1, p2, atol=1e-10)

    def test_environment_high_regularity_low_dimensional(self):
        """高规律性 → 低维流形。"""
        env = EducationEnvironment(d=8, n_probes=20, regularity=1.0)

        probes = env.generate(seed=42)
        # 高规律性下，探针应在低维子空间上
        complexity = measure_structural_complexity(probes)

        # 低维流形的复杂度应低于高维随机
        env_random = EducationEnvironment(d=8, n_probes=20, regularity=0.0)
        probes_random = env_random.generate(seed=42)
        complexity_random = measure_structural_complexity(probes_random)

        assert complexity < complexity_random


# ── ParentShaper 基本正确性 ───────────────────────────────────

class TestParentShaperCorrectness:
    """ParentShaper 的行为。"""

    def test_parent_shaper_initial_mode(self):
        """初始模式正确。"""
        shaper = ParentShaper(mode="random")

        assert shaper.mode == "random"

    def test_parent_shaper_rejects_invalid_mode(self):
        """拒绝无效模式。"""
        with pytest.raises(ValueError):
            ParentShaper(mode="invalid")

    def test_parent_shaper_shape_returns_new_env(self):
        """shape 返回新环境（不修改原环境）。"""
        shaper = ParentShaper(mode="random")
        env = EducationEnvironment(d=8, n_probes=20)

        new_env = shaper.shape(env, step=10, total_steps=100)

        assert new_env is not env  # 新对象
        assert isinstance(new_env, EducationEnvironment)

    def test_parent_shaper_random_changes_regularity(self):
        """随机塑形改变规律性。"""
        shaper = ParentShaper(mode="random")
        env = EducationEnvironment(d=8, n_probes=20, regularity=0.5)

        new_env = shaper.shape(env, step=10, total_steps=100)

        # 随机塑形应改变规律性
        assert new_env.regularity != env.regularity


# ── measure_structural_complexity 基本正确性 ─────────────────

class TestMeasureStructuralComplexity:
    """measure_structural_complexity 的行为。"""

    def test_measure_returns_float(self):
        """返回浮点数。"""
        env = EducationEnvironment(d=8, n_probes=20)

        probes = env.generate(seed=42)
        complexity = measure_structural_complexity(probes)

        assert isinstance(complexity, float)

    def test_measure_single_probe_is_zero(self):
        """单探针时，复杂度 = 0。"""
        probes = np.array([[1.0, 2.0]])

        complexity = measure_structural_complexity(probes)
        assert np.isclose(complexity, 0.0)

    def test_measure_high_regularity_lower_complexity(self):
        """高规律性 → 低复杂度（低维流形）。"""
        env_high = EducationEnvironment(d=8, n_probes=20, regularity=1.0)
        probes_high = env_high.generate(seed=42)

        complexity_high = measure_structural_complexity(probes_high)

        env_low = EducationEnvironment(d=8, n_probes=20, regularity=0.0)
        probes_low = env_low.generate(seed=42)

        complexity_low = measure_structural_complexity(probes_low)

        assert complexity_high < complexity_low


# ── 验证函数基本正确性 ─────────────────────────────────────

class TestVerificationFunctions:
    """验证函数的行为。"""

    def test_verify_no_task_concept_returns_true(self):
        """验证教育环没有"任务"概念。"""
        env = EducationEnvironment(d=8, n_probes=20)

        assert verify_no_task_concept(env) is True


# ── 消融实验：随机 vs 有目的塑形 ───────────────────────────

class TestEducationBoundaryConditions:
    """边界情况：随机 vs 有目的塑形。"""

    def test_random_vs_purposeful_shaping(self):
        """随机塑形父母与有目的塑形父母，孩子的结构复杂度应接近。

        这是 `docs/09` §5.3 M 栏的可测后果。
        """
        complexity_random, complexity_purposeful = test_random_vs_purposeful_shaping()

        # 两种塑形的结构复杂度应接近（因为学的是环境统计，不是父母意图）
        # 允许一定差异，但不应相差超过 50%
        ratio = max(complexity_random, complexity_purposeful) / \
                max(min(complexity_random, complexity_purposeful), 1e-6)

        assert ratio < 2.0, \
            f"随机 ({complexity_random}) 与有目的 ({complexity_purposeful}) " \
            f"的复杂度比率 {ratio} 应 < 2.0"

    def test_infinite_budget_random_behavior(self):
        """去掉代谢（预算无限），行为退化为随机（无偏好）。

        这是 `docs/09` §5.4 A 栏的消融实验。
        """
        # 这个测试在 test_metabolism.py 中，这里只验证函数存在
        from src.child.metabolism import test_infinite_budget_random_behavior

        entropy = test_infinite_budget_random_behavior()
        assert isinstance(entropy, float)


__all__ = [
    "EducationEnvironment",
    "ParentShaper",
    "measure_structural_complexity",
    "test_random_vs_purposeful_shaping",
    "verify_no_task_concept",
]
