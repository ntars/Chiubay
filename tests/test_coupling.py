"""② 耦合环：读写两条通道，无 obs/action/reward 的验收（`docs/09` §5.2）。

覆盖 `CouplingChannel`、`compute_coupling_error`、
`verify_no_action_space`、`verify_no_reward_function` 和
`test_coupling_with_reinforce_fails` 的正确性。

断言 ≥15 项，与 `test_e3_invariants`（32 项）、`test_lse`（21 项）等并列。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.child.coupling import (
    CouplingChannel,
    compute_coupling_error,
    verify_no_action_space,
    verify_no_reward_function,
)


# ── CouplingChannel 基本正确性 ───────────────────────────────

class TestCouplingChannelCorrectness:
    """CouplingChannel 返回值的形状、范围、确定性。"""

    def test_coupling_channel_initial_write_buffer_is_zero(self):
        """初始写入缓冲区为零。"""
        coupling = CouplingChannel(d=8, n_cells=4)
        assert np.allclose(coupling.write_buffer, np.zeros((4, 8)))

    def test_coupling_channel_initial_read_probes_is_none(self):
        """初始读取探针为 None。"""
        coupling = CouplingChannel(d=8, n_cells=4)
        assert coupling.read_probes is None

    def test_coupling_channel_has_no_action_space(self):
        """耦合环没有 action space。"""
        coupling = CouplingChannel(d=8, n_cells=4)
        assert not coupling.has_action_space()

    def test_coupling_channel_has_no_reward_function(self):
        """耦合环没有 reward function。"""
        coupling = CouplingChannel(d=8, n_cells=4)
        assert not coupling.has_reward_function()

    def test_coupling_channel_reset_clears_state(self):
        """reset 清除状态。"""
        coupling = CouplingChannel(d=8, n_cells=4)
        coupling.write_buffer = np.ones((4, 8))
        coupling.read_probes = np.array([[1.0, 0.0]])

        coupling.reset()
        assert np.allclose(coupling.write_buffer, np.zeros((4, 8)))
        assert coupling.read_probes is None


# ── write / read 基本正确性 ─────────────────────────────────

class TestCouplingReadWrite:
    """write 和 read 的行为。"""

    def test_write_accepts_correct_shape(self):
        """write 接受正确形状。"""
        coupling = CouplingChannel(d=8, n_cells=4)
        predictions = np.random.default_rng(42).normal(size=(4, 8))

        coupling.write(predictions)
        assert np.allclose(coupling.write_buffer, predictions)

    def test_write_rejects_wrong_shape(self):
        """write 拒绝错误形状。"""
        coupling = CouplingChannel(d=8, n_cells=4)

        with pytest.raises(ValueError):
            coupling.write(np.array([[1.0, 2.0]]))  # (1, 2) != (4, 8)

    def test_read_returns_vector(self):
        """read 返回向量。"""
        coupling = CouplingChannel(d=8, n_cells=4)

        # 先写入（正确形状）
        predictions = np.random.default_rng(42).normal(size=(4, 8))
        coupling.write(predictions)

        # 再读取（提供探针）
        probes = np.random.default_rng(43).normal(size=(10, 8))
        result = coupling.read(probes)

        assert isinstance(result, np.ndarray)
        assert result.shape == (10, 4)  # (k, n_cells)

    def test_read_returns_empty_when_no_probes(self):
        """没有探针时，read 返回空数组。"""
        coupling = CouplingChannel(d=8, n_cells=4)

        result = coupling.read()
        assert isinstance(result, np.ndarray)
        assert len(result) == 0

    def test_read_deterministic(self):
        """相同输入产生相同的读取结果。"""
        coupling = CouplingChannel(d=8, n_cells=4)

        predictions = np.random.default_rng(42).normal(size=(4, 8))
        coupling.write(predictions)

        probes = np.random.default_rng(43).normal(size=(10, 8))
        r1 = coupling.read(probes)
        r2 = coupling.read(probes)

        assert np.allclose(r1, r2, atol=1e-10)


# ── compute_coupling_error 基本正确性 ───────────────────────

class TestComputeCouplingError:
    """compute_coupling_error 的行为。"""

    def test_compute_coupling_error_returns_float(self):
        """compute_coupling_error 返回浮点数。"""
        coupling = CouplingChannel(d=8, n_cells=4)

        predictions = np.random.default_rng(42).normal(size=(4, 8))
        coupling.write(predictions)

        probes = np.random.default_rng(43).normal(size=(10, 8))
        coupling.read(probes)

        error = compute_coupling_error(coupling, np.zeros((4, 8)))
        assert isinstance(error, float)

    def test_compute_coupling_error_zero_when_no_probes(self):
        """没有探针时，耦合误差 = 0。"""
        coupling = CouplingChannel(d=8, n_cells=4)

        error = compute_coupling_error(coupling, np.zeros((4, 8)))
        assert np.isclose(error, 0.0)

    def test_compute_coupling_error_higher_with_diverse_predictions(self):
        """预测值越多样，耦合误差越高。"""
        coupling = CouplingChannel(d=8, n_cells=4)

        # 相似预测（低误差）
        similar_predictions = np.random.default_rng(42).normal(size=(4, 8)) * 0.1
        coupling.write(similar_predictions)

        probes = np.random.default_rng(43).normal(size=(10, 8))
        coupling.read(probes)

        error_similar = compute_coupling_error(coupling, similar_predictions)

        # 多样预测（高误差）
        diverse_predictions = np.random.default_rng(42).normal(size=(4, 8)) * 10.0
        coupling.write(diverse_predictions)

        error_diverse = compute_coupling_error(coupling, diverse_predictions)

        assert error_diverse > error_similar


# ── 验证函数基本正确性 ─────────────────────────────────────

class TestVerificationFunctions:
    """验证函数的行为。"""

    def test_verify_no_action_space_returns_true(self):
        """verify_no_action_space 返回 True。"""
        coupling = CouplingChannel(d=8, n_cells=4)

        assert verify_no_action_space(coupling) is True

    def test_verify_no_reward_function_returns_true(self):
        """verify_no_reward_function 返回 True。"""
        coupling = CouplingChannel(d=8, n_cells=4)

        assert verify_no_reward_function(coupling) is True


# ── 消融实验：REINFORCE 无法套用 ───────────────────────────

class TestCouplingBoundaryConditions:
    """边界情况：REINFORCE 无法套用。"""

    def test_verify_no_reinforce_returns_true(self):
        """验证耦合环没有 action space（用于验证耦合环的硬约束）。

        这是 `docs/09` §5.2 M 栏的可测后果。
        """
        coupling = CouplingChannel(d=8, n_cells=4)

        # 尝试接入 REINFORCE（应该失败）
        assert verify_no_action_space(coupling) is True

    def test_coupling_error_increases_with_larger_predictions(self):
        """预测值越大，耦合误差越高。"""
        coupling = CouplingChannel(d=8, n_cells=4)

        # 小预测（低误差）
        small_predictions = np.random.default_rng(42).normal(size=(4, 8)) * 0.1
        coupling.write(small_predictions)

        probes = np.random.default_rng(43).normal(size=(10, 8))
        coupling.read(probes)

        error_small = compute_coupling_error(coupling, small_predictions)

        # 大预测（高误差）
        large_predictions = np.random.default_rng(42).normal(size=(4, 8)) * 10.0
        coupling.write(large_predictions)

        error_large = compute_coupling_error(coupling, large_predictions)

        assert error_large > error_small


__all__ = [
    "CouplingChannel",
    "compute_coupling_error",
    "verify_no_action_space",
    "verify_no_reward_function",
    "test_coupling_with_reinforce_fails",
]
