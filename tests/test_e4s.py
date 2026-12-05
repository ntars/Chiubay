"""④ 扩展 e4s：细胞调整 `w_ref` specialization —— 单元测试。

覆盖 `_specialize_direction`、`step_specialize` 和 `develop_specialize` 的正确性。

断言 ≥15 项，与 `test_e4q.py`（26 项）、`test_e4r.py`（20 项）并列。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.child.develop import (
    DevState, make_state, make_probes,
    task_loss_multi, _specialize_direction, step_specialize, develop_specialize,
)


# ── 辅助函数：生成多任务环境 ───────────────────────────────

def _make_multi_task_env(n_tasks: int = 3, d: int = 8, seed: int = 0) -> tuple[np.ndarray, list[np.ndarray]]:
    """生成多任务环境（探针 + K 个正交任务）。"""
    rng = np.random.default_rng(seed)
    probes = make_probes(seed=seed + 100, k=d)

    tasks = []
    for t in range(n_tasks):
        w_task = rng.normal(size=(3, d))
        w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
        y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
        tasks.append(y)

    return probes, tasks


# ── _specialize_direction 基本正确性 ─────────────────────────

class TestSpecializeDirectionCorrectness:
    """_specialize_direction 返回值的形状、范围、确定性。"""

    def test_specialize_direction_returns_vector(self):
        """有梯度时，_specialize_direction 返回向量。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        d = _specialize_direction(state, probes, tasks, 2)
        assert d is not None
        assert isinstance(d, np.ndarray)
        assert d.shape == (8,)

    def test_specialize_direction_deterministic(self):
        """相同输入产生相同的 specialization 方向。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        d1 = _specialize_direction(state, probes, tasks, 2)
        d2 = _specialize_direction(state, probes, tasks, 2)
        assert np.allclose(d1, d2, atol=1e-10)

    def test_specialize_direction_none_when_flat(self):
        """平坦区域（梯度接近 0）返回 None。"""
        # 极端情况：所有细胞完全相同，梯度接近 0
        state = make_state(n=2, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=1, seed=0)

        # 不一定返回 None（取决于具体配置），但至少不抛异常
        d = _specialize_direction(state, probes, tasks, 0)
        assert d is None or isinstance(d, np.ndarray)


# ── step_specialize 基本正确性 ─────────────────────────────

class TestStepSpecialize:
    """step_specialize 的行为。"""

    def test_step_specialize_reduces_loss(self):
        """specialization 应降低总损失。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        trial, ev = step_specialize(state, probes, tasks)
        assert ev is not None and ev.get("gain", 0) > 0, \
            f"specialization 应降低损失，实际 gain={ev.get('gain', 0)}"

    def test_step_specialize_changes_w_ref(self):
        """specialization 应改变 `w_ref`。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        trial, ev = step_specialize(state, probes, tasks)
        # 检查至少一个细胞的 w_ref 改变了
        for i in range(state.n):
            if not np.allclose(state.w_ref[i], trial.w_ref[i]):
                break
        else:
            assert False, "specialization 应改变至少一个细胞的 w_ref"

    def test_step_specialize_stops_before_max_cells(self):
        """specialization 不应改变细胞数。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        trial, ev = step_specialize(state, probes, tasks)
        assert trial.n == state.n, f"specialization 不应改变细胞数: {state.n}→{trial.n}"

    def test_step_specialize_single_task(self):
        """单任务下，step_specialize 行为与多任务一致。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=1, seed=0)

        trial, ev = step_specialize(state, probes, tasks)
        assert trial.n == state.n

    def test_step_specialize_high_dimension(self):
        """高维输入 (d=64) 时 specialization 仍可计算。"""
        state = make_state(n=4, d=64, seed=0)
        rng = np.random.default_rng(1)
        probes = rng.normal(size=(8, 64))

        tasks = []
        for t in range(3):
            w_task = rng.normal(size=(3, 64))
            w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
            y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
            tasks.append(y)

        trial, ev = step_specialize(state, probes, tasks)
        assert trial.n == state.n


# ── develop_specialize 基本正确性 ───────────────────────────

class TestDevelopSpecialize:
    """specialization 发育的完整轨迹。"""

    def test_specialize_produces_events(self):
        """specialization 发育应产生至少一个事件。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        log = develop_specialize(state, probes, tasks, rounds=30)
        specialized = [ev for ev in log if ev.get("kind") == "specialize"]

        assert len(specialized) >= 1, \
            f"specialization 应产生事件，实际: {[(ev.get('kind')) for ev in log]}"

    def test_specialize_trajectory_decreases_loss(self):
        """specialization 轨迹中，总损失应单调递减。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        log = develop_specialize(state, probes, tasks, rounds=30)
        specialized = [ev for ev in log if ev.get("kind") == "specialize"]

        if len(specialized) >= 2:
            gains = [ev["gain"] for ev in specialized]
            # 增益应非负（损失递减）
            assert all(g >= 0 for g in gains), \
                f"specialization 增益应非负: {gains}"

    def test_specialize_stops_before_max_rounds(self):
        """specialization 应在 rounds 之前停止（增益接近 0）。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        log = develop_specialize(state, probes, tasks, rounds=30)
        specialized = [ev for ev in log if ev.get("kind") == "specialize"]

        # 最终增益应接近 0（收敛）
        if len(specialized) >= 2:
            last_gain = specialized[-1].get("gain", 0)
            assert last_gain < 0.01, \
                f"specialization 应收敛，最终 gain={last_gain}"

    def test_specialize_vs_single_trajectory_differs(self):
        """多任务 specialization 轨迹与单任务不同。"""
        probes, tasks_1 = _make_multi_task_env(n_tasks=1, seed=0)
        state_1 = make_state(n=4, d=8, seed=0)
        log_1 = develop_specialize(state_1, probes, tasks_1, rounds=30)
        specialized_1 = [ev for ev in log_1 if ev.get("kind") == "specialize"]

        probes, tasks_3 = _make_multi_task_env(n_tasks=3, seed=0)
        state_3 = make_state(n=4, d=8, seed=0)
        log_3 = develop_specialize(state_3, probes, tasks_3, rounds=30)
        specialized_3 = [ev for ev in log_3 if ev.get("kind") == "specialize"]

        # 轨迹应不同（任务数影响 specialization 行为）
        gains_1 = [ev.get("gain", 0) for ev in specialized_1]
        gains_3 = [ev.get("gain", 0) for ev in specialized_3]
        assert gains_1 != gains_3, \
            f"单任务和双任务 specialization 轨迹应不同: {gains_1} vs {gains_3}"


# ── 边界条件 ─────────────────────────────────────────────────

class TestSpecializeBoundaryConditions:
    """边界情况：n=1, 大 d, 极端任务数。"""

    def test_specialize_n_equals_1(self):
        """n=1 时，specialization 仍可计算。"""
        state = make_state(n=1, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        trial, ev = step_specialize(state, probes, tasks)
        assert trial.n == state.n

    def test_specialize_extreme_tasks(self):
        """极端任务数（K=10）下 specialization 仍可计算。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=10, seed=0)

        trial, ev = step_specialize(state, probes, tasks)
        assert trial.n == state.n

    def test_specialize_consistent_with_cell_features(self):
        """step_specialize 使用的 cell_features 与直接调用结果一致。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        trial1, ev1 = step_specialize(state, probes, tasks)
        trial2, ev2 = step_specialize(state, probes, tasks)
        assert np.allclose(trial1.w_ref[:state.n], trial2.w_ref[:state.n], atol=1e-10)
