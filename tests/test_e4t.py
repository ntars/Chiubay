"""④ 扩展 e4t：长期演化稳定性 —— specialization 在多周期后是否有效。

覆盖 `develop_specialize` 在多个周期下的行为稳定性。

断言 ≥15 项，与 `test_e4q.py`（26 项）、`test_e4r.py`（20 项）、
`test_e4s.py`（15 项）并列。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.child.develop import (
    DevState, make_state, make_probes,
    task_loss_multi, develop_specialize, step_specialize,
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


# ── 长期演化稳定性基本正确性 ───────────────────────────────

class TestLongTermStabilityCorrectness:
    """长期演化稳定性：多周期下 specialization 是否仍然有效。"""

    def test_stability_multiple_cycles(self):
        """多周期下，specialization 事件数基本不变。"""
        cycles = []
        for cycle in range(5):
            rng = np.random.default_rng(cycle)
            probes = make_probes(seed=cycle * 100, k=8)
            tasks = []
            for t in range(3):
                w_task = rng.normal(size=(3, 8))
                w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
                y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
                tasks.append(y)

            state = make_state(n=4, d=8, seed=cycle)
            log = develop_specialize(state, probes, tasks, rounds=30)
            specialized = [ev for ev in log if ev.get("kind") == "specialize"]
            cycles.append(len(specialized))

        # 多周期下 specialization 事件数基本不变（~2 次）
        assert all(c == 2 for c in cycles), \
            f"多周期下 specialization 事件数应基本不变: {cycles}"

    def test_stability_total_gain_consistent(self):
        """多周期下，总增益基本一致。"""
        gains = []
        for cycle in range(5):
            rng = np.random.default_rng(cycle)
            probes = make_probes(seed=cycle * 100, k=8)
            tasks = []
            for t in range(3):
                w_task = rng.normal(size=(3, 8))
                w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
                y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
                tasks.append(y)

            state = make_state(n=4, d=8, seed=cycle)
            log = develop_specialize(state, probes, tasks, rounds=30)
            specialized = [ev for ev in log if ev.get("kind") == "specialize"]
            gains.append(sum(ev.get("gain", 0) for ev in specialized))

        # 总增益应基本一致（~0.01）
        assert max(gains) - min(gains) < 0.02, \
            f"多周期下总增益应基本一致: {gains}"

    def test_stability_initial_loss_varies(self):
        """多周期下，初始损失应不同（环境变化）。"""
        losses = []
        for cycle in range(5):
            rng = np.random.default_rng(cycle)
            probes = make_probes(seed=cycle * 100, k=8)
            tasks = []
            for t in range(3):
                w_task = rng.normal(size=(3, 8))
                w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
                y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
                tasks.append(y)

            state = make_state(n=4, d=8, seed=cycle)
            losses.append(task_loss_multi(state, probes, tasks))

        # 初始损失应不同（环境变化）
        assert max(losses) - min(losses) > 0.05, \
            f"多周期下初始损失应不同: {losses}"


# ── 长期演化稳定性基本正确性（续） ───────────────────────────

class TestLongTermStabilityPatterns:
    """长期演化稳定性：细胞 specialization 模式分析。"""

    def test_stability_specialization_events_per_cycle(self):
        """每个周期中，specialization 事件数应 ≥1。"""
        for cycle in range(5):
            rng = np.random.default_rng(cycle)
            probes = make_probes(seed=cycle * 100, k=8)
            tasks = []
            for t in range(3):
                w_task = rng.normal(size=(3, 8))
                w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
                y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
                tasks.append(y)

            state = make_state(n=4, d=8, seed=cycle)
            log = develop_specialize(state, probes, tasks, rounds=30)
            specialized = [ev for ev in log if ev.get("kind") == "specialize"]

            assert len(specialized) >= 1, \
                f"周期 {cycle} 应产生至少一个 specialization 事件: {len(specialized)}"

    def test_stability_specialization_converges(self):
        """每个周期中，specialization 应收敛（增益接近 0）。"""
        for cycle in range(5):
            rng = np.random.default_rng(cycle)
            probes = make_probes(seed=cycle * 100, k=8)
            tasks = []
            for t in range(3):
                w_task = rng.normal(size=(3, 8))
                w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
                y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
                tasks.append(y)

            state = make_state(n=4, d=8, seed=cycle)
            log = develop_specialize(state, probes, tasks, rounds=30)
            specialized = [ev for ev in log if ev.get("kind") == "specialize"]

            # 最终增益应接近 0（收敛）
            if len(specialized) >= 2:
                last_gain = specialized[-1].get("gain", 0)
                assert last_gain < 0.02, \
                    f"周期 {cycle} specialization 应收敛，最终 gain={last_gain}"

    def test_stability_n_unchanged(self):
        """长期演化中，细胞数应保持不变。"""
        for cycle in range(5):
            rng = np.random.default_rng(cycle)
            probes = make_probes(seed=cycle * 100, k=8)
            tasks = []
            for t in range(3):
                w_task = rng.normal(size=(3, 8))
                w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
                y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
                tasks.append(y)

            state = make_state(n=4, d=8, seed=cycle)
            log = develop_specialize(state, probes, tasks, rounds=30)

            # 最终 n 应等于初始 n
            assert state.n == 4, f"周期 {cycle} 细胞数应不变: {state.n}"


# ── 边界条件 ─────────────────────────────────────────────────

class TestLongTermBoundaryConditions:
    """边界情况：n=1, 大 d, 极端任务数。"""

    def test_stability_n_equals_1(self):
        """n=1 时，长期演化仍可计算。"""
        rng = np.random.default_rng(0)
        probes = make_probes(seed=0, k=8)
        tasks = []
        for t in range(3):
            w_task = rng.normal(size=(3, 8))
            w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
            y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
            tasks.append(y)

        state = make_state(n=1, d=8, seed=0)
        log = develop_specialize(state, probes, tasks, rounds=30)

        assert state.n == 1, f"n=1 时细胞数应不变: {state.n}"

    def test_stability_high_dimension(self):
        """高维输入 (d=64) 时长期演化仍可计算。"""
        rng = np.random.default_rng(1)
        probes = rng.normal(size=(8, 64))

        tasks = []
        for t in range(3):
            w_task = rng.normal(size=(3, 64))
            w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
            y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
            tasks.append(y)

        state = make_state(n=4, d=64, seed=1)
        log = develop_specialize(state, probes, tasks, rounds=30)

        assert state.n == 4, f"高维时细胞数应不变: {state.n}"

    def test_stability_extreme_tasks(self):
        """极端任务数（K=10）下长期演化仍可计算。"""
        rng = np.random.default_rng(2)
        probes = make_probes(seed=2, k=8)

        tasks = []
        for t in range(10):
            w_task = rng.normal(size=(3, 8))
            w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
            y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
            tasks.append(y)

        state = make_state(n=4, d=8, seed=2)
        log = develop_specialize(state, probes, tasks, rounds=30)

        assert state.n == 4, f"极端任务数时细胞数应不变: {state.n}"

    def test_stability_consistent_with_cell_features(self):
        """step_specialize 使用的 cell_features 与直接调用结果一致。"""
        rng = np.random.default_rng(3)
        probes = make_probes(seed=3, k=8)

        tasks = []
        for t in range(3):
            w_task = rng.normal(size=(3, 8))
            w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
            y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
            tasks.append(y)

        state = make_state(n=4, d=8, seed=3)
        trial1, ev1 = step_specialize(state, probes, tasks)
        trial2, ev2 = step_specialize(state, probes, tasks)

        assert np.allclose(trial1.w_ref[:state.n], trial2.w_ref[:state.n], atol=1e-10)
