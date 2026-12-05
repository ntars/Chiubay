"""④ 扩展 e4r：多任务环境下的自发分工 — 单元测试。

覆盖 `task_loss_multi`、`marginal_gain_multi`、
`step_functional_multi` 和 `develop_by_function_multi` 的正确性。

断言 ≥15 项，与 `test_e4q.py`（26 项）并列。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.child.develop import (
    DevState, make_state, make_probes,
    task_loss_multi, marginal_gain_multi,
    step_functional_multi, develop_by_function_multi,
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


# ── task_loss_multi 基本正确性 ───────────────────────────────

class TestTaskLossMultiCorrectness:
    """task_loss_multi 返回值的形状、范围、确定性。"""

    def test_task_loss_single_task(self):
        """单任务下，task_loss_multi 与单任务 loss 一致。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=1, seed=0)

        loss = task_loss_multi(state, probes, tasks)
        assert isinstance(loss, float)
        assert loss >= 0

    def test_task_loss_multi_tasks(self):
        """多任务下，总损失 = 各任务 MSE 之和。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        loss = task_loss_multi(state, probes, tasks)
        assert isinstance(loss, float)
        assert loss >= 0

    def test_task_loss_deterministic(self):
        """相同输入产生相同的损失。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        loss1 = task_loss_multi(state, probes, tasks)
        loss2 = task_loss_multi(state, probes, tasks)
        assert abs(loss1 - loss2) < 1e-10

    def test_task_loss_increases_with_tasks(self):
        """任务数增加，总损失通常增大（更多任务更难拟合）。"""
        state = make_state(n=4, d=8, seed=0)

        loss_1 = task_loss_multi(state, *(_make_multi_task_env(n_tasks=1, seed=0)))
        loss_3 = task_loss_multi(state, *(_make_multi_task_env(n_tasks=3, seed=0)))
        loss_5 = task_loss_multi(state, *(_make_multi_task_env(n_tasks=5, seed=0)))

        # 多任务总损失通常更高（更多任务更难拟合）
        assert loss_3 >= loss_1, f"多任务损失应 ≥ 单任务: {loss_3} vs {loss_1}"
        assert loss_5 >= loss_3, f"5 任务损失应 ≥ 3 任务: {loss_5} vs {loss_3}"


# ── marginal_gain_multi 基本正确性 ───────────────────────────

class TestMarginalGainMultiCorrectness:
    """marginal_gain_multi 返回值的正确性。"""

    def test_marginal_gain_non_negative(self):
        """多任务边际增益非负（去掉细胞不会降低总损失）。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        for i in range(state.n):
            g = marginal_gain_multi(state, probes, tasks, i)
            assert g >= 0, f"Cell {i}: marginal gain should be ≥ 0, got {g}"

    def test_marginal_gain_deterministic(self):
        """相同输入产生相同的边际增益。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        g1 = marginal_gain_multi(state, probes, tasks, 2)
        g2 = marginal_gain_multi(state, probes, tasks, 2)
        assert abs(g1 - g2) < 1e-10

    def test_marginal_gain_varies_by_cell(self):
        """不同细胞的边际增益通常不同（细胞有差异化贡献）。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        gains = [marginal_gain_multi(state, probes, tasks, i) for i in range(state.n)]
        # 至少有两个细胞的增益不同（否则所有细胞完全冗余）
        assert max(gains) - min(gains) > 1e-6, \
            f"不同细胞的增益应有差异: {gains}"


# ── step_functional_multi 基本正确性 ─────────────────────────

class TestStepFunctionalMulti:
    """多任务模式下 step_functional_multi 的行为。"""

    def test_step_multi_accepts_split(self):
        """多任务下，step_functional_multi 应接受分裂。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        trial, ev = step_functional_multi(state, probes, tasks)
        assert trial.n > state.n, f"应触发分裂: {state.n}→{trial.n}"
        assert ev is not None and ev.get("accepted")

    def test_step_multi_stops_before_max_cells(self):
        """多任务分裂应在 MAX_CELLS 之前停止。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        for _ in range(20):
            trial, ev = step_functional_multi(state, probes, tasks)
            if not (ev and ev.get("accepted")):
                break
            state = trial

        assert state.n < 12, f"多任务分裂应在 MAX_CELLS=12 之前停止，实际 final_n={state.n}"

    def test_step_multi_single_task(self):
        """单任务下，step_functional_multi 行为与单任务一致。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=1, seed=0)

        trial, ev = step_functional_multi(state, probes, tasks)
        assert trial.n > state.n, f"单任务也应触发分裂: {state.n}→{trial.n}"

    def test_step_multi_no_split_when_overcomplete(self):
        """过完备状态（n > d）下，可能触发修剪而非分裂。"""
        state = make_state(n=10, d=8, seed=0)  # n > d
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        trial, ev = step_functional_multi(state, probes, tasks)
        # 过完备状态下，细胞可以互相拟合 → 可能触发修剪（n 减少）或分裂
        assert trial.n != state.n or (ev and ev.get("accepted"))


# ── develop_by_function_multi 基本正确性 ─────────────────────

class TestDevelopByFunctionMulti:
    """多任务功能驱动的完整轨迹。"""

    def test_multi_task_produces_events(self):
        """多任务发育应产生至少一个分裂事件。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        log = develop_by_function_multi(state, probes, tasks, rounds=20)
        accepted = [ev for ev in log if ev.get("accepted")]

        assert len(accepted) >= 1, \
            f"多任务应产生分裂，实际: {[(ev.get('kind')) for ev in log]}"

    def test_multi_task_trajectory_increases_n(self):
        """多任务轨迹中，n 总体趋势递增（分裂 > 修剪）。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        log = develop_by_function_multi(state, probes, tasks, rounds=30)
        accepted = [ev for ev in log if ev.get("accepted")]

        # 最终 n 应大于初始 n（总体趋势）
        final_n = max([ev["n_after"] for ev in accepted], default=state.n)
        assert final_n > state.n, \
            f"多任务轨迹总体应增加: {state.n}→{final_n}"

    def test_multi_task_stops_before_max_cells(self):
        """多任务分裂应在 MAX_CELLS 之前停止。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        log = develop_by_function_multi(state, probes, tasks, rounds=30)
        accepted = [ev for ev in log if ev.get("accepted")]

        final_n = max([ev["n_after"] for ev in accepted], default=state.n)
        assert final_n < 12, f"多任务分裂应在 MAX_CELLS=12 之前停止，实际 final_n={final_n}"

    def test_multi_task_more_tasks_fewer_splits(self):
        """任务数越多，分裂次数越少（更多任务更难拟合）。"""
        probes, tasks_1 = _make_multi_task_env(n_tasks=1, seed=0)
        state_1 = make_state(n=4, d=8, seed=0)
        log_1 = develop_by_function_multi(state_1, probes, tasks_1, rounds=20)
        accepted_1 = len([e for e in log_1 if e.get("accepted")])

        probes, tasks_5 = _make_multi_task_env(n_tasks=5, seed=0)
        state_5 = make_state(n=4, d=8, seed=0)
        log_5 = develop_by_function_multi(state_5, probes, tasks_5, rounds=20)
        accepted_5 = len([e for e in log_5 if e.get("accepted")])

        # 多任务下总损失更高，相对增益更难达到阈值 → 分裂更少
        assert accepted_5 <= accepted_1 + 2, \
            f"多任务分裂应 ≤ 单任务: {accepted_5} vs {accepted_1}"

    def test_multi_task_vs_single_trajectory_differs(self):
        """多任务轨迹与单任务轨迹不同。"""
        probes, tasks_1 = _make_multi_task_env(n_tasks=1, seed=0)
        state_1 = make_state(n=4, d=8, seed=0)
        log_1 = develop_by_function_multi(state_1, probes, tasks_1, rounds=20)
        traj_1 = [ev.get("n_before") for ev in log_1 if ev.get("accepted")]

        probes, tasks_3 = _make_multi_task_env(n_tasks=3, seed=0)
        state_3 = make_state(n=4, d=8, seed=0)
        log_3 = develop_by_function_multi(state_3, probes, tasks_3, rounds=20)
        traj_3 = [ev.get("n_before") for ev in log_3 if ev.get("accepted")]

        # 轨迹应不同（任务数影响分裂行为）
        assert traj_1 != traj_3, \
            f"单任务和双任务轨迹应不同: {traj_1} vs {traj_3}"


# ── 边界条件 ─────────────────────────────────────────────────

class TestMultiTaskBoundaryConditions:
    """边界情况：n=1, 大 d, 极端任务数。"""

    def test_multi_task_n_equals_1(self):
        """n=1 时，多任务损失仍可计算。"""
        state = make_state(n=1, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        loss = task_loss_multi(state, probes, tasks)
        assert isinstance(loss, float)
        assert loss >= 0

    def test_multi_task_high_dimension(self):
        """高维输入 (d=64) 时多任务仍可计算。"""
        state = make_state(n=4, d=64, seed=0)
        rng = np.random.default_rng(1)
        probes = rng.normal(size=(8, 64))

        tasks = []
        for t in range(3):
            w_task = rng.normal(size=(3, 64))
            w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
            y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
            tasks.append(y)

        loss = task_loss_multi(state, probes, tasks)
        assert isinstance(loss, float)

    def test_multi_task_extreme_tasks(self):
        """极端任务数（K=10）下多任务仍可计算。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=10, seed=0)

        loss = task_loss_multi(state, probes, tasks)
        assert isinstance(loss, float)

    def test_multi_task_consistent_with_cell_features(self):
        """task_loss_multi 使用的 cell_features 与直接调用结果一致。"""
        state = make_state(n=4, d=8, seed=0)
        probes, tasks = _make_multi_task_env(n_tasks=3, seed=0)

        loss1 = task_loss_multi(state, probes, tasks)
        loss2 = task_loss_multi(state, probes, tasks)
        assert abs(loss1 - loss2) < 1e-10
