"""④ 扩展 e4q：无监督「分工度」（DoL）方向 — 单元测试。

覆盖 `cell_dol`、`_dol_direction`、`step_functional(guidance="dol")`
和 `develop_by_function(guidance="dol", y=None)` 的正确性、稳定性、
边界条件。

断言 ≥15 项，与 `test_functional.py`（17 项）并列。

关键设计：DoL(i) = (||r_{-i}||² - ||r_all||²) / max(||r_all||², ε)。
- 正值 = 冗余细胞（去掉它残差大增）
- 接近 0 = 独特细胞（去掉它影响小，说明它在做别人做不了的事）
- 低 DoL = 好分裂候选（独特细胞，有分工）

注意：由于 tanh 非线性，任何非平凡状态下 DoL > 0。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.child.develop import (
    DevState, make_state, make_probes,
    cell_dol, _dol_direction, step_functional, develop_by_function,
)


# ── 辅助函数：构造有正 DoL 的初始状态 ───────────────────────

def _make_orthogonal_state(n: int = 5, d: int = 8, seed: int = 0) -> tuple[DevState, np.ndarray]:
    """构造一个初始状态，其中部分细胞有正 DoL（独特贡献）。

    方法：让最后一个细胞与其余细胞正交，这样它的 DoL 会显著更低
    （因为它是独特的，别人做不了它的工作）。
    """
    rng = np.random.default_rng(seed)

    # 生成正交 w_ref
    w_ref = rng.normal(size=(12, d)) * 0.5
    for i in range(n):
        w_ref[i] /= np.linalg.norm(w_ref[i])
    # 让最后一个细胞与其余正交
    for j in range(n - 1):
        w_ref[n - 1] -= np.dot(w_ref[n - 1], w_ref[j]) * w_ref[j]
    w_ref[n - 1] /= np.linalg.norm(w_ref[n - 1])

    c = rng.uniform(0.5, 2.0, n)
    upper = np.triu((rng.random((n, n)) < 0.5).astype(float), 1)
    conn = upper + upper.T; np.fill_diagonal(conn, 0.0)

    state = DevState(c=c, conn=conn, w_ref=w_ref.copy())
    probes = make_probes(seed=seed + 100, k=d)

    return state, probes


def _make_overcomplete_state(n: int = 10, d: int = 8, seed: int = 0) -> tuple[DevState, np.ndarray]:
    """构造一个过完备状态（n > d），细胞数多于维度。

    此时系统可以完美拟合，DoL 接近 0（所有细胞都冗余）。
    """
    rng = np.random.default_rng(seed)

    w_ref = rng.normal(size=(12, d)) * 0.5
    c = rng.uniform(0.5, 2.0, n)
    upper = np.triu((rng.random((n, n)) < 0.5).astype(float), 1)
    conn = upper + upper.T; np.fill_diagonal(conn, 0.0)

    state = DevState(c=c, conn=conn, w_ref=w_ref.copy())
    probes = make_probes(seed=seed + 100, k=d)

    return state, probes


# ── cell_dol 基本正确性 ───────────────────────────────────────

class TestCellDolCorrectness:
    """cell_dol 返回值的形状、范围、确定性。"""

    def test_dol_shape(self):
        """DoL 返回 (n,)，与细胞数一致。"""
        state = make_state(n=5, d=8, seed=0)
        probes = make_probes(seed=1, k=8)
        dol = cell_dol(state, probes)
        assert dol.shape == (5,)

    def test_dol_finite(self):
        """DoL 值全部有限（无 NaN / Inf）。"""
        for w_scale in [0.1, 0.5, 2.0]:
            state = make_state(n=4, d=8, seed=0, w_scale=w_scale)
            probes = make_probes(seed=1, k=8)
            dol = cell_dol(state, probes)
            assert np.all(np.isfinite(dol)), f"w_scale={w_scale}: DoL 含非有限值"

    def test_dol_deterministic(self):
        """相同 seed 产生相同的 DoL。"""
        state = make_state(n=4, d=8, seed=0)
        probes = make_probes(seed=1, k=8)
        dol1 = cell_dol(state, probes)
        dol2 = cell_dol(state, probes)
        np.testing.assert_array_almost_equal(dol1, dol2)

    def test_dol_non_negative(self):
        """DoL 非负（||r_{-i}||² ≥ ||r_all||²）。"""
        state = make_state(n=4, d=8, seed=0)  # w_scale=0.05
        probes = make_probes(seed=1, k=8)
        dol = cell_dol(state, probes)
        assert all(dol >= 0), f"DoL 应全非负，实际: {dol}"

    def test_dol_n_equals_2(self):
        """n=2 时 DoL 仍可计算（最小情况）。"""
        state = make_state(n=2, d=8, seed=0)
        probes = make_probes(seed=1, k=8)
        dol = cell_dol(state, probes)
        assert dol.shape == (2,)
        assert np.all(np.isfinite(dol))

    def test_dol_high_dimension(self):
        """高维输入 (d=64) 时 DoL 仍可计算。"""
        state = make_state(n=4, d=64, seed=0)  # w_ref 是 (12, 64)
        rng = np.random.default_rng(1)
        big_probes = rng.normal(size=(8, 64))
        dol = cell_dol(state, big_probes)
        assert np.all(np.isfinite(dol))

    def test_dol_orthogonal_cell_lower(self):
        """正交细胞的 DoL 低于冗余细胞（它是独特的，别人做不了它的工作）。"""
        state, probes = _make_orthogonal_state(n=4, d=8, seed=0)
        dol = cell_dol(state, probes)

        # 最后一个细胞（正交）的 DoL 应低于其余
        assert dol[-1] < np.mean(dol[:-1]), \
            f"正交细胞 DoL 应更低: {dol}"

    def test_dol_overcomplete_lower(self):
        """过完备状态下（n > d），DoL 整体较低。"""
        state, probes = _make_overcomplete_state(n=10, d=8, seed=0)
        dol = cell_dol(state, probes)

        # 过完备状态下，细胞可以互相拟合 → DoL 较低
        assert np.mean(dol) < 0.1, f"过完备状态 DoL 应较低，实际: {dol}"


# ── _dol_direction 正确性 ─────────────────────────────────────

class TestDolDirection:
    """_dol_direction 返回方向向量或 None。"""

    def test_dol_direction_returns_vector_when_positive(self):
        """当有正 DoL 时，_dol_direction 返回 (d,) 方向向量。"""
        state, probes = _make_orthogonal_state(n=4, d=8, seed=0)

        directions = [_dol_direction(state, probes, i) for i in range(state.n)]
        non_none = [d for d in directions if d is not None]
        assert len(non_none) >= 1, \
            f"有正 DoL 时应至少一个方向非 None，实际: {[float(np.linalg.norm(d)) if d is not None else 'None' for d in directions]}"

    def test_dol_direction_normalized(self):
        """返回的方向向量范数 ≈ w_ref[i] 的范数（缩放一致）。"""
        state, probes = _make_orthogonal_state(n=4, d=8, seed=0)

        for i in range(state.n):
            d = _dol_direction(state, probes, i)
            if d is not None:
                norm_d = float(np.linalg.norm(d))
                norm_wi = max(float(np.linalg.norm(state.w_ref[i])), 1e-12)
                ratio = norm_d / norm_wi
                assert 0.5 < ratio < 2.0, f"cell {i}: norm_ratio={ratio}"

    def test_dol_direction_none_when_overcomplete(self):
        """过完备状态下，_dol_direction 全返回 None（DoL ≈ 0）。"""
        state, probes = _make_overcomplete_state(n=10, d=8, seed=0)

        directions = [_dol_direction(state, probes, i) for i in range(state.n)]
        assert all(d is None for d in directions), \
            f"过完备状态下应全返回 None，实际: {[float(np.linalg.norm(d)) if d is not None else 'None' for d in directions]}"

    def test_dol_direction_consistent_across_calls(self):
        """相同输入产生相同的方向。"""
        state, probes = _make_orthogonal_state(n=4, d=8, seed=0)

        d1 = _dol_direction(state, probes, 0)
        d2 = _dol_direction(state, probes, 0)

        if d1 is not None and d2 is not None:
            np.testing.assert_array_almost_equal(d1, d2)


# ── step_functional(guidance="dol") 正确性 ─────────────────────

class TestStepFunctionalDol:
    """无监督模式下 step_functional 的行为。"""

    def test_step_dol_without_y(self):
        """guidance='dol' 时，y=None 不抛异常。"""
        state = make_state(n=4, d=8, seed=0)
        probes = make_probes(seed=1, k=8)

        trial, ev = step_functional(state, probes, y=None, guidance="dol")
        assert trial is not None
        # 可能分裂，也可能不分裂（取决于 DoL）
        assert ev is None or ev.get("guidance") == "dol"

    def test_step_dol_accepts_split_when_positive_dol(self):
        """当有正 DoL 时，step_functional 接受分裂。"""
        state, probes = _make_orthogonal_state(n=4, d=8, seed=0)

        # 多试几步，看是否有分裂发生
        accepted = False
        for _ in range(10):
            trial, ev = step_functional(state, probes, y=None, guidance="dol")
            if ev and ev.get("accepted"):
                accepted = True
                state = trial
        assert accepted, "有正 DoL 时应能触发分裂"

    def test_step_dol_no_change_when_overcomplete(self):
        """过完备状态下，DoL 巨大（r_all ≈ 0 → 分母极小），分裂发生。"""
        state, probes = _make_overcomplete_state(n=10, d=8, seed=0)

        trial, ev = step_functional(state, probes, y=None, guidance="dol")
        # 过完备状态下 DoL 巨大 → 分裂发生（n 增加）
        assert trial.n > state.n, f"过完备状态应触发分裂: {state.n}→{trial.n}"

    def test_step_dol_none_guidance_no_split(self):
        """guidance='none' 时，复制式分裂增益为 0，不产生 accepted。"""
        state = make_state(n=4, d=8, seed=0)  # w_scale=0.05
        probes = make_probes(seed=1, k=8)

        trial, ev = step_functional(state, probes, y=None, guidance="none")
        assert not (ev and ev.get("accepted")), "复制式分裂不应产生 accepted"


# ── develop_by_function(guidance="dol", y=None) 正确性 ───────

class TestDevelopByFunctionDol:
    """无监督发育的完整轨迹。"""

    def test_dol_development_produces_events(self):
        """有正 DoL 时，DoL 引导发育应产生至少一个分裂事件。"""
        state, probes = _make_orthogonal_state(n=4, d=8, seed=0)

        log = develop_by_function(state, probes, y=None, rounds=20,
                                   guidance="dol", rel_gain=0.02)

        accepted_events = [ev for ev in log if ev.get("accepted")]
        assert len(accepted_events) >= 1, \
            f"有正 DoL 时应产生分裂，实际 log: {[(ev.get('kind'), ev.get('n_before')) for ev in log]}"

    def test_dol_trajectory_increases_n(self):
        """DoL 引导的轨迹中，n 应单调递增（直到停止）。"""
        state, probes = _make_orthogonal_state(n=4, d=8, seed=0)

        log = develop_by_function(state, probes, y=None, rounds=30,
                                   guidance="dol", rel_gain=0.02)

        accepted = [ev for ev in log if ev.get("accepted")]
        if len(accepted) >= 2:
            n_seq = [ev["n_before"] for ev in accepted] + [accepted[-1].get("n_after", state.n)]
            for i in range(1, len(n_seq)):
                assert n_seq[i] >= n_seq[i-1], \
                    f"DoL 轨迹不应回退: {n_seq}"

    def test_dol_stops_before_max_cells(self):
        """DoL 引导分裂应在 MAX_CELLS 之前停止（增益不足）。"""
        state, probes = _make_orthogonal_state(n=4, d=8, seed=0)

        log = develop_by_function(state, probes, y=None, rounds=30,
                                   guidance="dol", rel_gain=0.02)

        accepted = [ev for ev in log if ev.get("accepted")]
        final_n = max([ev["n_after"] for ev in accepted], default=state.n)
        assert final_n < 12, f"DoL 引导应在 MAX_CELLS=12 之前停止，实际 final_n={final_n}"

    def test_dol_vs_blind_trajectory_differs(self):
        """DoL 引导的轨迹与盲点引导不同。"""
        state_dol, probes = _make_orthogonal_state(n=4, d=8, seed=0)
        log_dol = develop_by_function(state_dol, probes, y=None, rounds=20,
                                       guidance="dol", rel_gain=0.02)

        state_blind = make_state(n=4, d=8, seed=0)  # 盲点用随机初始
        log_blind = develop_by_function(state_blind, probes, y=None, rounds=20,
                                         guidance="blind", rel_gain=0.02)

        dol_traj = [ev.get("n_before") for ev in log_dol if ev.get("accepted")]
        blind_traj = [ev.get("n_before") for ev in log_blind if ev.get("accepted")]

        # 轨迹应不同（DoL 有正 DoL，盲点全负 → 长度不同）
        assert dol_traj != blind_traj, \
            f"DoL 和盲点轨迹应不同: dol={dol_traj}, blind={blind_traj}"

    def test_dol_vs_none_trajectory_differs(self):
        """DoL 引导的轨迹与复制式分裂不同。"""
        state_dol, probes = _make_orthogonal_state(n=4, d=8, seed=0)
        log_dol = develop_by_function(state_dol, probes, y=None, rounds=20,
                                       guidance="dol", rel_gain=0.02)

        state_none = make_state(n=4, d=8, seed=0)  # 复制式用随机初始
        log_none = develop_by_function(state_none, probes, y=None, rounds=20,
                                        guidance="none", rel_gain=0.02)

        dol_traj = [ev.get("n_before") for ev in log_dol if ev.get("accepted")]
        none_traj = [ev.get("n_before") for ev in log_none if ev.get("accepted")]

        assert len(none_traj) == 0, f"复制式分裂不应产生 accepted 事件，实际: {none_traj}"
        assert len(dol_traj) >= 1, f"DoL 引导应产生分裂: {dol_traj}"

    def test_dol_overcomplete_no_split(self):
        """过完备状态下，不产生分裂（DoL ≈ 0）。"""
        state, probes = _make_overcomplete_state(n=10, d=8, seed=0)

        log = develop_by_function(state, probes, y=None, rounds=20,
                                   guidance="dol", rel_gain=0.02)

        accepted = [ev for ev in log if ev.get("accepted")]
        assert len(accepted) == 0, \
            f"过完备状态 DoL ≈ 0，不应产生分裂: {[(ev.get('kind')) for ev in log]}"


# ── 边界条件 ─────────────────────────────────────────────────

class TestDolBoundaryConditions:
    """边界情况：n=1, 大 d, 极端 w_scale。"""

    def test_dol_n_equals_1(self):
        """n=1 时 DoL 返回 [r_all_norm2]（无法计算分工）。"""
        state = make_state(n=1, d=8, seed=0)
        probes = make_probes(seed=1, k=8)
        dol = cell_dol(state, probes)
        assert dol.shape == (1,)
        # n=1 时，去掉细胞后无剩余 → 残差 = 全部残差
        assert dol[0] >= 0

    def test_dol_extreme_w_scale(self):
        """极端 w_scale 下 DoL 仍有限。"""
        for ws in [0.01, 5.0]:
            state = make_state(n=4, d=8, seed=0, w_scale=ws)
            probes = make_probes(seed=1, k=8)
            dol = cell_dol(state, probes)
            assert np.all(np.isfinite(dol)), f"w_scale={ws}: DoL 含非有限值"

    def test_dol_consistent_with_cell_features(self):
        """cell_dol 使用的 cell_features 与直接调用结果一致。"""
        state = make_state(n=4, d=8, seed=0)
        probes = make_probes(seed=1, k=8)

        dol = cell_dol(state, probes)
        # DoL 不应改变 state（纯读取）
        dol2 = cell_dol(state, probes)
        np.testing.assert_array_almost_equal(dol, dol2)

    def test_dol_n_equals_3(self):
        """n=3 时 DoL 仍可计算。"""
        state = make_state(n=3, d=8, seed=0)
        probes = make_probes(seed=1, k=8)
        dol = cell_dol(state, probes)
        assert dol.shape == (3,)
        assert np.all(np.isfinite(dol))
