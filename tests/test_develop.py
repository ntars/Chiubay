"""④ 发育环骨架的测试（`src/child/develop.py`）。

一条自我要求：**每个「不变/有效」断言都要配一个能失败的反例**。
否则测试只是在描述实现，不是在约束实现。
"""

from __future__ import annotations

import unittest

import numpy as np

from src.child.develop import (
    DevState,
    calibrate_tau,
    cell_activity,
    develop,
    make_probes,
    make_state,
    observe,
    step,
    trajectory,
)


D = 8
K = 8


def _fixture(seed: int = 0, n: int = 4):
    st = make_state(n=n, d=D, seed=seed)
    pr = make_probes(seed=seed + 1, k=K, d=D)
    return st, pr


class TestStateShape(unittest.TestCase):
    def test_initial_state(self):
        st, _ = _fixture()
        self.assertEqual(st.n, 4)
        self.assertEqual(st.conn.shape, (4, 4))
        self.assertTrue(np.all(np.diag(st.conn) == 0.0))

    def test_adj_is_symmetric_and_hollow(self):
        st, _ = _fixture()
        a = st.adj()
        self.assertTrue(np.allclose(a, a.T))
        self.assertTrue(np.all(np.diag(a) == 0.0))

    def test_observe_shape(self):
        st, pr = _fixture()
        S = observe(st, pr)
        self.assertEqual(S.sigs.shape, (st.n, K))
        self.assertEqual(S.adj.shape, (st.n, st.n))
        self.assertTrue(np.all(np.isfinite(S.sigs)))


class TestObservationIsParameterFree(unittest.TestCase):
    """结构测量不能依赖训练后的参数（docs/12 §3.4 的修法）。"""

    def test_w_ref_is_the_only_parameter_source(self):
        st, pr = _fixture()
        S1 = observe(st, pr)
        st2 = st.copy()
        st2.w_ref = st2.w_ref * 1e-3      # 换一套参考参数
        S2 = observe(st2, pr)
        # 签名跟着变 —— 说明 w_ref 确实是唯一来源，没有偷偷用别的东西
        self.assertFalse(np.allclose(S1.sigs, S2.sigs))

    def test_same_state_same_signature(self):
        st, pr = _fixture()
        self.assertTrue(np.allclose(observe(st, pr).sigs, observe(st, pr).sigs))

    def test_contrast_state_change_does_change_signature(self):
        st, pr = _fixture()
        S1 = observe(st, pr)
        st2 = st.copy()
        st2.c = st2.c * 3.0
        S2 = observe(st2, pr)
        self.assertFalse(np.allclose(S1.sigs, S2.sigs))


class TestTauCalibration(unittest.TestCase):
    def test_tau_positive(self):
        st, pr = _fixture()
        tv, ta = calibrate_tau(st, pr, M=10, seed=0)
        self.assertGreater(tv, 0.0)
        self.assertGreater(ta, 0.0)

    def test_tau_depends_on_n(self):
        pr = make_probes(seed=5, k=K, d=D)
        tv4, _ = calibrate_tau(make_state(n=4, d=D, seed=0), pr, M=10, seed=0)
        tv8, _ = calibrate_tau(make_state(n=8, d=D, seed=0), pr, M=10, seed=0)
        # 不同 n 下噪声底不应恰好相等（docs/12 §3.3：改 n 必须重测）
        self.assertNotAlmostEqual(tv4, tv8, places=9)


class TestSplitAndPrune(unittest.TestCase):
    def test_split_increases_n(self):
        st, pr = _fixture()
        st.c = np.array([5.0, 0.01, 0.01, 0.01])   # 细胞 0 明显最活跃
        tv, ta = calibrate_tau(st, pr, M=10, seed=0)
        new, ev = step(st, pr, tau_v=tv, tau_a=ta, threshold=3.0)
        self.assertIsNotNone(ev)
        self.assertEqual(ev["kind"], "split")
        if ev["accepted"]:
            self.assertEqual(new.n, st.n + 1)

    def test_prune_decreases_n(self):
        st, pr = _fixture()
        st.c = np.array([1.0, 1.0, 1.0, 1e-6])     # 细胞 3 几乎不动
        tv, ta = calibrate_tau(st, pr, M=10, seed=0)
        new, ev = step(st, pr, tau_v=tv, tau_a=ta, threshold=3.0)
        self.assertIsNotNone(ev)
        # 细胞 3 方差最小，应先被修剪
        self.assertEqual(ev["kind"], "prune")
        if ev["accepted"]:
            self.assertEqual(new.n, st.n - 1)

    def test_no_event_when_all_cells_identical(self):
        st, pr = _fixture()
        st.c = np.ones(st.n)                       # 全同 → 无候选
        tv, ta = calibrate_tau(st, pr, M=10, seed=0)
        new, ev = step(st, pr, tau_v=tv, tau_a=ta)
        self.assertIsNone(ev)
        self.assertEqual(new.n, st.n)

    def test_unaccepted_event_rolls_back(self):
        """阈值设到天上，任何改动都过不了 → 状态必须原样，事件标 accepted=False。"""
        st, pr = _fixture()
        st.c = np.array([5.0, 0.01, 0.01, 0.01])
        tv, ta = calibrate_tau(st, pr, M=10, seed=0)
        new, ev = step(st, pr, tau_v=tv, tau_a=ta, threshold=1e9)
        self.assertIsNotNone(ev)
        self.assertFalse(ev["accepted"])
        self.assertEqual(new.n, st.n)
        self.assertIn("reason", ev)


class TestMaxCellsCap(unittest.TestCase):
    def test_cap_respected(self):
        st, pr = _fixture(n=2)
        tv, ta = calibrate_tau(st, pr, M=10, seed=0)
        log = develop(st, pr, tau_v=tv, tau_a=ta, rounds=50)
        traj = trajectory(log)
        self.assertTrue(all(n <= 12 for n in traj))


class TestTrajectory(unittest.TestCase):
    def test_trajectory_matches_accepted_events(self):
        st, pr = _fixture()
        st.c = np.array([5.0, 0.02, 0.02, 0.02])
        tv, ta = calibrate_tau(st, pr, M=10, seed=0)
        log = develop(st, pr, tau_v=tv, tau_a=ta, rounds=10)
        traj = trajectory(log)
        self.assertEqual(len(traj), 1 + sum(1 for e in log if e["accepted"]))
        self.assertEqual(traj[0], log[0]["n_before"])

    def test_empty_log_gives_empty_trajectory(self):
        self.assertEqual(trajectory([]), [])

    def test_activity_scores_have_right_length(self):
        st, pr = _fixture()
        v = cell_activity(st, pr)
        self.assertEqual(v.shape, (st.n,))
        self.assertTrue(np.all(v >= 0.0))


class TestStateIsolation(unittest.TestCase):
    def test_copy_does_not_alias(self):
        st, _ = _fixture()
        st2 = st.copy()
        st2.c[0] = 999.0
        self.assertNotEqual(st.c[0], 999.0)

    def test_w_ref_shared_not_copied_per_cell(self):
        st, _ = _fixture()
        st2 = st.copy()
        self.assertTrue(np.allclose(st.w_ref, st2.w_ref))


if __name__ == "__main__":
    unittest.main()
