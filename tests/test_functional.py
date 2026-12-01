"""功能判据的不变量（`e4p`）：结构改动必须对任务有用。

这里每个断言都配一条「naive 实现必然失败」的对照，理由和 `test_structure.py`
一致：没有反例的判据等于没写判据。

核心事实：**纯复制式分裂的边际增益是数学上的 0**。两个细胞的激活列完全相同，
特征矩阵列空间不变，最小二乘最优残差不变。
"""

import unittest

import numpy as np

from src.child import develop as dv


D = 8
K = 3


def _sets(seed=7, n_train=400, n_val=800):
    rng = np.random.default_rng(seed)
    x_tr = rng.normal(size=(n_train, D))
    x_va = rng.normal(size=(n_val, D))
    return x_tr, dv.make_task(x_tr, k=K, seed=1), (x_va, dv.make_task(x_va, k=K, seed=1))


class TestMarginalGain(unittest.TestCase):
    def setUp(self):
        self.x, self.y, self.val = _sets()
        self.st = dv.make_state(n=2, d=D, seed=0, w_scale=0.3)

    def test_copy_split_gain_is_zero(self):
        """复制式分裂：新细胞的激活列与母细胞相同 → 增益必须精确为 0。"""
        t = dv.split_cell(self.st, 0)
        t.c[-1] = self.st.c[0]
        g = dv.marginal_gain(t, self.x, self.y, t.n - 1, val=self.val)
        self.assertLess(abs(g), 1e-9, f"复制细胞增益应 ≈ 0，实测 {g:.3e}")

    def test_naive_feature_duplication_also_zero(self):
        """对照：直接把特征矩阵复制一列，增益同样必须是 0（这是判据的数学基础）。"""
        z = dv.cell_features(self.st, self.x)
        _, l1 = dv.fit_readout(z, self.y)
        _, l2 = dv.fit_readout(np.hstack([z, z[:, :1]]), self.y)
        self.assertLess(abs(l2 - l1), 1e-9)

    def test_orthogonal_split_beats_copy(self):
        t = dv.split_cell(self.st, 0, probes=self.x, orthogonalize=True)
        g_orth = dv.marginal_gain(t, self.x, self.y, t.n - 1, val=self.val)
        t2 = dv.split_cell(self.st, 0)
        t2.c[-1] = self.st.c[0]
        g_copy = dv.marginal_gain(t2, self.x, self.y, t2.n - 1, val=self.val)
        self.assertGreater(g_orth, g_copy, "正交方向应当比复制更有用")

    def test_guided_split_beats_orthogonal(self):
        d = dv._guided_direction(self.st, self.x, self.y, 0)
        self.assertIsNotNone(d)
        t = dv.split_cell(self.st, 0, direction=d)
        g_grad = dv.marginal_gain(t, self.x, self.y, t.n - 1, val=self.val)
        t2 = dv.split_cell(self.st, 0, probes=self.x, orthogonalize=True)
        g_orth = dv.marginal_gain(t2, self.x, self.y, t2.n - 1, val=self.val)
        self.assertGreater(g_grad, g_orth, "梯度方向应当比盲点方向更有用")

    def test_gain_is_non_negative(self):
        """去掉一个细胞不可能让最优残差变小（列空间只会缩小）。"""
        for i in range(self.st.n):
            g = dv.marginal_gain(self.st, self.x, self.y, i, val=self.val)
            self.assertGreaterEqual(g, -1e-12)


class TestSplitDirection(unittest.TestCase):
    def setUp(self):
        self.x, self.y, _ = _sets()
        self.st = dv.make_state(n=2, d=D, seed=0, w_scale=0.3)

    def test_default_split_keeps_direction(self):
        """默认（复制式）必须保持 `e4o` 的行为：新细胞接受域与母细胞相同。"""
        t = dv.split_cell(self.st, 0)
        np.testing.assert_allclose(t.w_ref[t.n - 1], self.st.w_ref[0])

    def test_orthogonalize_changes_direction(self):
        t = dv.split_cell(self.st, 0, probes=self.x, orthogonalize=True)
        w_new, w_old = t.w_ref[t.n - 1], self.st.w_ref[0]
        cos = abs(float(w_new @ w_old) / (np.linalg.norm(w_new) * np.linalg.norm(w_old)))
        self.assertLess(cos, 0.5, f"新方向应当明显偏离母方向，cos={cos:.3f}")

    def test_guided_direction_decreases_loss(self):
        d = dv._guided_direction(self.st, self.x, self.y, 0)
        t = dv.split_cell(self.st, 0, direction=d)
        self.assertLess(dv.task_loss(t, self.x, self.y),
                        dv.task_loss(self.st, self.x, self.y))

    def test_split_does_not_mutate_parent(self):
        """`_split` 会往 `w_ref` 的新行写东西 —— 共享视图会污染父状态。"""
        before = self.st.w_ref.copy()
        dv.split_cell(self.st, 0, probes=self.x, orthogonalize=True)
        np.testing.assert_array_equal(self.st.w_ref, before, "父状态的 w_ref 被改了")
        self.assertEqual(self.st.n, 2)


class TestPrune(unittest.TestCase):
    def setUp(self):
        self.x, self.y, self.val = _sets()
        self.st = dv.make_state(n=2, d=D, seed=0, w_scale=0.3)

    def _with_duplicate(self):
        dup = dv.split_cell(self.st, 0)
        dup.c[-1] = self.st.c[0]
        dup.w_ref[2] = dup.w_ref[0]
        return dup

    def test_duplicate_cell_pruned(self):
        dup = self._with_duplicate()
        new, ev = dv.step_functional(dup, self.x, self.y, val=self.val)
        self.assertIsNotNone(ev)
        self.assertEqual(ev["kind"], "prune")
        self.assertEqual(new.n, dup.n - 1)

    def test_useful_cell_not_pruned(self):
        """没有冗余细胞时不许乱剪 —— 否则会一直剪到 MIN_CELLS。"""
        _, ev = dv.step_functional(self.st, self.x, self.y, val=self.val,
                                   rel_gain=10.0)   # 分裂门槛拉高，只留修剪分支
        if ev is not None:
            self.assertNotEqual(ev["kind"], "prune")


class TestDevelopByFunction(unittest.TestCase):
    def setUp(self):
        self.x, self.y, self.val = _sets()

    def test_trajectory_grows_then_stops(self):
        st = dv.make_state(n=1, d=D, seed=0, w_scale=0.3)
        log = dv.develop_by_function(st, self.x, self.y, rounds=20,
                                     rel_gain=0.02, guidance="grad", val=self.val)
        self.assertGreater(len(log), 2, "至少要有两次事件")
        traj = [log[0]["n_before"]]
        for ev in log:
            if ev["accepted"]:
                traj.append(ev["n_after"])
        self.assertTrue(all(a <= b for a, b in zip(traj, traj[1:])), f"轨迹不单调：{traj}")
        self.assertFalse(log[-1]["accepted"], "最后一条应当是不接受（自行停下）")
        self.assertGreater(len(traj), 3, f"应当长到不止 2 个细胞，实测 {traj}")

    def test_naive_variance_criterion_has_no_gain_notion(self):
        """对照：旧判据（激活方差）根本不看任务，所以它无法回答「有没有用」。"""
        st = dv.make_state(n=2, d=D, seed=0, w_scale=0.05)
        tau_v, tau_a = dv.calibrate_tau(st, self.x, M=10, seed=0)
        _, ev = dv.step(st, self.x, tau_v=tau_v, tau_a=tau_a)
        if ev is not None:
            self.assertNotIn("gain", ev, "旧判据不应有增益字段")

    def test_redundant_start_causes_oscillation_or_stops(self):
        st = dv.make_state(n=2, d=D, seed=0, w_scale=0.3)
        log = dv.develop_by_function(st, self.x, self.y, rounds=20,
                                     rel_gain=0.02, guidance="grad", val=self.val)
        self.assertIn(log[-1].get("stop_reason"),
                      (None, "oscillation"),
                      "初始含冗余时可能剪-补振荡，必须被检测而不是无限跑")


class TestTaskAndReadout(unittest.TestCase):
    def test_make_task_is_deterministic(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(50, D))
        np.testing.assert_array_equal(dv.make_task(x, k=K, seed=1),
                                      dv.make_task(x, k=K, seed=1))

    def test_more_cells_never_hurt_training_loss(self):
        """加细胞只会扩大列空间，训练损失必须单调不增。"""
        x, y, _ = _sets()
        st = dv.make_state(n=1, d=D, seed=0, w_scale=0.3)
        prev = dv.task_loss(st, x, y)
        for i in range(3):
            st = dv.split_cell(st, 0, probes=x, orthogonalize=True)
            cur = dv.task_loss(st, x, y)
            self.assertLessEqual(cur, prev + 1e-12)
            prev = cur

    def test_fit_readout_recovers_linear_signal(self):
        rng = np.random.default_rng(11)
        z = rng.normal(size=(200, 3))
        y = z @ np.array([1.0, -2.0, 0.5])
        v, mse = dv.fit_readout(z, y)
        np.testing.assert_allclose(v, [1.0, -2.0, 0.5], atol=1e-10)
        self.assertLess(mse, 1e-20)


if __name__ == "__main__":
    unittest.main()
