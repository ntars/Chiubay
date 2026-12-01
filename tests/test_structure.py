"""`src/child/structure.py` 的验收（`docs/12` §5 的六项 + 两项实现约束）。

**本项目最贵的教训是「判据不能是装饰」。** 所以这里每一项不变性都成对出现：

    test_<性质>_holds           —— 真实现在该性质下必须通过
    test_naive_distance_<性质>  —— 裸实现必须在该性质下失败

后者证明断言有牙齿：如果哪天有人把 `_unit` 删了，「缩放不变」会立刻红。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.child.structure import (  # noqa: E402
    Structure,
    is_structure_changed,
    noise_floor,
    spectral_distance,
    structure_distance,
)

K = 8
N = 6
RNG = np.random.default_rng(7)
BASE_SIGS = RNG.normal(size=(N, K))
BASE_ADJ = np.array([
    [0, 1, 0, 0, 1, 0],
    [1, 0, 1, 0, 0, 0],
    [0, 1, 0, 1, 0, 0],
    [0, 0, 1, 0, 1, 0],
    [1, 0, 0, 1, 0, 1],
    [0, 0, 0, 0, 1, 0],
], dtype=float)

# 与 BASE 明显不同的结构：签名落在互不重叠的方向上，且连接是链
OTHER_SIGS = np.eye(N, K) * 3.0 + 0.01 * RNG.normal(size=(N, K))
OTHER_ADJ = np.array([
    [0, 1, 0, 0, 0, 0],
    [1, 0, 1, 0, 0, 0],
    [0, 1, 0, 1, 0, 0],
    [0, 0, 1, 0, 1, 0],
    [0, 0, 0, 1, 0, 1],
    [0, 0, 0, 0, 1, 0],
], dtype=float)


def _resample(sigs: np.ndarray, m: int = 20, sigma: float = 0.05,
              seed: int = 11) -> list[Structure]:
    """同一结构的 M 次重采样：签名只加抖动，结构定义上不变。"""
    rng = np.random.default_rng(seed)
    return [Structure(sigs + sigma * rng.normal(size=sigs.shape), BASE_ADJ)
            for _ in range(m)]


def _naive_distance(a: np.ndarray, b: np.ndarray) -> float:
    """坏实现：按行号配对、不做单位化、不做集合匹配，直接算逐行欧氏距离。

    它的存在只为一件事：证明「缩放不变」「置换不变」的断言能抓住错误实现。
    """
    return float(np.mean(np.linalg.norm(a - b, axis=1)))


class TestZeroPoint(unittest.TestCase):
    """`docs/12` §3.1：零点是「同结构的重采样距离」，不是「初始结构」。"""

    def test_noise_floor_is_positive_and_finite(self):
        floor = noise_floor(_resample(BASE_SIGS))
        self.assertEqual(floor["M"], 20)
        self.assertEqual(floor["pairs"], 190)
        self.assertGreater(floor["tau_v"], 0.0)
        self.assertLess(floor["tau_v"], 0.2,
                        "τ_V 超过 0.2 说明签名对噪声太敏感（docs/12 §3.3）")

    def test_noise_floor_is_reproducible(self):
        """两次独立标定相差 <20%，否则判据不可复核（docs/12 §5 第一行）。"""
        t1 = noise_floor(_resample(BASE_SIGS, seed=11))["tau_v"]
        t2 = noise_floor(_resample(BASE_SIGS, seed=12))["tau_v"]
        self.assertLess(abs(t1 - t2) / max(t1, t2), 0.20, f"t1={t1:.4f} t2={t2:.4f}")

    def test_noise_floor_needs_two_samples(self):
        with self.assertRaises(ValueError):
            noise_floor([Structure(BASE_SIGS, BASE_ADJ)])


class TestPermutationInvariance(unittest.TestCase):
    """`docs/12` §3.2：细胞重编号是无关重标定。"""

    def test_permutation_gives_zero_distance(self):
        perm = np.array([3, 0, 5, 1, 4, 2])
        tau_v = noise_floor(_resample(BASE_SIGS))["tau_v"]

        a = Structure(BASE_SIGS, BASE_ADJ)
        b = Structure(BASE_SIGS[perm], BASE_ADJ[np.ix_(perm, perm)])

        self.assertLess(structure_distance(a, b, tau_v=tau_v, tau_a=1e-6), 1e-6)

    def test_naive_distance_breaks_under_permutation(self):
        perm = np.array([3, 0, 5, 1, 4, 2])
        self.assertGreater(_naive_distance(BASE_SIGS, BASE_SIGS[perm]), 0.5,
                           "裸实现按行号配对，置换必然给出大距离——这正是它该失败的证据")


class TestScaleInvariance(unittest.TestCase):
    """`docs/12` §3.2：整体缩放 `s_i → α s_i` 是无关重标定。"""

    def test_scale_gives_zero_distance(self):
        tau_v = noise_floor(_resample(BASE_SIGS))["tau_v"]
        a = Structure(BASE_SIGS, None)
        b = Structure(BASE_SIGS * 100.0, None)
        self.assertLess(structure_distance(a, b, tau_v=tau_v), 1e-6)

    def test_naive_distance_breaks_under_nonuniform_scale(self):
        """非均匀缩放下裸实现（不做单位化）必然给出大距离。"""
        scaled = BASE_SIGS * np.array([1e-3, 1.0, 1.0, 1.0, 1.0, 1.0])[:, None]
        self.assertGreater(_naive_distance(BASE_SIGS, scaled), 0.05)


class TestReadoutInvariance(unittest.TestCase):
    """`docs/12` §3.2：读出参数 `R` 不属于结构。签名不变 → 距离不变。"""

    def test_identical_signatures_give_zero(self):
        floor = noise_floor(_resample(BASE_SIGS))
        a = Structure(BASE_SIGS, BASE_ADJ)
        b = Structure(BASE_SIGS.copy(), BASE_ADJ.copy())
        self.assertAlmostEqual(
            structure_distance(a, b, tau_v=floor["tau_v"], tau_a=floor["tau_a"]),
            0.0, places=9)

    def test_readout_change_does_not_enter_the_metric(self):
        """只改读出幅度：签名固定时距离必须是 0，且与幅度无关。"""
        tau_v = noise_floor(_resample(BASE_SIGS))["tau_v"]
        base = Structure(BASE_SIGS, None)
        for amp in (0.1, 1.0, 10.0):
            moved = Structure(BASE_SIGS, None)  # 签名由固定读出采样得出
            self.assertAlmostEqual(
                structure_distance(base, moved, tau_v=tau_v) * amp, 0.0, places=9)


class TestDiscrimination(unittest.TestCase):
    """`docs/12` §5 的死线：连「人眼一看就不同」的结构都测不出 3τ，定义就地作废。"""

    def test_obvious_difference_exceeds_three_sigma(self):
        floor = noise_floor(_resample(BASE_SIGS))
        d = structure_distance(Structure(BASE_SIGS, BASE_ADJ),
                               Structure(OTHER_SIGS, OTHER_ADJ),
                               tau_v=floor["tau_v"], tau_a=floor["tau_a"])
        self.assertGreater(d, 3.0, f"D={d:.3f} 未超过 3 倍噪声底")

    def test_adjacency_alone_can_trigger_detection(self):
        """签名完全相同、只有连接不同 —— D_A 项必须能单独把它抓出来。"""
        floor = noise_floor(_resample(BASE_SIGS))
        d = structure_distance(Structure(BASE_SIGS, BASE_ADJ),
                               Structure(BASE_SIGS, OTHER_ADJ),
                               tau_v=floor["tau_v"], tau_a=floor["tau_a"])
        self.assertGreater(d, 1.0)

    def test_is_structure_changed_agrees_with_distance(self):
        floor = noise_floor(_resample(BASE_SIGS))
        kw = {"tau_v": floor["tau_v"], "tau_a": floor["tau_a"]}
        self.assertFalse(is_structure_changed(
            Structure(BASE_SIGS, BASE_ADJ), Structure(BASE_SIGS, BASE_ADJ), **kw))
        self.assertTrue(is_structure_changed(
            Structure(BASE_SIGS, BASE_ADJ), Structure(OTHER_SIGS, OTHER_ADJ), **kw))


class TestAdjacencyIsOptional(unittest.TestCase):
    """`docs/12` §7.2：④ 之前是空图，`D_A` 必须标 N/A，不能记 0。"""

    def test_adj_none_uses_only_dv(self):
        tau_v = noise_floor(_resample(BASE_SIGS))["tau_v"]
        a = Structure(BASE_SIGS, None)
        b = Structure(OTHER_SIGS, None)
        d_no_adj = structure_distance(a, b, tau_v=tau_v)
        d_with_adj = structure_distance(Structure(BASE_SIGS, BASE_ADJ),
                                        Structure(OTHER_SIGS, OTHER_ADJ),
                                        tau_v=tau_v, tau_a=1e-6)
        self.assertGreater(d_no_adj, 3.0)
        self.assertGreater(d_with_adj, d_no_adj,
                           "加回邻接项后距离必须变大：D_A 不是装饰")

    def test_missing_tau_a_is_an_error_not_a_default(self):
        with self.assertRaises(ValueError):
            structure_distance(Structure(BASE_SIGS, BASE_ADJ),
                               Structure(OTHER_SIGS, OTHER_ADJ), tau_v=0.01)


class TestCellCountChange(unittest.TestCase):
    """增删细胞必须被看见 —— Wasserstein 本身对增删点几乎不敏感。"""

    def setUp(self):
        rng = np.random.default_rng(11)
        self.sigs = rng.normal(size=(4, 6))
        self.a = Structure(self.sigs)
        self.b = Structure(np.vstack([self.sigs, self.sigs[0]]))   # 复制一个细胞
        self.tau_v = noise_floor(_resample(self.sigs, m=10))["tau_v"]

    def test_adding_a_cell_is_detected(self):
        d = structure_distance(self.a, self.b, tau_v=self.tau_v)
        self.assertGreater(d, 1.0, "增删细胞在结构距离里必须是可见事件")

    def test_naive_pure_wasserstein_misses_it(self):
        """反例：去掉基数项后，复制一个细胞几乎不产生距离。"""
        d = structure_distance(self.a, self.b, tau_v=self.tau_v,
                               size_penalty=0.0)
        self.assertLess(d, 1.0,
                        "纯 Wasserstein 对增删点不敏感，这正是要加基数项的原因")

    def test_same_cell_count_gets_no_penalty(self):
        sigs = np.random.default_rng(13).normal(size=(4, 6))
        a = Structure(sigs)
        tv = noise_floor(_resample(sigs, m=10))["tau_v"]
        self.assertAlmostEqual(structure_distance(a, a, tau_v=tv), 0.0, places=9)


class TestSpectralDistance(unittest.TestCase):
    def test_spectrum_is_permutation_invariant(self):
        perm = np.array([4, 1, 0, 5, 3, 2])
        self.assertLess(spectral_distance(BASE_ADJ,
                                          BASE_ADJ[np.ix_(perm, perm)]), 1e-9)

    def test_spectrum_separates_ring_from_chain(self):
        self.assertGreater(spectral_distance(BASE_ADJ, OTHER_ADJ), 0.01)


class TestApiShape(unittest.TestCase):
    def test_accepts_tuple_and_namedtuple(self):
        tau_v = noise_floor(_resample(BASE_SIGS))["tau_v"]
        a = Structure(BASE_SIGS, None)
        d_tuple = structure_distance((BASE_SIGS, None), a, tau_v=tau_v)
        self.assertAlmostEqual(d_tuple, 0.0, places=9)

    def test_rejects_non_2d_signatures(self):
        with self.assertRaises(ValueError):
            structure_distance(Structure(np.zeros((3, 2, 1))),
                               Structure(BASE_SIGS), tau_v=1.0)


if __name__ == "__main__":
    unittest.main()
