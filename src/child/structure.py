"""结构距离（④ 发育环的地基）。

对应 `docs/12-结构距离定义.md`。本模块**只做距离**，不含分裂/修剪逻辑。

结构的形式定义（`docs/12` §1）：

    S = (V, A)
    V = {s_1, …, s_n}   细胞集合，s_i ∈ R^k 是细胞 i 的「响应签名」（单位化）
    A ∈ {0,1}^{n×n}     邻接矩阵（④ 之前为空图）

距离（`docs/12` §2）：

    D(S, S') = sqrt( (D_V/τ_V)² + (D_A/τ_A)² )

    D_V：多重集上的 1-Wasserstein，代价 c(i,j) = 1 − cos(s_i, s_j)
    D_A：归一化 Laplacian 特征值分布之间的分位数对齐 1D Wasserstein
    τ_V, τ_A：噪声底 = 同结构重采样两两距离的 95 分位（`docs/12` §3.3）

三条硬约束（违反任何一条，距离就退化成别的东西）：

1. **零点是「同结构重采样」**，不是「初始结构」。v2 用初始结构当零点是错的。
2. **签名必须来自非线性读出**。线性读出下结构是规范自由度（`e4f` 装置 A，
   `effect = 4.84e-04`），距离恒为 0 是定理不是 bug（`docs/12` §6）。
3. **行为输出不能当结构坐标**。行为 = 结构 × 参数，无法归因（`docs/12` §4.4）。
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

__all__ = [
    "Structure",
    "structure_distance",
    "noise_floor",
    "is_structure_changed",
    "sinkhorn_w1",
    "spectral_distance",
    "edge_quantum",
]


class Structure(NamedTuple):
    """一个结构：签名矩阵 (n, k) + 可选邻接 (n, n)。"""

    sigs: np.ndarray
    adj: np.ndarray | None = None


def _unit(sigs: np.ndarray) -> np.ndarray:
    """单位化签名。保证 §3.2 的「整体缩放不变」。"""
    s = np.asarray(sigs, dtype=float)
    if s.ndim != 2:
        raise ValueError(f"签名必须是二维 (n, k)，收到 shape={s.shape}")
    norms = np.linalg.norm(s, axis=1, keepdims=True)
    return s / np.maximum(norms, 1e-12)


def sinkhorn_w1(cost: np.ndarray, eps: float = 0.05, iters: int = 2000) -> float:
    """熵正则最优传输代价（1-Wasserstein 的可微近似）。

    纯 NumPy，无 SciPy —— 依赖白名单只有 NumPy（`DEVELOPMENT.md` §1.3）。
    均匀边缘分布（每个细胞等权）。

    ⚠️ 熵正则会让**相同集合**也得到 >0 的代价（plan 偏离对角）。所以判定路径
    默认走 `_hungarian_w1` 的精确解；本函数只在大 `n`（>32）时作退路，
    且结果不能用于「零点必须为 0」的断言。
    """
    c = np.asarray(cost, dtype=float)
    n, m = c.shape
    if n == 0 or m == 0:
        raise ValueError("代价矩阵不能有空维度")
    a = np.full(n, 1.0 / n)
    b = np.full(m, 1.0 / m)

    # 减去最小值再除以 eps，防止 exp 溢出
    k = np.exp(-(c - c.min()) / eps)
    u = np.ones(n)
    v = np.ones(m)
    for _ in range(iters):
        u = a / np.maximum(k @ v, 1e-300)
        v = b / np.maximum(k.T @ u, 1e-300)
    plan = u[:, None] * k * v[None, :]
    return float(np.sum(plan * c))


def _hungarian_w1(cost: np.ndarray) -> float:
    """精确最优传输（Kuhn–Munkres，O(n³)）。相同集合严格给 0。

    判据要求「零点必须是同结构重采样距离」而不是「正则化残差」，所以判定路径
    必须用精确解：熵正则近似会让相同集合也得到 ~1e-2 的假距离，直接污染噪声底。
    """
    c = np.asarray(cost, dtype=float)
    n, m = c.shape
    if n > m:                     # 保证 n ≤ m（转置后代价相同）
        return _hungarian_w1(c.T)

    inf = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    cost_list = c.tolist()

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost_list[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    # 除以 n 得到「平均每细胞传输代价」（均匀权重下的期望代价）。
    # 不除会让 D_V 随细胞数线性膨胀，破坏「跨 n 可比」这条硬要求（docs/12 §2）。
    return float(sum(cost_list[p[j] - 1][j - 1]
                     for j in range(1, m + 1) if p[j] != 0) / n)


def _w1(cost: np.ndarray) -> float:
    """判定路径的统一入口：小规模用精确解，大规模才退到熵正则。"""
    c = np.asarray(cost, dtype=float)
    if max(c.shape) <= 32:
        return _hungarian_w1(c)
    return sinkhorn_w1(c)


def _spectrum(adj: np.ndarray) -> np.ndarray:
    """归一化 Laplacian 的谱（升序）。对细胞重编号不变。"""
    a = np.asarray(adj, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"邻接必须是方阵 (n, n)，收到 shape={a.shape}")
    n = a.shape[0]
    if n == 0:
        return np.zeros(0)
    deg = a.sum(axis=1)
    dinv = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    lap = np.eye(n) - dinv[:, None] * a * dinv[None, :]
    return np.sort(np.linalg.eigvalsh(lap))


def _quantile_align(x: np.ndarray, q: int = 64) -> np.ndarray:
    """把不同长度的谱压到同一组分位点上，使跨 n 可比。"""
    if x.size == 0:
        return np.zeros(q)
    return np.quantile(x, np.linspace(0.0, 1.0, q))


def spectral_distance(adj_a: np.ndarray, adj_b: np.ndarray, q: int = 64) -> float:
    """两个邻接的谱距离：分位数对齐后的平均绝对差。"""
    return float(np.mean(np.abs(_quantile_align(_spectrum(adj_a), q)
                                 - _quantile_align(_spectrum(adj_b), q))))


def edge_quantum(adj: np.ndarray, q: int = 64) -> float:
    """翻转一条边造成的谱距离 —— `τ_A` 的量化下限。

    邻接是离散的：只要测量稳定，重采样下一条边都不翻转，`τ_A` 就会是 0。
    此时 `D_A/τ_A` 会爆炸。下限取「最小可能的非零结构差异」，
    这样 `D_A` 的含义从「多少个噪声单位」变成「多少条边的量级」。

    注意：翻转某条边后**谱可能完全不变**（同谱图，cospectral）。这种翻转的
    谱距离是 0，若拿它当初下限，`D_A` 会除以 0 炸掉（实测踩过：`n=4` 的一张
    6 边图，翻边后的谱距离算出来是 `2.5e-17`）。所以下限只取**非零**最小值。
    """
    a = np.asarray(adj, dtype=float)
    n = a.shape[0]
    nonzero = []
    for i in range(n):
        for j in range(i + 1, n):
            b = a.copy()
            b[i, j] = b[j, i] = 1.0 - b[i, j]
            d = spectral_distance(a, b, q=q)
            if d > 1e-9:
                nonzero.append(d)
    return float(min(nonzero)) if nonzero else 0.0


# 细胞数变化的罚项权重。Wasserstein 对「增删一个点」几乎不敏感（新点总能被
# 已有点解释），实测分裂 4→5 只得到 0.49τ，判据看不到它。加一项基数罚，
# 让「细胞数变了」这件事本身有代价（docs/12 §2.1）。
SIZE_PENALTY = 2.0


def structure_distance(S1, S2, *, tau_v: float, tau_a: float | None = None,
                       q: int = 64, eps: float | None = None,
                       size_penalty: float = SIZE_PENALTY) -> float:
    """结构距离。`S` 可以是 `Structure`，也可以是 `(sigs, adj)` 元组。

    `adj is None` 表示 ④ 尚未开始（空图）：此时 D_A 标 N/A、不参与求和，
    而不是记 0 —— 记 0 会让「没有连接」被当成「连接相同」（`docs/12` §7.2）。
    """
    s1 = S1 if isinstance(S1, Structure) else Structure(*S1)
    s2 = S2 if isinstance(S2, Structure) else Structure(*S2)

    sig1, sig2 = _unit(s1.sigs), _unit(s2.sigs)

    cos = sig1 @ sig2.T
    d_v_raw = _w1(1.0 - cos) if eps is None else sinkhorn_w1(1.0 - cos, eps=eps)

    # 基数项：Wasserstein 只比较「各自有点集」，增删细胞几乎不产生代价
    # （实测 4→5 只有 0.49τ）。没有这一项，④ 的分裂/修剪在结构距离下是隐形的。
    n1, n2 = sig1.shape[0], sig2.shape[0]
    d_v_raw += size_penalty * abs(n1 - n2) / max(n1, n2, 1)

    has_adj = s1.adj is not None and s2.adj is not None
    if not has_adj:
        return d_v_raw / max(tau_v, 1e-12)

    if tau_a is None:
        raise ValueError("结构含邻接时必须给 tau_a —— 噪声底不能默认 1.0")

    d_a_raw = spectral_distance(s1.adj, s2.adj, q=q)
    return float(np.sqrt((d_v_raw / max(tau_v, 1e-12)) ** 2
                         + (d_a_raw / max(tau_a, 1e-12)) ** 2))


def noise_floor(structs: list, *, q: float = 0.95, quantile_bins: int = 64) -> dict:
    """噪声底 = 同结构重采样两两距离的 95 分位（`docs/12` §3.3）。

    `structs` 必须是**同一个结构**的 M 次重采样（同种子结构、不同噪声/数据顺序）。
    返回 `{"tau_v": …, "tau_a": …或 None, "M": …, "pairs": …}`。
    95 分位而非 max：max 被单个坏初始化支配。
    """
    if len(structs) < 2:
        raise ValueError("至少需要 2 个重采样才能估噪声底")
    items = [s if isinstance(s, Structure) else Structure(*s) for s in structs]

    dv = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = _unit(items[i].sigs), _unit(items[j].sigs)
            dv.append(_w1(1.0 - a @ b.T))

    out = {
        "tau_v": float(np.quantile(dv, q)),
        "tau_a": None,
        "M": len(items),
        "pairs": len(dv),
        "q": q,
    }

    if all(s.adj is not None for s in items):
        da = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                da.append(spectral_distance(items[i].adj, items[j].adj, q=quantile_bins))
        out["tau_a"] = float(np.quantile(da, q))

    return out


def is_structure_changed(S1, S2, *, tau_v: float, tau_a: float | None = None,
                         k: float = 3.0, **kw) -> bool:
    """判据：`D > k × 噪声底`。k 默认 3，沿用 I3/A4 的「3 倍噪声底」。

    注意：这里的「噪声底」已归一化进 `D`（`D` 按 τ 除过），所以阈值就是 `k` 本身。
    """
    return structure_distance(S1, S2, tau_v=tau_v, tau_a=tau_a, **kw) > k
