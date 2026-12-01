"""④ 发育环骨架：分裂与修剪，判据用结构距离（`docs/12`）。

## 为什么这是个「骨架」而不是「实现」

`docs/12` §3.4 的实测结论是：**签名必须采在固定参考参数上**，否则
`η²_养育 = 0.7167` 会压倒 `η²_结构 = 0.0375`，量到的是训练出了什么参数，
不是结构长什么样。本模块严格按这条来：所有结构测量都用同一个 `w_ref`。

## 结构是什么

一个发育状态是二元组：

    c    ∈ R^n        每个细胞的「尺度」（结构参数，不随养育变）
    conn ∈ R^{n×n}    细胞间连接权重

邻接 `adj = (conn > 阈值)`。分裂/修剪改的是 `n`，也就是改结构本身。

## 判据怎么用

`docs/12` 的核心用途是**防自欺**：一次分裂或修剪之后，必须证明结构真的变了。

    D(新结构, 旧结构) > k·τ   → 记一次事件
    D(新结构, 旧结构) ≤ k·τ   → 结构没变（只是参数抖了）→ 回滚，不记事件

没有这条，「分裂了」就只是一行日志，不是事实。

## 用法

    from src.child.develop import DevState, develop, calibrate_tau

    tau_v, tau_a = calibrate_tau(state, probes, w_ref, M=20)
    log = develop(state, probes, w_ref, tau_v=tau_v, tau_a=tau_a, rounds=30)
"""

from __future__ import annotations

import numpy as np

from .structure import (
    Structure,
    edge_quantum,
    noise_floor,
    structure_distance,
)


SPLIT_VAR_RATIO = 1.5      # 细胞激活方差超过中位数的几倍就够格分裂
PRUNE_VAR_RATIO = 0.25     # 低于中位数的几倍就够格修剪
MIN_CELLS = 2
MAX_CELLS = 12


def make_state(n: int = 4, d: int = 8, *, seed: int = 0, sparsity: float = 0.5) -> "DevState":
    """造一个初始发育状态。`conn` 稀疏，避免一上来就是完全图。"""
    rng = np.random.default_rng(seed)
    c = rng.uniform(0.5, 2.0, n)             # 初始结构天然有差异，否则无候选可发育
    upper = np.triu((rng.random((n, n)) < sparsity).astype(float), 1)
    conn = upper + upper.T                    # 对称：邻接必须是无向图
    np.fill_diagonal(conn, 0.0)
    w_ref = rng.normal(size=(MAX_CELLS, d)) * 0.05
    return DevState(c=c, conn=conn, w_ref=w_ref)


class DevState:
    """发育状态。`w_ref` 是固定参考参数 —— 测量结构时只用它，不用训练后的参数。"""

    __slots__ = ("c", "conn", "w_ref")

    def __init__(self, c: np.ndarray, conn: np.ndarray, w_ref: np.ndarray):
        self.c = np.asarray(c, dtype=float).copy()
        self.conn = np.asarray(conn, dtype=float).copy()
        self.w_ref = np.asarray(w_ref, dtype=float)

    @property
    def n(self) -> int:
        return int(self.c.shape[0])

    def adj(self, threshold: float = 0.5) -> np.ndarray:
        a = (self.conn > threshold).astype(float)
        np.fill_diagonal(a, 0.0)
        return a

    def copy(self) -> "DevState":
        return DevState(self.c, self.conn, self.w_ref)

    def __repr__(self) -> str:                      # pragma: no cover
        return f"DevState(n={self.n}, edges={int(self.adj().sum())})"


def make_probes(seed: int = 0, k: int = 8, d: int = 8) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(k, d))


def observe(state: DevState, probes: np.ndarray) -> Structure:
    """在固定参考参数上采签名 —— 这是唯一允许的结构测量方式。"""
    w = state.w_ref[: state.n]
    act = np.tanh(state.c[None, :] * (probes @ w.T))      # (k, n)
    return Structure(sigs=act.T, adj=state.adj())


def calibrate_tau(state: DevState, probes: np.ndarray, *, M: int = 20,
                  seed: int = 0, sigma: float = 0.01) -> tuple[float, float]:
    """在当前 `n` 下标定噪声底。改 `n` 之后必须重测（docs/12 §3.3）。"""
    rng = np.random.default_rng(seed)
    base = observe(state, probes)
    samples = []
    for _ in range(M):
        act = base.sigs.T + sigma * rng.normal(size=base.sigs.T.shape)
        samples.append(Structure(sigs=act.T, adj=base.adj))
    floor = noise_floor(samples)
    tau_v = floor["tau_v"]
    tau_a = floor["tau_a"]
    if not tau_a or tau_a <= 1e-9:
        tau_a = edge_quantum(base.adj)
    if tau_a <= 1e-9:                          # 极端兜底：全同谱图
        tau_a = 1.0 / max(base.adj.shape[0] ** 2, 1)
    return float(tau_v), float(tau_a)


def cell_activity(state: DevState, probes: np.ndarray) -> np.ndarray:
    """每个细胞在探针上的激活方差 —— 分裂/修剪的候选打分。"""
    act = observe(state, probes).sigs          # (n, k)
    if act.shape[1] < 2:
        return np.zeros(act.shape[0])
    return act.var(axis=1)


SPLIT_SCALE = 0.9      # 新细胞继承母细胞尺度的这个比例（确定性的，便于复现）


def _split(state: DevState, i: int) -> DevState:
    """把细胞 `i` 一分二：新细胞继承一半连接。

    `SPLIT_SCALE` 的历史：初版取 0.1，理由是「尺度拉开、签名才分得开」。但那样
    新细胞的激活方差只有母细胞的百分之一，`cell_activity` 立刻把它判成最离群
    细胞，下一步**必然被修剪** —— `e4o` 实测轨迹变成 `[4,5,4,5,…]` 振荡 20 步。
    结构距离的基数项（`structure.py` 的 `SIZE_PENALTY`）已经把「细胞数变了」
    变成可见事件，不再需要靠尺度拉开去凑距离，所以改成 0.9：新细胞是活的。
    """
    n = state.n
    c = np.append(state.c, state.c[i] * SPLIT_SCALE)
    conn = np.zeros((n + 1, n + 1))
    conn[:n, :n] = state.conn
    conn[i, :n] = state.conn[i, :n] * 0.5
    conn[:n, i] = state.conn[:n, i] * 0.5
    conn[n, :n] = state.conn[i, :n] * 0.5
    conn[:n, n] = state.conn[:n, i] * 0.5
    conn[i, n] = conn[n, i] = 0.1
    np.fill_diagonal(conn, 0.0)
    return DevState(c, conn, state.w_ref)


def _prune(state: DevState, i: int) -> DevState:
    keep = [j for j in range(state.n) if j != i]
    c = state.c[keep]
    conn = state.conn[np.ix_(keep, keep)]
    return DevState(c, conn, state.w_ref)


def step(state: DevState, probes: np.ndarray, *, tau_v: float, tau_a: float,
         threshold: float = 3.0, max_cells: int = MAX_CELLS) -> tuple[DevState, dict | None]:
    """一次发育判定。返回 (新状态, 事件或 None)。

    候选 → 试改 → 用结构距离验证 → 过了才接受。不过就回滚，事件记 `None`。
    """
    act_var = cell_activity(state, probes)
    med = float(np.median(act_var)) if act_var.size else 0.0
    before = observe(state, probes)

    if act_var.size == 0 or med <= 0:
        return state, None

    # 只取偏离中位数最远的那个细胞：它最可能是该动手术的那个。
    dev = np.abs(np.log(np.maximum(act_var, 1e-12) / med))
    i = int(np.argmax(dev))
    if act_var[i] > SPLIT_VAR_RATIO * med and state.n < max_cells:
        kind = "split"
    elif act_var[i] < PRUNE_VAR_RATIO * med and state.n > MIN_CELLS:
        kind = "prune"
    else:
        return state, None
    trial = _split(state, i) if kind == "split" else _prune(state, i)
    after = observe(trial, probes)
    d = structure_distance(before, after, tau_v=tau_v, tau_a=tau_a)
    if d is None:
        return state, None

    if d > threshold:
        return trial, {"kind": kind, "cell": i, "d": float(d),
                       "n_before": state.n, "n_after": trial.n,
                       "accepted": True}
    return state, {"kind": kind, "cell": i, "d": float(d),
                   "n_before": state.n, "n_after": state.n,
                   "accepted": False, "reason": "D ≤ threshold，结构未变"}


def develop(state: DevState, probes: np.ndarray, *, tau_v: float, tau_a: float,
            rounds: int = 30, threshold: float = 3.0) -> list[dict]:
    """跑 `rounds` 次判定，返回事件日志（含被回滚的尝试）。"""
    log: list[dict] = []
    for r in range(rounds):
        state, ev = step(state, probes, tau_v=tau_v, tau_a=tau_a,
                         threshold=threshold)
        if ev is None:
            break
        ev["round"] = r
        log.append(ev)
    return log


def trajectory(log: list[dict]) -> list[int]:
    """从事件日志还原细胞数轨迹 —— 只统计被接受的事件。"""
    if not log:
        return []
    n = log[0]["n_before"]
    out = [n]
    for ev in log:
        if ev["accepted"]:
            n = ev["n_after"]
            out.append(n)
    return out
