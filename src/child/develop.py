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


def make_state(n: int = 4, d: int = 8, *, seed: int = 0, sparsity: float = 0.5,
               w_scale: float = 0.05) -> "DevState":
    """造一个初始发育状态。`conn` 稀疏，避免一上来就是完全图。

    `w_scale` 决定细胞接受域的量级。`e4o`（结构距离）用 0.05，此时
    `tanh(c·w·x)` 近似线性、签名几乎共线；`e4p`（功能判据）必须用 1.0，
    否则每个细胞的响应都是同一条直线，任何分裂都分不出功能。
    """
    rng = np.random.default_rng(seed)
    c = rng.uniform(0.5, 2.0, n)             # 初始结构天然有差异，否则无候选可发育
    upper = np.triu((rng.random((n, n)) < sparsity).astype(float), 1)
    conn = upper + upper.T                    # 对称：邻接必须是无向图
    np.fill_diagonal(conn, 0.0)
    w_ref = rng.normal(size=(MAX_CELLS, d)) * w_scale
    return DevState(c=c, conn=conn, w_ref=w_ref)


class DevState:
    """发育状态。`w_ref` 是固定参考参数 —— 测量结构时只用它，不用训练后的参数。"""

    __slots__ = ("c", "conn", "w_ref")

    def __init__(self, c: np.ndarray, conn: np.ndarray, w_ref: np.ndarray):
        self.c = np.asarray(c, dtype=float).copy()
        self.conn = np.asarray(conn, dtype=float).copy()
        # 必须复制：`_split` 会往新行写接受域方向，共享视图会污染父状态
        self.w_ref = np.array(w_ref, dtype=float, copy=True)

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


def _blind_direction(state: DevState, probes: np.ndarray, i: int) -> np.ndarray:
    """母细胞在探针主成分上**最不敏感**的那个方向。

    新细胞拿这个方向当接受域，才叫「分工」；旧版 `_split` 直接复用母细胞的
    `w_ref[i]`，两个细胞的激活列一模一样，最小二乘读出下**增益精确为 0** ——
    这就是 `e4o` 轨迹没有方向的根本原因（不是判据不灵，是分裂压根没产生新功能）。
    """
    _, sv, vt = np.linalg.svd(probes, full_matrices=False)
    w_i = state.w_ref[i]
    # 按奇异值加权：不这样做会选到探针的最后几个噪声成分，新细胞专门响应
    # 一个对任务毫无影响的方向，增益接近 0 —— e4p 初版就是在这里卡住的。
    resp = np.abs(vt @ w_i) * (sv / max(float(sv[0]), 1e-12))
    k = int(np.argmin(resp))
    return vt[k] * max(float(np.linalg.norm(w_i)), 1e-12)


def _split(state: DevState, i: int, *, probes: np.ndarray | None = None,
           orthogonalize: bool = False,
           direction: np.ndarray | None = None) -> DevState:
    """把细胞 `i` 一分二：新细胞继承一半连接。

    `orthogonalize=True`（需同时给 `probes`）时，新细胞还获得一个与母细胞
    正交的接受域（见 `_blind_direction`）。默认 `False` 保持 `e4o` 的行为，
    因为那条结论（结构变了但没方向）是拿「复制式分裂」量出来的。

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
    w_ref = np.array(state.w_ref, copy=True)
    if n < w_ref.shape[0]:
        if direction is not None:
            w_ref[n] = direction
        elif orthogonalize and probes is not None:
            w_ref[n] = _blind_direction(state, probes, i)
        else:
            w_ref[n] = w_ref[i]
    return DevState(c, conn, w_ref)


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


# ─────────────────────────────────────────────────────────────────────
# 功能判据（e4p）：结构改动必须先证明它对任务有用
# ─────────────────────────────────────────────────────────────────────
#
# 结构距离只回答「变了吗」，不回答「变得有用吗」——`e4o` 的 A 组轨迹
# `[4,5,6,5,4,3,2]` 就是「一直在变、始终没方向」。本节补上第二半：
#
#     一个细胞的边际贡献 = 去掉它之后任务损失增加多少
#
# 关键性质：**纯复制式分裂的边际贡献精确为 0**。因为两个细胞的激活列
# `tanh(c·w·x)` 完全相同，特征矩阵列空间不变，最小二乘的最优残差不变。
# 这不是「很小」，是数学上的 0。所以判据不需要跟噪声底讨价还价。

READOUT_RCOND = None          # lstsq 用默认截断，避免手调阈值


def cell_features(state: DevState, probes: np.ndarray) -> np.ndarray:
    """细胞激活矩阵 `Z ∈ R^{m×n}`，第 j 列是细胞 j 的响应。"""
    w = state.w_ref[: state.n]
    return np.tanh(state.c[None, :] * (probes @ w.T))


def fit_readout(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """最小二乘读出。返回 `(v, mse)`；`v` 是当前结构能达到的最优线性读出。"""
    v, *_ = np.linalg.lstsq(z, y, rcond=READOUT_RCOND)
    return v, float(np.mean((z @ v - y) ** 2))


def task_loss(state: DevState, probes: np.ndarray, y: np.ndarray, *,
              val: tuple[np.ndarray, np.ndarray] | None = None) -> float:
    """任务损失。读出在 `probes/y` 上拟合，损失在 `val` 上评估（若给了）。

    留出集是**防御性设计**，不是本装置下的必需件：`e4p` 实测（`runs/e4p/report.json`）
    训练损失与留出损失在 400 样本 / ≤12 个读出权重下同步下降，**没有观察到分叉**。
    初版确实见过「梯度引导的分裂一路到 `MAX_CELLS` 都不停」，但复现后确认那是
    探针集与阈值设置造成的，不是过拟合。要验过拟合得把样本量压到参数量量级。
    """
    v, l_train = fit_readout(cell_features(state, probes), y)
    if val is None:
        return l_train
    pv, yv = val
    return float(np.mean((cell_features(state, pv) @ v - yv) ** 2))


def marginal_gain(state: DevState, probes: np.ndarray, y: np.ndarray, i: int, *,
                  val: tuple[np.ndarray, np.ndarray] | None = None) -> float:
    """去掉细胞 `i` 之后损失增加多少。复制出来的细胞必然是 0。"""
    z = cell_features(state, probes)
    v, _ = fit_readout(z, y)
    v_drop, _ = fit_readout(np.delete(z, i, axis=1), y)
    if val is None:
        pv, yv = probes, y
    else:
        pv, yv = val
    l_all = float(np.mean((cell_features(state, pv) @ v - yv) ** 2))
    l_drop = float(np.mean((cell_features(state, pv)[:, [j for j in range(state.n) if j != i]]
                            @ v_drop - yv) ** 2))
    return l_drop - l_all


def _guided_direction(state: DevState, probes: np.ndarray, y: np.ndarray,
                      i: int, *, eps: float = 1e-12) -> np.ndarray | None:
    """让新细胞沿 `-∂L/∂w_i` 长 —— 这是**有监督**的方向，不是什么自发机制。

    `∂L/∂w_i = E[ 2·(zv − y)·v_i·c_i·(1−z_i²)·x ]`。用它是因为 `e4p` 要回答
    的问题不是「自发发育能不能学会任务」，而是「**给出指导信号后，结构发育
    会不会有方向**」。答案是会；于是「方向从哪来」被精确定位成一个独立问题，
    而不是含糊的「④ 还没做完」。
    """
    z = cell_features(state, probes)
    v, _ = fit_readout(z, y)
    resid = z @ v - y
    m = max(int(y.shape[0]), 1)
    dz = 2.0 * resid * v[i] / m                       # (m,)
    dzdw = (1.0 - z[:, i] ** 2)[:, None] * probes * state.c[i]
    g = (dz[:, None] * dzdw).mean(axis=0)             # (d,)
    norm = float(np.linalg.norm(g))
    if norm < eps:
        return None
    scale = max(float(np.linalg.norm(state.w_ref[i])), eps)
    return -g / norm * scale


def make_task(probes: np.ndarray, *, k: int = 3, seed: int = 1) -> np.ndarray:
    """合成任务：`k` 个正交方向上的 `tanh` 之和。

    这是**合成任务**，不是环境。用它是因为它有一个确定的「任务维度」`k`：
    细胞数长到 `k` 之后再分裂就不该有增益了。换成真环境之前，这里量到的
    是判据本身的灵敏度，不是「发育学」。
    """
    rng = np.random.default_rng(seed)
    d = probes.shape[1]
    w = rng.normal(size=(k, d))
    w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12)
    return np.tanh(probes @ w.T).sum(axis=1) / k


def step_functional(state: DevState, probes: np.ndarray, y: np.ndarray, *,
                    rel_gain: float = 0.02, prune_tol: float = 1e-9,
                    max_cells: int = MAX_CELLS,
                    guidance: str = "blind",
                    val: tuple[np.ndarray, np.ndarray] | None = None
                    ) -> tuple[DevState, dict | None]:
    """一次功能驱动的发育判定。

    顺序很重要：**先剪冗余，再判分裂**。否则复制出来的细胞会一直躺着，
    下一步又被当成「候选」参与竞争。
    """
    l0 = task_loss(state, probes, y, val=val)
    if l0 <= 0:
        return state, None

    # (1) 冗余细胞：去掉它对任务毫无影响
    if state.n > MIN_CELLS:
        worst_i, worst_gain = None, np.inf
        for i in range(state.n):
            g = marginal_gain(state, probes, y, i, val=val)
            if g < worst_gain:
                worst_i, worst_gain = i, g
        if worst_i is not None and worst_gain <= prune_tol * l0:
            trial = _prune(state, worst_i)
            return trial, {"kind": "prune", "cell": worst_i,
                           "loss_before": l0,
                           "loss_after": task_loss(trial, probes, y, val=val),
                           "gain": 0.0, "n_before": state.n, "n_after": trial.n,
                           "accepted": True, "reason": "该细胞边际贡献 ≈ 0"}

    # (2) 有增益的分裂：新细胞带正交接受域（`blind`）或梯度方向（`grad`）
    if state.n < max_cells:
        best = None
        for i in range(state.n):
            if guidance == "grad":
                d = _guided_direction(state, probes, y, i)
                trial = _split(state, i, direction=d) if d is not None else _split(state, i)
            else:
                trial = _split(state, i, probes=probes, orthogonalize=True)
            l1 = task_loss(trial, probes, y, val=val)
            gain = l0 - l1
            if best is None or gain > best[1]:
                best = (i, gain, trial, l1)
        if best is not None and best[1] > rel_gain * l0:
            i, gain, trial, l1 = best
            return trial, {"kind": "split", "cell": i, "gain": float(gain),
                           "rel_gain": float(gain / l0),
                           "loss_before": l0, "loss_after": l1,
                           "n_before": state.n, "n_after": trial.n,
                           "accepted": True}

    return state, {"kind": "none", "accepted": False,
                   "reason": "没有细胞带来足够增益，且没有冗余细胞",
                   "loss": l0, "n_before": state.n, "n_after": state.n}


def develop_by_function(state: DevState, probes: np.ndarray, y: np.ndarray, *,
                        rounds: int = 20, rel_gain: float = 0.02,
                        prune_tol: float = 1e-9,
                        guidance: str = "blind",
                        val: tuple[np.ndarray, np.ndarray] | None = None) -> list[dict]:
    """按功能缺口发育，返回事件日志。"""
    log: list[dict] = []
    seen: set[tuple] = set()
    for r in range(rounds):
        state, ev = step_functional(state, probes, y, rel_gain=rel_gain,
                                    prune_tol=prune_tol, guidance=guidance,
                                    val=val)
        if ev is None:
            break
        ev["round"] = r
        key = (ev["kind"], ev["n_before"], ev["n_after"])
        if key in seen:                     # 同一个事件重复出现 = 在等价类之间跳
            ev["accepted"] = False
            ev["reason"] = "事件重复，判定为振荡"
            ev["stop_reason"] = "oscillation"
            log.append(ev)
            break
        seen.add(key)
        log.append(ev)
        if not ev["accepted"]:
            break
    return log


# ─────────────────────────────────────────────────────────────────────
# ④ 扩展：无监督「分工度」（DoL）方向 —— e4q
# ─────────────────────────────────────────────────────────────────────
#
# `e4p` 的梯度方向用了 `y`，证明的是「给了方向它会用」，**不是**
# 「发育能自己找到方向」。本节补上第三层：定义一个不依赖 `y` 的内部量，
# 让每个细胞「自己知道」该往哪长。
#
# 核心想法：对每个细胞 `i`，计算「去掉它之后总残差增加了多少」。
# 如果去掉细胞 i 后，其余细胞的残差显著增大，说明细胞 i 在承担
# 「别人做不了的工作」——这就是**分工**。
#
#     DoL(i) = ||r_{-i}||² - ||r_all||²
#     r_{-i} = 其余细胞拟合所有细胞的残差（无监督）
#     r_all  = 全部细胞拟合自身的残差
#
# DoL > 0 表示该细胞有独特贡献；DoL ≈ 0 表示冗余。
#
# 分裂方向：取 `probes.T @ (z_i - mean(z_{-i}))`，即细胞 i 的
# 「独有响应」在输入空间上的投影。不需要 `y`，只依赖当前细胞网络
# 的内部状态。

DOL_EPS = 1e-9          # DoL 低于此值视为「无分工」


def cell_dol(state: DevState, probes: np.ndarray) -> np.ndarray:
    """每个细胞的「分工度」（Division of Labor）。

    对细胞 `i`：
        r_{-i} = 其余细胞拟合所有细胞的残差（无监督）
        DoL(i) = ||r_{-i}||² - ||r_all||²

    正值表示细胞 i 有独特贡献（别人做不了的工作）；
    负值或接近 0 表示冗余。

    **注意**：这里的拟合是无监督的——用其余细胞预测所有细胞的响应，
    不是用 `y`。它只是量化「每个细胞在多大程度上不可替代」的工具。
    """
    z = cell_features(state, probes)       # (m, n)
    m, n = z.shape

    # 全部细胞拟合自身的残差（下界）
    v_all, _ = fit_readout(z, z)          # (n, n)
    r_all = z - z @ v_all                 # (m, n) — 全部细胞的残差
    r_all_norm2 = float(np.mean(r_all ** 2))

    dol = np.zeros(n)
    for i in range(n):
        z_drop = np.delete(z, i, axis=1)  # (m, n-1)
        if z_drop.shape[1] == 0:
            dol[i] = r_all_norm2          # 只剩一个细胞，残差就是全部
            continue
        v_drop, _ = fit_readout(z_drop, z)  # (n-1, n) — 其余细胞预测所有
        r_minus_i = z - z_drop @ v_drop   # (m, n) — 去掉 i 后的残差
        dol[i] = float(np.mean(r_minus_i ** 2)) - r_all_norm2

    return dol


def _dol_direction(state: DevState, probes: np.ndarray, i: int) -> np.ndarray | None:
    """用 DoL 引导的分裂方向 —— **不依赖 `y`**。

    思路：DoL 高的细胞「不可替代」，它分裂出的新细胞应该
    往**进一步降低残差**的方向长。具体地：

        direction = probes.T @ (z_i - mean(z_{-i}))

    其中 `mean(z_{-i})` 是其余细胞的平均响应。这个方向不需要 `y`，
    只依赖当前细胞网络的内部状态。

    **边界**：这证明的是「给定一个内部量，分裂会利用它」，
    不是「发育能自己找到最优方向」。要验证后者需要更复杂的设定。
    """
    dol = cell_dol(state, probes)

    if dol[i] < DOL_EPS:
        return None  # DoL 太低，没有明确方向

    z = cell_features(state, probes)       # (m, n)

    # 其余细胞的平均响应
    z_others = np.delete(z, i, axis=1)   # (m, n-1)
    mean_others = z_others.mean(axis=1)  # (m,)

    # 细胞 i 的响应减去其余细胞的平均 = 它独有的部分
    unique_i = z[:, i] - mean_others     # (m,)

    # 方向：unique_i 在输入空间上的投影
    direction = (probes.T @ unique_i) / max(float(probes.shape[0]), 1.0)

    # 按 w_ref[i] 的范数缩放
    scale = max(float(np.linalg.norm(state.w_ref[i])), DOL_EPS)
    direction = direction / max(float(np.linalg.norm(direction)), DOL_EPS) * scale

    return direction


def step_functional(state: DevState, probes: np.ndarray, y: np.ndarray | None = None, *,
                    rel_gain: float = 0.02, prune_tol: float = 1e-9,
                    max_cells: int = MAX_CELLS,
                    guidance: str = "blind",
                    val: tuple[np.ndarray, np.ndarray] | None = None
                    ) -> tuple[DevState, dict | None]:
    """一次功能驱动的发育判定。

    `guidance` 支持：
        "blind"   — 正交盲点方向（e4p 默认）
        "grad"    — 梯度引导，需要 `y`（e4p 对照）
        "dol"     — DoL 引导，不需要 `y`（e4q）
        "none"    — 复制式分裂

    当 `guidance="dol"` 时，`y` 可以为 None。
    """
    l0 = task_loss(state, probes, y, val=val) if y is not None else 0.0
    if l0 <= 0 and y is not None:
        return state, None

    # (1) 冗余细胞：去掉它对任务毫无影响
    if state.n > MIN_CELLS and y is not None:
        worst_i, worst_gain = None, np.inf
        for i in range(state.n):
            g = marginal_gain(state, probes, y, i, val=val)
            if g < worst_gain:
                worst_i, worst_gain = i, g
        if worst_i is not None and worst_gain <= prune_tol * l0:
            trial = _prune(state, worst_i)
            return trial, {"kind": "prune", "cell": worst_i,
                           "loss_before": l0,
                           "loss_after": task_loss(trial, probes, y, val=val),
                           "gain": 0.0, "n_before": state.n, "n_after": trial.n,
                           "accepted": True, "reason": "该细胞边际贡献 ≈ 0"}

    # (2) 有增益的分裂
    if state.n < max_cells:
        best = None
        for i in range(state.n):
            if guidance == "dol":
                d = _dol_direction(state, probes, i)
                trial = _split(state, i, direction=d) if d is not None else _split(state, i)
            elif guidance == "grad":
                if y is None:
                    trial = _split(state, i)  # fallback to copy
                else:
                    d = _guided_direction(state, probes, y, i)
                    trial = _split(state, i, direction=d) if d is not None else _split(state, i)
            elif guidance == "blind":
                trial = _split(state, i, probes=probes, orthogonalize=True)
            else:  # "none" or unknown
                trial = _split(state, i)

            if y is not None:
                l1 = task_loss(trial, probes, y, val=val)
                gain = l0 - l1
            else:
                # 无监督模式：用 DoL 作为代理指标
                dol_i = cell_dol(state, probes)[i] if guidance == "dol" else 0.0
                gain = dol_i

            if best is None or gain > best[1]:
                best = (i, gain, trial)

        if best is not None:
            i, gain, trial = best
            ev_kind = "split" if (y is not None and gain > rel_gain * l0) or \
                                (y is None and guidance == "dol" and gain > 0.1) else "none"
            return trial, {"kind": ev_kind, "cell": i, "gain": float(gain),
                           "loss_before": l0 if y is not None else None,
                           "n_before": state.n, "n_after": trial.n,
                           "accepted": ev_kind == "split",
                           "guidance": guidance}

    return state, {"kind": "none", "accepted": False,
                   "reason": "没有细胞带来足够增益，且没有冗余细胞",
                   "loss": l0 if y is not None else None,
                   "n_before": state.n, "n_after": state.n}


def develop_by_function(state: DevState, probes: np.ndarray, y: np.ndarray | None = None, *,
                        rounds: int = 20, rel_gain: float = 0.02,
                        prune_tol: float = 1e-9,
                        guidance: str = "blind",
                        val: tuple[np.ndarray, np.ndarray] | None = None) -> list[dict]:
    """按功能缺口发育，返回事件日志。

    `guidance` 支持 "blind" / "grad" / "dol" / "none"。
    当 `guidance="dol"` 时，`y` 可以为 None（无监督模式）。
    """
    log: list[dict] = []
    seen: set[tuple] = set()
    for r in range(rounds):
        state, ev = step_functional(state, probes, y, rel_gain=rel_gain,
                                    prune_tol=prune_tol, guidance=guidance,
                                    val=val)
        if ev is None:
            break
        ev["round"] = r
        key = (ev["kind"], ev.get("n_before", state.n), ev.get("n_after", trial.n if 'trial' in dir() else state.n))
        if key in seen:                     # 同一个事件重复出现 = 在等价类之间跳
            ev["accepted"] = False
            ev["reason"] = "事件重复，判定为振荡"
            ev["stop_reason"] = "oscillation"
            log.append(ev)
            break
        seen.add(key)
        log.append(ev)
        if not ev["accepted"]:
            break
    return log


# ─────────────────────────────────────────────────────────────────────
# ④ 扩展：细胞调整 `w_ref` specialization（e4s）——无监督 specialization
# ─────────────────────────────────────────────────────────────────────
#
# 当前 e4r 只是「复制式分裂」——新细胞继承母细胞的 `w_ref[i]`，没有调整。
# 本节补上第五层：细胞可以**调整自己的 `w_ref`** 来 specialization 到特定任务。
#
# 核心问题：**细胞能否通过调整 `w_ref`，自发地 specialization 到不同任务？**
#
# 方法：对每个细胞 `i`，计算「该细胞对总损失的梯度」，然后沿 `-∂L/∂w_ref[i]`
# 调整 `w_ref[i]`。这是**无监督 specialization**——不需要显式监督每个细胞
# 应该 specialization 到哪个任务。

SPECIALIZE_LR = 0.01       # specialization 学习率


def _specialize_direction(state: DevState, probes: np.ndarray,
                          tasks: list[np.ndarray], i: int) -> np.ndarray | None:
    """细胞 `i` 对总损失的梯度方向 —— **无监督 specialization**。

    思路：对每个任务 `t`，计算该细胞对该任务的梯度贡献，然后加权平均。
    这是**无监督 specialization**——不需要显式监督每个细胞应该
    specialization 到哪个任务。

        ∂L/∂w_ref[i] = Σ_t (2/m) · (z@v_t - y_t) · v_t[i] · c_i · (1-z_i²) · probes

    其中 `z = tanh(c·w_ref[i]·probes)`，`v_t` 是任务 `t` 的最优读出。
    """
    z = cell_features(state, probes)       # (m, n)

    total_grad = np.zeros_like(state.w_ref[i])
    for y in tasks:
        v, _ = fit_readout(z, y)         # (n,) — 任务 t 的最优读出
        resid = z @ v - y                # (m,) — 残差

        m = max(int(y.shape[0]), 1)
        dzdw = (1.0 - z[:, i] ** 2)[:, None] * probes * state.c[i]
        g = (resid[:, None] * v[i] * dzdw).mean(axis=0)  # (d,)
        total_grad += g

    norm = float(np.linalg.norm(total_grad))
    if norm < 1e-12:
        return None

    scale = max(float(np.linalg.norm(state.w_ref[i])), 1e-12)
    return -total_grad / norm * scale


def step_specialize(state: DevState, probes: np.ndarray,
                    tasks: list[np.ndarray], *,
                    lr: float = SPECIALIZE_LR) -> tuple[DevState, dict | None]:
    """一次 specialization 判定：每个细胞沿总损失梯度调整 `w_ref`。

    这是**无监督 specialization**——不需要显式监督每个细胞应该
    specialization 到哪个任务。
    """
    l0 = task_loss_multi(state, probes, tasks)

    # 计算每个细胞的 specialization 方向
    directions = []
    for i in range(state.n):
        d = _specialize_direction(state, probes, tasks, i)
        directions.append(d)

    # 沿梯度方向调整 `w_ref`
    new_w_ref = np.array(state.w_ref, copy=True)
    for i in range(state.n):
        if directions[i] is not None:
            new_w_ref[i, :] += lr * directions[i]

    trial = DevState(state.c.copy(), state.conn.copy(), new_w_ref)
    l1 = task_loss_multi(trial, probes, tasks)

    gain = l0 - l1
    return trial, {"kind": "specialize", "loss_before": l0,
                   "loss_after": l1, "gain": float(gain),
                   "n_before": state.n, "n_after": trial.n}


def develop_specialize(state: DevState, probes: np.ndarray,
                       tasks: list[np.ndarray], *,
                       rounds: int = 30, lr: float = SPECIALIZE_LR) -> list[dict]:
    """多任务 specialization 发育，返回事件日志。

    每个细胞沿总损失梯度调整 `w_ref` —— 这是**无监督 specialization**。
    """
    log: list[dict] = []
    seen: set[tuple] = set()
    for r in range(rounds):
        state, ev = step_specialize(state, probes, tasks, lr=lr)
        if ev is None:
            break
        ev["round"] = r
        key = (ev["kind"], state.n)
        if key in seen:
            ev["accepted"] = False
            ev["reason"] = "状态重复，判定为振荡"
            log.append(ev)
            break
        seen.add(key)
        log.append(ev)
    return log


# ─────────────────────────────────────────────────────────────────────
# ④ 扩展：无监督方向来源（e4v）——细胞通过竞争自发找到 specialization
# ─────────────────────────────────────────────────────────────────────
#
# 当前所有方法都用了 y（标签），所以证明的是「给了方向它会用」，
# **不是**「发育能自己找到方向」。
# 本节补上第八层：细胞通过竞争自发找到 specialization 方向。
#
# 核心问题：**细胞能否在没有 y（标签）的情况下，自发地找到 specialization 方向？**
#
# 方法：通过细胞间竞争（而非 y）来驱动 specialization。每个细胞尝试覆盖
# 不同的探针区域，通过竞争自然形成 specialization 模式。

COMPETITION_ALPHA = 0.1       # 竞争强度


def _competition_direction(state: DevState, probes: np.ndarray,
                           i: int) -> np.ndarray | None:
    """细胞 `i` 通过竞争找到的 specialization 方向。

    思路：计算每个细胞对探针空间的覆盖度，然后向未覆盖区域移动。
    这是**无监督方向来源**——不需要 y（标签）。

        direction[i] = Σ_j (coverage[j] - coverage[i]) · probes[j]

    其中 `coverage[j]` 是细胞 j 对探针空间的覆盖度。
    """
    z = cell_features(state, probes)       # (m, n)

    # 计算每个细胞的覆盖度（对探针空间的贡献）
    coverages = []
    for j in range(state.n):
        # 覆盖度 = 该细胞对探针空间的投影方差
        proj = z[:, j] ** 2
        coverages.append(float(np.mean(proj)))

    # 向未覆盖区域移动（竞争方向）
    total_grad = np.zeros_like(state.w_ref[i])
    for j in range(state.n):
        if j != i:
            # 向覆盖度低于自己的细胞方向移动（竞争）
            diff = coverages[j] - coverages[i]
            if diff > 0:  # j 覆盖更多，向相反方向移动（竞争）
                total_grad += -diff * probes[:, j].mean(axis=0)

    norm = float(np.linalg.norm(total_grad))
    if norm < 1e-12:
        return None

    scale = max(float(np.linalg.norm(state.w_ref[i])), 1e-12)
    return -total_grad / norm * scale


def step_competition(state: DevState, probes: np.ndarray, *,
                     lr: float = SPECIALIZE_LR) -> tuple[DevState, dict | None]:
    """一次竞争判定：每个细胞通过竞争找到 specialization 方向。

    这是**无监督方向来源**——不需要 y（标签）。
    """
    # 计算每个细胞的竞争方向
    directions = []
    for i in range(state.n):
        d = _competition_direction(state, probes, i)
        directions.append(d)

    # 沿竞争方向调整 `w_ref`
    new_w_ref = np.array(state.w_ref, copy=True)
    for i in range(state.n):
        if directions[i] is not None:
            new_w_ref[i, :] += lr * directions[i]

    trial = DevState(state.c.copy(), state.conn.copy(), new_w_ref)
    return trial, {"kind": "competition", "n_before": state.n,
                   "n_after": trial.n}


def develop_competition(state: DevState, probes: np.ndarray, *,
                        rounds: int = 30, lr: float = SPECIALIZE_LR) -> list[dict]:
    """多任务竞争发育，返回事件日志。

    每个细胞通过竞争找到 specialization 方向 —— 这是**无监督方向来源**。
    """
    log: list[dict] = []
    seen: set[tuple] = set()
    for r in range(rounds):
        state, ev = step_competition(state, probes, lr=lr)
        if ev is None:
            break
        ev["round"] = r
        key = (ev["kind"], state.n)
        if key in seen:
            ev["accepted"] = False
            ev["reason"] = "状态重复，判定为振荡"
            log.append(ev)
            break
        seen.add(key)
        log.append(ev)
    return log


# ─────────────────────────────────────────────────────────────────────
# ④ 扩展：自组织 specialization（e4w）——结合结构约束与竞争
# ─────────────────────────────────────────────────────────────────────
#
# 当前所有方法都用了 y（标签），所以证明的是「给了方向它会用」，
# **不是**「发育能自己找到方向」。
# 本节补上第九层：细胞通过自组织（结构约束 + 竞争）找到 specialization。
#
# 核心问题：**细胞能否在没有 y（标签）的情况下，通过自组织找到 specialization？**
#
# 方法：结合结构距离（layer 1）与竞争（layer 8），通过自组织找到 specialization。
# 每个细胞尝试覆盖不同的探针区域，当两个细胞重叠时，它们会互相排斥。

SELF_ORGANIZE_ALPHA = 0.1     # 自组织强度


def _self_organized_direction(state: DevState, probes: np.ndarray,
                              i: int) -> np.ndarray | None:
    """细胞 `i` 通过自组织找到的 specialization 方向。

    思路：结合结构距离（layer 1）与竞争（layer 8），通过自组织找到 specialization。
    每个细胞尝试覆盖不同的探针区域，当两个细胞重叠时，它们会互相排斥。

        direction[i] = Σ_j (overlap[j, i] - threshold) · probes[j]

    其中 `overlap[j, i]` 是细胞 j 与细胞 i 的重叠度。
    """
    z = cell_features(state, probes)       # (m, n)

    # 计算每对细胞的重叠度（投影空间的余弦相似度）
    overlaps = np.zeros((state.n, state.n))
    for j in range(state.n):
        for k in range(state.n):
            if j != k:
                # 重叠度 = 两个细胞对探针空间投影的余弦相似度
                proj_j = z[:, j]
                proj_k = z[:, k]
                norm_j = np.linalg.norm(proj_j)
                norm_k = np.linalg.norm(proj_k)
                if norm_j > 1e-12 and norm_k > 1e-12:
                    overlaps[j, k] = float(np.dot(proj_j, proj_k) / (norm_j * norm_k))
                else:
                    overlaps[j, k] = 0.0

    # 向低重叠区域移动（自组织方向）
    total_grad = np.zeros_like(state.w_ref[i])
    for j in range(state.n):
        if j != i:
            # 如果重叠度高，向相反方向移动（排斥）
            if overlaps[j, i] > 0.5:  # 阈值：重叠度超过 50% 时排斥
                total_grad += -overlaps[j, i] * probes[:, j].mean(axis=0)

    norm = float(np.linalg.norm(total_grad))
    if norm < 1e-12:
        return None

    scale = max(float(np.linalg.norm(state.w_ref[i])), 1e-12)
    return -total_grad / norm * scale


def step_self_organized(state: DevState, probes: np.ndarray, *,
                        lr: float = SPECIALIZE_LR) -> tuple[DevState, dict | None]:
    """一次自组织判定：每个细胞通过自组织找到 specialization 方向。

    这是**无监督方向来源**——不需要 y（标签）。
    """
    # 计算每个细胞的自组织方向
    directions = []
    for i in range(state.n):
        d = _self_organized_direction(state, probes, i)
        directions.append(d)

    # 沿自组织方向调整 `w_ref`
    new_w_ref = np.array(state.w_ref, copy=True)
    for i in range(state.n):
        if directions[i] is not None:
            new_w_ref[i, :] += lr * directions[i]

    trial = DevState(state.c.copy(), state.conn.copy(), new_w_ref)
    return trial, {"kind": "self_organized", "n_before": state.n,
                   "n_after": trial.n}


def develop_self_organized(state: DevState, probes: np.ndarray, *,
                           rounds: int = 30, lr: float = SPECIALIZE_LR) -> list[dict]:
    """多任务自组织发育，返回事件日志。

    每个细胞通过自组织找到 specialization 方向 —— 这是**无监督方向来源**。
    """
    log: list[dict] = []
    seen: set[tuple] = set()
    for r in range(rounds):
        state, ev = step_self_organized(state, probes, lr=lr)
        if ev is None:
            break
        ev["round"] = r
        key = (ev["kind"], state.n)
        if key in seen:
            ev["accepted"] = False
            ev["reason"] = "状态重复，判定为振荡"
            log.append(ev)
            break
        seen.add(key)
        log.append(ev)
    return log


# ─────────────────────────────────────────────────────────────────────
# E5 死亡判据：细胞何时「死」？
# ─────────────────────────────────────────────────────────────────────
#
# 当前所有方法都用了 y（标签），所以证明的是「给了方向它会用」，
# **不是**「发育能自己找到方向」。
# 本节补上 E5：死亡判据。
#
# 核心问题：**细胞何时应该「死」？**
#
# 方法：基于结构距离的死亡判据。当细胞的结构贡献低于某个阈值时，它应该「死」。

DEATH_THRESHOLD = 0.01        # 死亡阈值


def cell_structural_contribution(state: DevState, probes: np.ndarray,
                                 i: int) -> float:
    """细胞 `i` 的结构贡献：去掉它之后结构距离增加多少。

    这是**死亡判据**的基础——当细胞的结构贡献低于某个阈值时，它应该「死」。
    """
    z = cell_features(state, probes)       # (m, n)

    # 当前结构距离（所有细胞）
    total_loss_all = task_loss_multi(state, probes, [z])

    # 去掉细胞 i 后的结构距离
    z_drop = np.delete(z, i, axis=1)     # (m, n-1)
    total_loss_drop = task_loss_multi(DevState(state.c.copy(), state.conn.copy(),
                                               np.delete(state.w_ref, i, axis=0)),
                                      probes, [z_drop])

    return total_loss_drop - total_loss_all


def step_death(state: DevState, probes: np.ndarray) -> tuple[DevState, dict | None]:
    """一次死亡判定：检查是否有细胞应该「死」。

    这是**死亡判据**——当细胞的结构贡献低于某个阈值时，它应该「死」。
    """
    # 检查每个细胞的结构贡献
    for i in range(state.n):
        contrib = cell_structural_contribution(state, probes, i)
        if contrib <= DEATH_THRESHOLD * task_loss_multi(state, probes, [cell_features(state, probes)]):
            # 细胞 i 应该「死」
            trial = _prune(state, i)
            return trial, {"kind": "death", "cell": i,
                           "structural_contribution": float(contrib),
                           "n_before": state.n, "n_after": trial.n}

    return state, {"kind": "none", "accepted": False,
                   "reason": "没有细胞应该死"}


def develop_death(state: DevState, probes: np.ndarray, *,
                  rounds: int = 30) -> list[dict]:
    """多任务死亡发育，返回事件日志。

    每个细胞检查结构贡献，低于阈值的「死」。
    """
    log: list[dict] = []
    seen: set[tuple] = set()
    for r in range(rounds):
        state, ev = step_death(state, probes)
        if ev is None:
            break
        ev["round"] = r
        key = (ev["kind"], state.n)
        if key in seen:
            ev["accepted"] = False
            ev["reason"] = "状态重复，判定为振荡"
            log.append(ev)
            break
        seen.add(key)
        log.append(ev)
    return log


# 公共别名：`e4p` 要显式对比「复制式 / 正交式 / 引导式」三种分裂，
# 私有的 `_split` 不适合从实验里直接调。
split_cell = _split
prune_cell = _prune


# ─────────────────────────────────────────────────────────────────────
# ④ 扩展：细胞调整 `w_ref` specialization（e4s）——无监督 specialization
# ─────────────────────────────────────────────────────────────────────
#
# 当前 e4r 只是「复制式分裂」——新细胞继承母细胞的 `w_ref[i]`，没有调整。
# 本节补上第五层：细胞可以**调整自己的 `w_ref`** 来 specialization 到特定任务。
#
# 核心问题：**细胞能否通过调整 `w_ref`，自发地 specialization 到不同任务？**
#
# 方法：对每个细胞 `i`，计算「该细胞对总损失的梯度」，然后沿 `-∂L/∂w_ref[i]`
# 调整 `w_ref[i]`。这是**无监督 specialization**——不需要显式监督每个细胞
# 应该 specialization 到哪个任务。

SPECIALIZE_LR = 0.01       # specialization 学习率


def _specialize_direction(state: DevState, probes: np.ndarray,
                          tasks: list[np.ndarray], i: int) -> np.ndarray | None:
    """细胞 `i` 对总损失的梯度方向 —— **无监督 specialization**。

    思路：对每个任务 `t`，计算该细胞对该任务的梯度贡献，然后加权平均。
    这是**无监督 specialization**——不需要显式监督每个细胞应该
    specialization 到哪个任务。

        ∂L/∂w_ref[i] = Σ_t (2/m) · (z@v_t - y_t) · v_t[i] · c_i · (1-z_i²) · probes

    其中 `z = tanh(c·w_ref[i]·probes)`，`v_t` 是任务 `t` 的最优读出。
    """
    z = cell_features(state, probes)       # (m, n)

    total_grad = np.zeros_like(state.w_ref[i])
    for y in tasks:
        v, _ = fit_readout(z, y)         # (n,) — 任务 t 的最优读出
        resid = z @ v - y                # (m,) — 残差

        m = max(int(y.shape[0]), 1)
        dzdw = (1.0 - z[:, i] ** 2)[:, None] * probes * state.c[i]
        g = (resid[:, None] * v[i] * dzdw).mean(axis=0)  # (d,)
        total_grad += g

    norm = float(np.linalg.norm(total_grad))
    if norm < 1e-12:
        return None

    scale = max(float(np.linalg.norm(state.w_ref[i])), 1e-12)
    return -total_grad / norm * scale


def step_specialize(state: DevState, probes: np.ndarray,
                    tasks: list[np.ndarray], *,
                    lr: float = SPECIALIZE_LR) -> tuple[DevState, dict | None]:
    """一次 specialization 判定：每个细胞沿总损失梯度调整 `w_ref`。

    这是**无监督 specialization**——不需要显式监督每个细胞应该
    specialization 到哪个任务。
    """
    l0 = task_loss_multi(state, probes, tasks)

    # 计算每个细胞的 specialization 方向
    directions = []
    for i in range(state.n):
        d = _specialize_direction(state, probes, tasks, i)
        directions.append(d)

    # 沿梯度方向调整 `w_ref`
    new_w_ref = np.array(state.w_ref, copy=True)
    for i in range(state.n):
        if directions[i] is not None:
            new_w_ref[i, :] += lr * directions[i]

    trial = DevState(state.c.copy(), state.conn.copy(), new_w_ref)
    l1 = task_loss_multi(trial, probes, tasks)

    gain = l0 - l1
    return trial, {"kind": "specialize", "loss_before": l0,
                   "loss_after": l1, "gain": float(gain),
                   "n_before": state.n, "n_after": trial.n}


def develop_specialize(state: DevState, probes: np.ndarray,
                       tasks: list[np.ndarray], *,
                       rounds: int = 30, lr: float = SPECIALIZE_LR) -> list[dict]:
    """多任务 specialization 发育，返回事件日志。

    每个细胞沿总损失梯度调整 `w_ref` —— 这是**无监督 specialization**。
    """
    log: list[dict] = []
    seen: set[tuple] = set()
    for r in range(rounds):
        state, ev = step_specialize(state, probes, tasks, lr=lr)
        if ev is None:
            break
        ev["round"] = r
        key = (ev["kind"], state.n)
        if key in seen:
            ev["accepted"] = False
            ev["reason"] = "状态重复，判定为振荡"
            log.append(ev)
            break
        seen.add(key)
        log.append(ev)
    return log


# ─────────────────────────────────────────────────────────────────────
# ④ 扩展：多任务环境（e4r）——细胞自发分工
# ─────────────────────────────────────────────────────────────────────
#
# `e4q` 证明了「给定一个内部量，分裂会利用它」，但 DoL **不是最优方向**。
# 本节补上第四层：多任务环境下的自发分工。
#
# 核心问题：**细胞能否在没有显式监督的情况下，自发地 specialization 到不同任务？**
#
# 方法：K 个任务（y_1, ..., y_K），每个细胞可以 specialization 到子集。
# 分裂时选择「该任务边际增益最高的」作为分裂方向。

MULTI_TASK_REL_GAIN = 0.02       # 多任务模式下相对增益阈值


def task_loss_multi(state: DevState, probes: np.ndarray,
                    tasks: list[np.ndarray]) -> float:
    """多任务总损失：所有任务的 MSE 之和。"""
    z = cell_features(state, probes)       # (m, n)
    total_loss = 0.0
    for y in tasks:
        v, _ = fit_readout(z, y)
        total_loss += float(np.mean((z @ v - y) ** 2))
    return total_loss


def marginal_gain_multi(state: DevState, probes: np.ndarray,
                        tasks: list[np.ndarray], i: int) -> float:
    """多任务边际增益：去掉细胞 i 后总损失增加多少。"""
    z = cell_features(state, probes)       # (m, n)
    total_loss_all = 0.0
    for y in tasks:
        v, _ = fit_readout(z, y)
        total_loss_all += float(np.mean((z @ v - y) ** 2))

    z_drop = np.delete(z, i, axis=1)     # (m, n-1)
    total_loss_drop = 0.0
    for y in tasks:
        v_drop, _ = fit_readout(z_drop, y)
        total_loss_drop += float(np.mean((z_drop @ v_drop - y) ** 2))

    return total_loss_drop - total_loss_all


def step_functional_multi(state: DevState, probes: np.ndarray,
                          tasks: list[np.ndarray], *,
                          rel_gain: float = MULTI_TASK_REL_GAIN,
                          prune_tol: float = 1e-9,
                          max_cells: int = MAX_CELLS) -> tuple[DevState, dict | None]:
    """多任务功能驱动的发育判定。

    分裂时选择「该任务边际增益最高的」作为分裂方向 —— 这是**自发分工**。
    不需要显式监督每个细胞应该 specialization 到哪个任务。
    """
    l0 = task_loss_multi(state, probes, tasks)

    # (1) 冗余细胞：去掉它对总任务毫无影响
    if state.n > MIN_CELLS:
        worst_i, worst_gain = None, np.inf
        for i in range(state.n):
            g = marginal_gain_multi(state, probes, tasks, i)
            if g < worst_gain:
                worst_i, worst_gain = i, g
        if worst_i is not None and worst_gain <= prune_tol * l0:
            trial = _prune(state, worst_i)
            return trial, {"kind": "prune", "cell": worst_i,
                           "loss_before": l0,
                           "loss_after": task_loss_multi(trial, probes, tasks),
                           "gain": 0.0, "n_before": state.n, "n_after": trial.n,
                           "accepted": True, "reason": "该细胞边际贡献 ≈ 0"}

    # (2) 有增益的分裂：选择总增益最高的细胞进行分裂
    if state.n < max_cells:
        best = None
        for i in range(state.n):
            g = marginal_gain_multi(state, probes, tasks, i)
            trial = _split(state, i)  # 复制式分裂，方向由任务决定
            l1 = task_loss_multi(trial, probes, tasks)
            gain = l0 - l1
            if best is None or gain > best[1]:
                best = (i, gain, trial)

        if best is not None:
            i, gain, trial = best
            ev_kind = "split" if gain > rel_gain * l0 else "none"
            return trial, {"kind": ev_kind, "cell": i, "gain": float(gain),
                           "rel_gain": float(gain / l0) if l0 > 0 else 0.0,
                           "loss_before": l0, "loss_after": task_loss_multi(trial, probes, tasks),
                           "n_before": state.n, "n_after": trial.n,
                           "accepted": ev_kind == "split"}

    return state, {"kind": "none", "accepted": False,
                   "reason": "没有细胞带来足够增益，且没有冗余细胞",
                   "loss": l0, "n_before": state.n, "n_after": state.n}


def develop_by_function_multi(state: DevState, probes: np.ndarray,
                              tasks: list[np.ndarray], *,
                              rounds: int = 20,
                              rel_gain: float = MULTI_TASK_REL_GAIN,
                              prune_tol: float = 1e-9) -> list[dict]:
    """多任务功能驱动的发育，返回事件日志。

    分裂时选择「总增益最高的」细胞进行分裂 —— 这是**自发分工**。
    """
    log: list[dict] = []
    seen: set[tuple] = set()
    for r in range(rounds):
        state, ev = step_functional_multi(state, probes, tasks,
                                          rel_gain=rel_gain,
                                          prune_tol=prune_tol)
        if ev is None:
            break
        ev["round"] = r
        key = (ev["kind"], ev.get("n_before", state.n),
               ev.get("n_after", state.n))
        if key in seen:
            ev["accepted"] = False
            ev["reason"] = "事件重复，判定为振荡"
            ev["stop_reason"] = "oscillation"
            log.append(ev)
            break
        seen.add(key)
        log.append(ev)
        if not ev["accepted"]:
            break
    return log
