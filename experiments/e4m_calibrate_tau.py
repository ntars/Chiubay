"""E4m  — 结构距离的噪声底标定（`docs/12` §3.3）。

结构距离 `D = sqrt((D_V/τ_V)² + (D_A/τ_A)²)` 里的两个 τ 是**同结构重采样距离的
95 分位**。本实验在真实非线性装置上把它们测出来，回填 `docs/12` §3.3。

## 装置

沿用 `e4g` 的读出形式（结构有行为后果的最小装置）：

    pred = tanh(c ⊙ (w·x))        c ∈ R^n 是结构变量，w ∈ R^{n×d} 是参数

训练时**冻结 c**（结构不变），只用 LMS 拟合 `tanh(A·x)`。这样重采样之间的差异
只来自测量噪声，不来自结构变化——这正是噪声底的定义。

## 重采样什么

`docs/12` §3.3 要求「固定结构，重采样 M 次」。这里重采样三样：

1. **探针集**：每次重新抽 k 个探针输入（签名的观测面）
2. **输出噪声**：签名上叠 ε ~ N(0, σ²)
3. **连接强度噪声**：细胞间激活相关矩阵的估计抖动 → 阈值化成邻接时可能翻转边

第 3 条是关键：邻接是离散的，若重采样下完全不翻转，`τ_A = 0`，`D_A` 项就没法归一化。
本实验如实报告 τ_A 是否为 0。

## 用法

    .venv/bin/python experiments/e4m_calibrate_tau.py
    .venv/bin/python experiments/e4m_calibrate_tau.py --M 40 --probes 12

结果写 `runs/e4m/report.json`。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from src.child.structure import (  # noqa: E402
    Structure,
    edge_quantum,
    is_structure_changed,
    noise_floor,
    spectral_distance,
    structure_distance,
)

D_IN = 10
N_CELL = 6
K_PROBE = 8
M_DEFAULT = 20
EDGE_THRESHOLD = 0.85     # 相关强度高于它就判「连接存在」（0.6 会给出完全图）


def world(seed: int) -> np.ndarray:
    """真实映射 A（养育环境）。"""
    return np.random.default_rng(seed).normal(size=(N_CELL, D_IN)) * 0.5


def train_w(seed: int, A: np.ndarray, steps: int = 3000,
            lr: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """冻结结构 c，只训参数 w。返回收敛后的 (w, c)。"""
    rng = np.random.default_rng(seed + 1000)
    w = rng.normal(size=(N_CELL, D_IN)) * 0.05
    c = np.ones(N_CELL)                      # 结构：全 1（④ 之前的平凡结构）
    for _ in range(steps):
        x = rng.normal(size=D_IN)
        p = np.tanh(c * (w @ x))
        y = np.tanh(A @ x)
        g = -2.0 * (y - p) * (1.0 - p ** 2) / N_CELL
        w -= lr * g[:, None] * x[None, :]
    return w, c


def make_probes(seed: int, k: int = K_PROBE) -> np.ndarray:
    """探针集是**定义的一部分**，必须固定。每次重抽探针集换的不是噪声底，
    而是观测面本身 —— 那样测出来的 τ 会大到 4.6，判据直接失灵。"""
    return np.random.default_rng(seed).normal(size=(k, D_IN))


def observe(w: np.ndarray, c: np.ndarray, probes: np.ndarray, *, rng,
            sigma: float = 0.01) -> Structure:
    """一次「测量」：固定探针集采签名 → 由签名估连接强度 → 阈值化成邻接。"""
    act = np.tanh(c[None, :] * (probes @ w.T))           # (k, n)
    act = act + sigma * rng.normal(size=act.shape)
    sigs = act.T                                          # (n, k)

    corr = np.corrcoef(act.T)                             # (n, n) 细胞间相关
    np.fill_diagonal(corr, 0.0)
    adj = (np.abs(corr) > EDGE_THRESHOLD).astype(float)
    return Structure(sigs, adj)


def calibrate(A: np.ndarray, c: np.ndarray, *, M: int, k: int, seed: int,
              sigma: float = 0.01, steps: int = 3000) -> dict:
    """同结构（c 冻结）、同探针集、**不同参数末态**的 M 次重采样。

    参数末态抖动是真实噪声源：实际测量时 w 不可复现，签名因此抖动。
    步数在 [0.3*steps, steps] 之间铺开，模拟「同一结构在不同发育时刻被测量」——
    只用满步数会让 τ_V 严重低估：满步数训练出的 w 几乎重合，签名差异趋近 0，
    于是任何真实差异都会被放大成巨大的 D。
    """
    probes = make_probes(seed + 3, k)
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(M):
        frac = 0.3 + 0.7 * (i / max(M - 1, 1))
        w_i, _ = train_w(seed + i, A, steps=max(int(steps * frac), 10))
        samples.append(observe(w_i, c, probes, rng=rng, sigma=sigma))
    floor = noise_floor(samples)
    edges = [float(s.adj.sum()) for s in samples]
    return {
        "floor": floor,
        "edge_counts": edges,
        "edge_std": float(np.std(edges)),
        "samples_adj": [s.adj for s in samples],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="结构距离噪声底标定")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--M", type=int, default=M_DEFAULT)
    ap.add_argument("--probes", type=int, default=K_PROBE)
    ap.add_argument("--sigma", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=3000)
    args = ap.parse_args()

    print("=" * 76)
    print("E4m  结构距离噪声底标定（docs/12 §3.3）")
    print(f"n={N_CELL}  d={D_IN}  k={args.probes}  M={args.M}  σ={args.sigma}")
    print("=" * 76)

    A = world(args.seed)
    w, c = train_w(args.seed, A, steps=args.steps)
    xs = np.random.default_rng(0).normal(size=(2000, D_IN))
    mse = float(np.mean((np.tanh(xs @ A.T) - np.tanh(c * (xs @ w.T))) ** 2))
    print(f"训练后 MSE = {mse:.6f}")

    cal = calibrate(A, c, M=args.M, k=args.probes, seed=args.seed + 7,
                    sigma=args.sigma, steps=args.steps)
    floor = cal["floor"]
    print(f"\n[1] 噪声底（M={floor['M']}，{floor['pairs']} 对，95 分位）")
    print(f"    τ_V = {floor['tau_v']:.6f}")
    print(f"    τ_A = {floor['tau_a'] if floor['tau_a'] is not None else 'N/A'}")
    print(f"    边数 = {cal['edge_counts'][:10]} …（std {cal['edge_std']:.3f}）")

    tau_a = floor["tau_a"]
    quantum = edge_quantum(cal["samples_adj"][0]) if cal["samples_adj"] else 0.0
    print(f"    边量化下限 edge_quantum = {quantum:.6f}（翻转一条边的谱距离）")
    if tau_a is None or tau_a <= 0:
        print("    ⚠️ τ_A = 0：邻接在测量噪声下一条边都不翻转。"
              "按 docs/12 §7.2 用 edge_quantum 作下限，并如实记录 τ_A=0。")
        tau_a_report = quantum
    else:
        tau_a_report = tau_a

    verdict: list[str] = []
    # [2] 区分力：必须区分「结构真变了」与「只是养育变了」
    #
    # 这是 docs/12 §3.4 双因素实验的单点预演。两个对照都必须做：
    #   D_struct  —— 同参数、同环境，只改结构 c（真差异，应该大）
    #   D_nurture —— 同结构 c，换个养育环境重训（差异应该小；若大，说明签名被
    #                参数污染，签名就不是结构的函数）
    rng_m = np.random.default_rng(args.seed + 99)
    probes = make_probes(args.seed + 91, args.probes)
    same = observe(w, c, probes, rng=np.random.default_rng(args.seed + 98),
                   sigma=args.sigma)

    c_other = c * 2.0                      # 结构：尺度从 1 到 2
    struct_other = observe(w, c_other, probes,
                           rng=np.random.default_rng(args.seed + 98),
                           sigma=args.sigma)

    A2 = world(args.seed + 50)             # 不同养育
    w2, _ = train_w(args.seed + 50, A2, steps=args.steps)
    nurture_other = observe(w2, c, probes,
                            rng=np.random.default_rng(args.seed + 98),
                            sigma=args.sigma)

    d_same = structure_distance(same, observe(w, c, probes,
                                              rng=np.random.default_rng(args.seed + 97),
                                              sigma=args.sigma),
                                tau_v=floor["tau_v"], tau_a=tau_a_report)
    d_struct = structure_distance(same, struct_other, tau_v=floor["tau_v"],
                                  tau_a=tau_a_report)
    d_nurture = structure_distance(same, nurture_other, tau_v=floor["tau_v"],
                                   tau_a=tau_a_report)
    print(f"\n[2] 区分力（τ_V={floor['tau_v']:.6f}, τ_A={tau_a_report:.6f}）")
    print(f"    同结构重采样：        D = {d_same:.3f}")
    print(f"    改结构（c ×2）：      D = {d_struct:.3f}")
    print(f"    只换养育环境（c 不变）：D = {d_nurture:.3f}   ← 应该小")
    ratio = d_nurture / max(d_struct, 1e-12)
    print(f"    养育/结构 = {ratio:.4f}（>1 表示签名主要反映养育而非结构）")

    changed = is_structure_changed(same, struct_other, tau_v=floor["tau_v"],
                                   tau_a=tau_a_report)
    print(f"    is_structure_changed(真结构变化) = {changed}（阈值 3.0）")

    verdict.append(f"τ_V = {floor['tau_v']:.6f}（M={floor['M']}，95 分位）")
    if tau_a is None or tau_a <= 0:
        verdict.append(f"τ_A = 0（实测），改用 edge_quantum = {quantum:.6f} 归一")
    else:
        verdict.append(f"τ_A = {tau_a:.6f}（重采样中邻接确实翻转）")
    verdict.append(f"同结构 D = {d_same:.3f}，改结构 D = {d_struct:.3f}，"
                   f"只换养育 D = {d_nurture:.3f}（比值 {ratio:.4f}）")
    if d_struct <= 3.0:
        verdict.append("结构区分力未通过：改结构没超过 3 倍噪声底")
    elif ratio >= 1.0:
        verdict.append("⚠️ 养育泄漏压倒结构效应：签名主要反映参数末态，"
                       "不是结构的函数；docs/12 §3.4 必须如实记录并给出修法")
    else:
        verdict.append("结构区分力通过，且养育泄漏小于结构效应")

    print("\n判定：" + "；".join(verdict))

    report = {
        "experiment": "e4m_calibrate_tau",
        "seed": args.seed, "M": args.M, "probes": args.probes,
        "sigma": args.sigma, "steps": args.steps,
        "n_cells": N_CELL, "d_in": D_IN, "edge_threshold": EDGE_THRESHOLD,
        "train_mse": mse,
        "tau_v": floor["tau_v"], "tau_a": tau_a, "tau_a_used": tau_a_report,
        "edge_quantum": quantum,
        "edge_counts": cal["edge_counts"], "edge_std": cal["edge_std"],
        "d_same": d_same, "d_struct": d_struct, "d_nurture": d_nurture,
        "nurture_over_struct": ratio,
        "is_changed": changed,
        "verdict": "；".join(verdict),
    }
    out = ROOT / "runs" / "e4m"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    print(f"report → {out / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
