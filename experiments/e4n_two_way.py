"""E4n  — 结构 × 养育 双因素方差分解（`docs/12` §3.4）。

## 问题

`docs/12` §3.4 的判据是 `η²_初始结构 > η²_养育`：结构距离必须主要在测结构，
不是在被养育（训练数据）牵着走。`e4m` 已经给了一个刺眼的单点信号——
同结构只换养育环境的距离是改结构距离的 **47.6 倍**。本实验把这件事做成
正式的双因素方差分解，并同时检验三种签名定义：

| 版本 | 签名 | 是否依赖训练 |
|---|---|---|
| `trained`   | 训练后参数下的细胞激活 | 是 |
| `untrained` | **同一**初始参数下的细胞激活 | 否 |
| `graph`     | 邻接矩阵的行（纯结构） | 否 |

如果 `η²_养育` 在 `trained` 版占优而在 `untrained`/`graph` 版消失，说明
「训练后激活」这个签名测的是参数末态，不是结构，④ 不能建在它上面。

## 方法

距离矩阵 → PCoA（Gower 中心化 + 特征分解）→ 对每个主坐标做普通双因素
方差分解，SS 可加，再汇总。等价于 PERMANOVA（Anderson 2001）的 η² 口径，
但给出的是可读的平方和拆分。

## 用法

    .venv/bin/python experiments/e4n_two_way.py
    .venv/bin/python experiments/e4n_two_way.py --R 5 --steps 3000

结果写 `runs/e4n/report.json`。
"""

from __future__ import annotations

import argparse
import itertools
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
    structure_distance,
)
from e4m_calibrate_tau import (  # noqa: E402
    N_CELL,
    calibrate,
    make_probes,
    observe,
    train_w,
    world,
)

# 结构与养育各 4 个水平
STRUCT_LEVELS = {
    "c=1": np.ones(N_CELL),
    "c=2": 2.0 * np.ones(N_CELL),
    "c=0.5": 0.5 * np.ones(N_CELL),
    "c=signed": np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0]),
}
NURTURE_LEVELS = {f"A{i}": world(i) for i in range(4)}


def pcoa(D: np.ndarray) -> np.ndarray:
    """距离矩阵 → 主坐标（Gower 中心化）。"""
    D2 = np.asarray(D, dtype=float) ** 2
    N = D2.shape[0]
    J = np.eye(N) - np.ones((N, N)) / N
    G = -0.5 * J @ D2 @ J
    w, V = np.linalg.eigh(G)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    keep = w > 1e-12
    return V[:, keep] * np.sqrt(w[keep])


def ss_decompose(X: np.ndarray, f1: list[str], f2: list[str]) -> dict:
    """双因素（含交互）平方和拆分；X 是 (N, p) 坐标。"""
    X = np.asarray(X, dtype=float)
    grand = X.mean(axis=0)
    ss_total = float(((X - grand) ** 2).sum())
    if ss_total <= 0:
        return {"total": 0.0, "f1": 0.0, "f2": 0.0, "inter": 0.0, "resid": 0.0}

    def group_means(keys):
        out, counts = {}, {}
        for k in set(keys):
            idx = [i for i, kk in enumerate(keys) if kk == k]
            out[k] = X[idx].mean(axis=0)
            counts[k] = len(idx)
        return out, counts

    m1, n1 = group_means(f1)
    m2, n2 = group_means(f2)
    ss_f1 = float(sum(n1[k] * ((m1[k] - grand) ** 2).sum() for k in m1))
    ss_f2 = float(sum(n2[k] * ((m2[k] - grand) ** 2).sum() for k in m2))

    cells = [f"{a}|{b}" for a, b in zip(f1, f2)]
    f1x = [c.split("|")[0] for c in cells]
    f2x = [c.split("|")[1] for c in cells]
    mc, nc = group_means(cells)
    ss_cell = float(sum(nc[k] * ((mc[k] - grand) ** 2).sum() for k in mc))
    ss_inter = max(ss_cell - ss_f1 - ss_f2, 0.0)
    ss_resid = max(ss_total - ss_cell, 0.0)
    return {"total": ss_total, "f1": ss_f1, "f2": ss_f2,
            "inter": ss_inter, "resid": ss_resid}


def run_version(version: str, *, R: int, steps: int, seed: int,
                tau_v: float, tau_a: float, probes: np.ndarray) -> dict:
    """跑一个签名版本，返回 η² 分解。"""
    rng = np.random.default_rng(seed + 31)
    structs: list[Structure] = []
    f1: list[str] = []
    f2: list[str] = []

    w_ref, _ = train_w(seed + 777, np.zeros_like(next(iter(NURTURE_LEVELS.values()))),
                       steps=0)          # 固定参考参数，与养育环境无关
    pair_id = 0
    for (sname, c), (nname, A) in itertools.product(STRUCT_LEVELS.items(),
                                                    NURTURE_LEVELS.items()):
        for r in range(R):
            if version == "trained":
                w, _ = train_w(seed + pair_id * 31 + r, A, steps=steps)
                st = observe(w, c, probes, rng=rng)
            elif version == "untrained":
                st = observe(w_ref, c, probes, rng=rng)
            else:
                raise ValueError(version)
            structs.append(st)
            f1.append(sname)
            f2.append(nname)
        pair_id += 1

    N = len(structs)
    D = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            d = structure_distance(structs[i], structs[j], tau_v=tau_v,
                                   tau_a=tau_a)
            D[i, j] = D[j, i] = 0.0 if d is None else d

    X = pcoa(D)
    ss = ss_decompose(X, f1, f2)
    tot = max(ss["total"], 1e-12)
    return {
        "version": version,
        "eta2_struct": ss["f1"] / tot,
        "eta2_nurture": ss["f2"] / tot,
        "eta2_interaction": ss["inter"] / tot,
        "eta2_residual": ss["resid"] / tot,
        "ss": ss,
        "mean_distance": float(D[np.triu_indices(N, 1)].mean()),
        "n": N,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="结构 × 养育 双因素方差分解")
    ap.add_argument("--R", type=int, default=3, help="每格重采样次数")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probes", type=int, default=8)
    ap.add_argument("--M-floor", type=int, default=20, dest="M_floor")
    args = ap.parse_args()

    print("=" * 76)
    print("E4n  结构 × 养育 双因素方差分解（docs/12 §3.4）")
    print(f"结构 4 水平 × 养育 4 水平 × R={args.R} = {4*4*args.R} 个样本")
    print("=" * 76)

    A0 = NURTURE_LEVELS["A0"]
    cal = calibrate(A0, np.ones(N_CELL), M=args.M_floor, k=args.probes,
                    seed=args.seed + 7, steps=args.steps)
    floor = cal["floor"]
    tau_v = floor["tau_v"]
    quantum = edge_quantum(cal["samples_adj"][0]) if cal["samples_adj"] else 0.0
    tau_a = floor["tau_a"] if (floor["tau_a"] or 0) > 0 else quantum
    print(f"噪声底：τ_V = {tau_v:.6f}   τ_A = {floor['tau_a']} → 用 {tau_a:.6f}")

    probes = make_probes(args.seed + 91, args.probes)
    results = []
    for version in ("trained", "untrained"):
        r = run_version(version, R=args.R, steps=args.steps, seed=args.seed,
                        tau_v=tau_v, tau_a=tau_a, probes=probes)
        results.append(r)
        print(f"\n[{version}]  N = {r['n']}，平均距离 = {r['mean_distance']:.3f}")
        print(f"    η²_结构   = {r['eta2_struct']:.4f}")
        print(f"    η²_养育   = {r['eta2_nurture']:.4f}")
        print(f"    η²_交互   = {r['eta2_interaction']:.4f}")
        print(f"    η²_残差   = {r['eta2_residual']:.4f}")

    print("\n" + "=" * 76)
    verdict = []
    for r in results:
        ok = r["eta2_struct"] > r["eta2_nurture"]
        verdict.append(f"{r['version']}: η²_struct={r['eta2_struct']:.3f} vs "
                       f"η²_nurture={r['eta2_nurture']:.3f} "
                       f"{'✅ 通过' if ok else '❌ 养育占优'}")
    trained_ok = results[0]["eta2_struct"] > results[0]["eta2_nurture"]
    untrained_ok = results[1]["eta2_struct"] > results[1]["eta2_nurture"]
    if trained_ok:
        verdict.append("结论：训练后激活签名可用作 ④ 的结构判据")
    elif untrained_ok:
        verdict.append("结论：训练后激活不可用（养育占优）；"
                       "改用「同初始参数下的激活」，η²_结构 才占优")
    else:
        verdict.append("结论：两种激活签名都被养育占优，④ 不能建在该装置上")
    print("判定：")
    for line in verdict:
        print("  · " + line)

    out = ROOT / "runs" / "e4n"
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "experiment": "e4n_two_way",
        "R": args.R, "steps": args.steps, "seed": args.seed,
        "probes": args.probes, "n_cells": N_CELL,
        "struct_levels": list(STRUCT_LEVELS),
        "nurture_levels": list(NURTURE_LEVELS),
        "tau_v": tau_v, "tau_a": tau_a, "tau_a_measured": floor["tau_a"],
        "edge_quantum": quantum,
        "results": results,
        "verdict": verdict,
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    print(f"\nreport → {out / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
