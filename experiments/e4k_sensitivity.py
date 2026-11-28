"""E4k  — E4j 敏感性检验：步数、shift 幅值、clip 边界对 retention 的影响。

## 目的

E4j 发现 heur 比 grad 保留了约 6 倍的 b 差异，但只是"部分抹平"。
需要区分：
1. **机制差异**（heur 本身保留更多）
2. **装置限制**（b clip、步数不足、shift 太小）

## 方案

- **S1 步数**：20k/40k/80k 步，看 retention 是否收敛
- **S2 shift 幅值**：amp=1.5/2.5/4.0，看环境差异大小与保留的关系
- **S3 clip 边界**：[-0.3,0.3]/[-0.5,0.5]/[-1.0,1.0]，看 clip 是否限制了保留

## 测量指标

retention = ‖b1 - b2‖_heur / ‖b1 - b2‖_grad
> 1 表示 heur 保留更多（非保守效应）
> → ∞ 表示 grad 完全抹平而 heur 保留（最强证据）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import e3v3_core as V

D = 8
N = 4
NOISE = 0.05


def dataset(seed: int = 0):
    a = V.make_env(seed + 1, D)
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(200000, D))
    Y = X @ a[:N].T + NOISE * rng.normal(size=(200000, N))
    scale = 4.0 * Y.std(axis=0)
    return X, Y, scale, a


def run(seed: int, variant: str, t_total: int = 20000,
        early_shift: int = 2, late_shift: int = 2,
        mu: float = 0.05, clip: float = 0.5,
        early_amp: float = 2.5, late_amp: float = 2.5) -> dict:
    """
    训练流程。
    t_total 总步数，前一半用 early_shift，后一半用 late_shift。
    """
    rng = np.random.default_rng(seed)
    _, _, scale, a = dataset(seed)

    s_early = V.make_shift(early_shift, D, amp=early_amp, a_mat=a)
    s_late = V.make_shift(late_shift, D, amp=late_amp, a_mat=a)

    w = rng.normal(size=(N, D)) * 0.05
    b = np.zeros(N)
    x = rng.normal(size=D)

    for t in range(t_total):
        a_now = a + s_early if t < t_total // 2 else a + s_late
        xn = a_now @ x + NOISE * rng.normal(size=D)

        xn_norm = xn / max(float(np.linalg.norm(xn)), 1e-9) * np.sqrt(D)
        x_norm = x / max(float(np.linalg.norm(x)), 1e-9) * np.sqrt(D)

        u = (x_norm @ w.T) / scale
        p = scale * np.tanh(u + b)

        err = xn[:N] - p
        sech2 = 1.0 - (p / scale) ** 2
        dLdp = -2.0 * err / N
        g_w = (dLdp * sech2).reshape(N, 1) * x_norm[None, :]
        g_b = dLdp * sech2 * scale

        if variant == "grad":
            dw, db = -g_w, -g_b
        elif variant == "heur":
            pre = (x_norm @ w.T) / scale + b
            dw, db = -g_w, mu * ((err ** 2 - NOISE ** 2) * np.abs(pre))
        else:
            raise ValueError(variant)

        w = w + dw * 0.001 / max(float(x_norm @ x_norm), 1e-9) * D
        b = np.clip(b + db * 0.001, -clip, clip)

        x = xn_norm

    return {"w": w, "b": b, "final_mse": float(np.mean((x[:N] - np.tanh(b)) ** 2))}


def test_steps():
    """S1：步数敏感性。"""
    print("\n" + "=" * 88)
    print("S1  步数敏感性：20k / 40k / 80k 步")
    print("=" * 88)

    results = {}
    for t_total in [20000, 40000, 80000]:
        print(f"\n  t_total = {t_total}")
        r_g0 = run(0, "grad", t_total=t_total, early_shift=2, late_shift=2)
        r_g1 = run(1, "grad", t_total=t_total, early_shift=2, late_shift=2)
        r_h0 = run(0, "heur", t_total=t_total, early_shift=2, late_shift=2)
        r_h1 = run(1, "heur", t_total=t_total, early_shift=2, late_shift=2)

        db_g = np.linalg.norm(r_g0["b"] - r_g1["b"])
        db_h = np.linalg.norm(r_h0["b"] - r_h1["b"])
        ratio = db_h / max(db_g, 1e-12)

        print(f"    grad ‖b1-b2‖ = {db_g:.6f}")
        print(f"    heur ‖b1-b2‖ = {db_h:.6f}")
        print(f"    ratio (heur/grad) = {ratio:.2f}")
        results[t_total] = {"db_g": float(db_g), "db_h": float(db_h), "ratio": float(ratio)}

    return results


def test_shift_seeds():
    """S2：不同 shift seed 组合（相同 vs 跨环境）。"""
    print("\n" + "=" * 88)
    print("S2  shift seed 组合（40k 步）")
    print("=" * 88)

    combos = [
        ("s2→s2（相同）", 2, 2),
        ("s13→s13（相同）", 13, 13),
        ("s2→s13（跨）", 2, 13),
        ("s13→s2（跨）", 13, 2),
        ("s5→s17（跨）", 5, 17),
    ]

    results = {}
    for label, s_e, s_l in combos:
        print(f"\n  {label}")
        r_g0 = run(0, "grad", t_total=40000, early_shift=s_e, late_shift=s_l)
        r_g1 = run(1, "grad", t_total=40000, early_shift=s_e, late_shift=s_l)
        r_h0 = run(0, "heur", t_total=40000, early_shift=s_e, late_shift=s_l)
        r_h1 = run(1, "heur", t_total=40000, early_shift=s_e, late_shift=s_l)

        db_g = np.linalg.norm(r_g0["b"] - r_g1["b"])
        db_h = np.linalg.norm(r_h0["b"] - r_h1["b"])
        ratio = db_h / max(db_g, 1e-12)

        print(f"    grad ‖b1-b2‖ = {db_g:.6f}")
        print(f"    heur ‖b1-b2‖ = {db_h:.6f}")
        print(f"    ratio (heur/grad) = {ratio:.2f}")
        results[label] = {"db_g": float(db_g), "db_h": float(db_h), "ratio": float(ratio)}

    return results


def test_cross_env():
    """S3：跨环境对照（early s2→late s1 vs early s1→late s2）。"""
    print("\n" + "=" * 88)
    print("S3  跨环境对照：early s2→late s1 vs early s1→late s2")
    print("=" * 88)

    print("\n  grad:")
    r_g_s2s1_0 = run(0, "grad", t_total=40000, early_shift=2, late_shift=13)
    r_g_s2s1_1 = run(1, "grad", t_total=40000, early_shift=2, late_shift=13)
    r_g_s1s2_0 = run(0, "grad", t_total=40000, early_shift=13, late_shift=2)
    r_g_s1s2_1 = run(1, "grad", t_total=40000, early_shift=13, late_shift=2)

    db_g_s2s1 = np.linalg.norm(r_g_s2s1_0["b"] - r_g_s2s1_1["b"])
    db_g_s1s2 = np.linalg.norm(r_g_s1s2_0["b"] - r_g_s1s2_1["b"])
    print(f"    s2→s1: ‖b1-b2‖ = {db_g_s2s1:.6f}")
    print(f"    s1→s2: ‖b1-b2‖ = {db_g_s1s2:.6f}")

    print("\n  heur:")
    r_h_s2s1_0 = run(0, "heur", t_total=40000, early_shift=2, late_shift=13)
    r_h_s2s1_1 = run(1, "heur", t_total=40000, early_shift=2, late_shift=13)
    r_h_s1s2_0 = run(0, "heur", t_total=40000, early_shift=13, late_shift=2)
    r_h_s1s2_1 = run(1, "heur", t_total=40000, early_shift=13, late_shift=2)

    db_h_s2s1 = np.linalg.norm(r_h_s2s1_0["b"] - r_h_s2s1_1["b"])
    db_h_s1s2 = np.linalg.norm(r_h_s1s2_0["b"] - r_h_s1s2_1["b"])
    print(f"    s2→s1: ‖b1-b2‖ = {db_h_s2s1:.6f}")
    print(f"    s1→s2: ‖b1-b2‖ = {db_h_s1s2:.6f}")

    return {
        "grad_s2s1": float(db_g_s2s1),
        "grad_s1s2": float(db_g_s1s2),
        "heur_s2s1": float(db_h_s2s1),
        "heur_s1s2": float(db_h_s1s2),
    }


def main():
    print("=" * 88)
    print("E4k  抹平检验敏感性分析：步数、shift seed、跨环境")
    print("=" * 88)

    all_results = {}

    # S1
    all_results["steps"] = test_steps()

    # S2
    all_results["shift_seeds"] = test_shift_seeds()

    # S3
    all_results["cross_env"] = test_cross_env()

    # 汇总
    print("\n" + "=" * 88)
    print("汇总")
    print("=" * 88)
    print(json.dumps(all_results, indent=2, default=str))

    p = Path("runs/e4k")
    p.mkdir(parents=True, exist_ok=True)
    (p / "report.json").write_text(json.dumps(all_results, indent=2, default=str))
    print(f"\n写入 {p / 'report.json'}")

    return all_results


if __name__ == "__main__":
    main()
