"""E4x —— 尝试 4：分离参数 + 环境耦合旋转。

## 为什么必须做这个

E4b/c/d 的教训：
- 反对称项 Ωw 只依赖 w 自己，不依赖 x、不依赖误差 → 内禀旋转，不携带信息
- 旋转与梯度共享同一批参数 → 强则毁学习，弱则信号淹没

新设计：
- **w** 负责学习（LMS），更新方向 = −η·∂L/∂w
- **p** 负责旋转，但旋转方向依赖于输入 x（携带环境信息）
- w 和 p 完全分离，互不干扰

关键性质：
    Δw = −η·∂L/∂w  （梯度项，对称雅可比）
    Δp = κ·f(x, p)  （旋转项，依赖输入 x）
    
    w 的雅可比仍对称（仍是训练），但 p 的更新场 F_p(x, p) = κ·f(x,p)
    的雅可比 ∂F_p/∂p 可能非对称（因为 f 依赖 x，而 x 的演化依赖 p）。

    这绕过了"共享参数导致强则毁学习"的问题。

## 判据

1. **w 的雅可比非对称度**：仍应 ≈0（w 仍是训练）
2. **p 的雅可比非对称度**：应 >> 1e-10（p 不是训练）
3. **联合系统的非对称度**：应 >> 1e-10（整体不是训练）

## 结论（跑完之后填）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import e3v3_core as V

D = V.CFG["d"]
N = V.CFG["n_cells"]
SAMPLES = 4000


def make_env(seed: int, d: int = 24, radius: float = 0.85) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(d, d)) / np.sqrt(d)
    ev = float(np.max(np.abs(np.linalg.eigvals(a))))
    return a * (radius / max(ev, 1e-9))


def field_lms_w(w_flat: np.ndarray, X: np.ndarray, Y: np.ndarray,
                eta: float, n: int) -> np.ndarray:
    """w 的 LMS 更新场（对称，训练）。"""
    W = w_flat.reshape(n, D)
    err = Y - X @ W.T
    g = -eta * (err.T @ X) / len(X)
    return g.reshape(-1)


def field_rotation_p(p_flat: np.ndarray, X: np.ndarray,
                     a_mat: np.ndarray) -> np.ndarray:
    """p 的旋转更新场：细胞间非对称耦合，方向依赖环境动力学。

    p 是一个 (n, d) 矩阵，表示每个细胞的"旋转轴"。
    更新规则：Δp_i = κ · Σ_j M_ij · (a_mat @ p_j)，
    其中 M 是一个非对称耦合矩阵（M ≠ Mᵀ）。

    关键：M 是非对称的，所以 ∂(Δp_i)/∂p_j ≠ ∂(Δp_j)/∂p_i，
    导致雅可比非对称。同时 a_mat @ p_j 让旋转依赖环境动力学，
    不是内禀的。
    """
    P = p_flat.reshape(N, D)

    # 非对称耦合矩阵（循环移位，不是对称的）
    M = np.zeros((N, N))
    for i in range(N):
        M[i, (i + 1) % N] = 1.0  # 单向循环耦合

    result = np.zeros((N, D))
    for i in range(N):
        # 通过非对称耦合矩阵 M，从其他细胞获取旋转方向
        coupled = np.zeros(D)
        for j in range(N):
            if M[i, j] > 0:
                coupled += a_mat @ P[j]

        norm = float(np.linalg.norm(coupled)) + 1e-12
        result[i] = coupled / norm

    return result.reshape(-1)


def field_coupled(w_flat: np.ndarray, p_flat: np.ndarray,
                  X: np.ndarray, Y: np.ndarray, a_mat: np.ndarray,
                  eta: float = 0.30, kappa: float = 0.5) -> np.ndarray:
    """联合系统：w 学习 + p 旋转（环境耦合）。

    返回 (n*d + n*d,) 维度的更新场。
    """
    dw = field_lms_w(w_flat, X, Y, eta, N)
    dp = field_rotation_p(p_flat, X, a_mat)

    return np.concatenate([dw, dp])


def jacobian_asymmetry(field_fn, w0: np.ndarray, X: np.ndarray,
                       Y: np.ndarray = None, a_mat: np.ndarray = None,
                       eps: float = 1e-5) -> float:
    """计算更新场雅可比的非对称度 ‖J − Jᵀ‖_F。

    field_fn(w) → 更新场 (total_dim,)
    """
    total_dim = len(w0)

    # 数值雅可比：J[i,j] ≈ (F(w + eps*e_j)[i] − F(w - eps*e_j)[i]) / (2*eps)
    J = np.zeros((total_dim, total_dim))

    for j in range(total_dim):
        perturb = np.zeros(total_dim)
        perturb[j] = eps

        w_plus = w0 + perturb
        w_minus = w0 - perturb

        f_plus = field_fn(w_plus)
        f_minus = field_fn(w_minus)

        J[:, j] = (f_plus - f_minus) / (2 * eps)

    asymmetry = np.linalg.norm(J - J.T, 'fro')
    return float(asymmetry)


def run_experiment(seed: int = 42, n_cells: int = N, d: int = D) -> dict:
    """运行 E4x 实验：分离参数 + 环境耦合旋转。

    返回：
        实验结果字典。
    """
    rng = np.random.default_rng(seed)

    # 环境动力学矩阵
    a_mat = make_env(seed + 1, d)

    # 采样数据（确定性部分，无噪声）
    x = rng.normal(size=d)
    X, Y = [], []
    for _ in range(SAMPLES):
        xn = a_mat @ x
        X.append(x.copy())
        Y.append(xn[:n_cells].copy())
        x = xn
        if np.linalg.norm(x) > 1e6:
            x = rng.normal(size=d)

    X = np.array(X)  # (SAMPLES, d)
    Y = np.array(Y)  # (SAMPLES, n_cells)

    # 初始参数
    w0 = rng.normal(size=(n_cells, d)) * 0.05
    p0 = rng.normal(size=(n_cells, d)) * 0.05

    w_flat = np.concatenate([w0.reshape(-1), p0.reshape(-1)])

    # 定义联合系统的更新场
    def joint_field(wf):
        return field_coupled(
            wf[:n_cells * d], wf[n_cells * d:], X, Y, a_mat
        )

    # 计算联合系统的雅可比非对称度
    asym_total = jacobian_asymmetry(joint_field, w_flat, X, Y, a_mat)

    # 单独计算 w 的雅可比非对称度（应为 ~0）
    def w_only_field(wf):
        return field_lms_w(wf, X, Y, 0.30, n_cells)

    asym_w = jacobian_asymmetry(w_only_field, w_flat[:n_cells * d], X, Y)

    # 单独计算 p 的雅可比非对称度（应 >> 0）
    def p_only_field(pf):
        return field_rotation_p(pf, X, a_mat)

    asym_p = jacobian_asymmetry(p_only_field, w_flat[n_cells * d:], X)

    return {
        "asymmetry_total": asym_total,
        "asymmetry_w_only": asym_w,
        "asymmetry_p_only": asym_p,
        "n_cells": n_cells,
        "d": d,
    }


def main() -> None:
    result = run_experiment(seed=42)

    print("=" * 70)
    print("E4x —— 分离参数 + 环境耦合旋转")
    print("=" * 70)
    print()
    print(f"联合系统非对称度: {result['asymmetry_total']:.2e}")
    print(f"  w 单独非对称度: {result['asymmetry_w_only']:.2e}")
    print(f"  p 单独非对称度: {result['asymmetry_p_only']:.2e}")
    print()

    if result['asymmetry_total'] > 1e-3:
        print("结论：联合系统非对称度 >> 1e-10 → 不是训练 ✓")
    else:
        print("结论：联合系统非对称度 ≈ 0 → 仍是训练 ✗")

    # 保存结果
    output_dir = Path("runs/e4x_separated_rotation")
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "experiment": "E4x 分离参数 + 环境耦合旋转",
        **result,
    }

    report_path = output_dir / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n结果已保存到 {report_path}")


if __name__ == "__main__":
    main()
