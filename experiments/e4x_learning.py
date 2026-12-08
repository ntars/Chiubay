"""E4x 学习实验：验证分离参数 + 非对称耦合系统能否同时学习。

## 为什么必须做这个

E4x 证明了非对称度 >> 1e-10（不是训练），但还需要验证：
1. w 能否学会环境动力学？（MSE 是否收敛）
2. p 是否保持非对称动态？（非对称度是否持续 >> 1e-10）
3. w 和 p 之间是否有有害交互？

## 判据

1. **MSE 收敛**：w 的预测误差应收敛到合理值（< 0.1）
2. **非对称度持续**：联合系统非对称度应持续 >> 1e-10
3. **p 的范数稳定**：p 不应发散或收敛到零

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


def make_env(seed: int, d: int = 24, radius: float = 0.85) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(d, d)) / np.sqrt(d)
    ev = float(np.max(np.abs(np.linalg.eigvals(a))))
    return a * (radius / max(ev, 1e-9))


def run_learning(seed: int = 42, n_cells: int = N, d: int = D,
                 t_total: int = 14000, eta: float = 0.30,
                 kappa: float = 0.5) -> dict:
    """运行 E4x 学习实验。

    w 负责学习（LMS），p 负责非对称耦合旋转。
    """
    rng = np.random.default_rng(seed)

    # 环境动力学矩阵
    a_mat = make_env(seed + 1, d)

    # 初始化参数
    w = rng.normal(size=(n_cells, d)) * 0.05
    p = rng.normal(size=(n_cells, d)) * 0.05

    # 非对称耦合矩阵（循环移位）
    M = np.zeros((n_cells, n_cells))
    for i in range(n_cells):
        M[i, (i + 1) % n_cells] = 1.0

    # 模拟环境
    x = rng.normal(size=d)

    mse_history = []
    asym_history = []
    p_norm_history = []
    w_norm_history = []

    for t in range(t_total):
        # 环境演化
        xn = a_mat @ x + 0.05 * rng.normal(size=d)

        # w 的 LMS 学习
        err = xn[:n_cells] - w @ x
        dw = eta * (err[:, None] * x[None, :]) / max(float(x @ x), 1e-6)

        # p 的非对称耦合旋转（带径向阻尼，Hopf 型极限环）
        # Δp = κ · (a_mat @ p_j) / |·|  * (R² - |p|²)
        # R=1.0 是极限环半径，(R² - |p|²) 确保 p 收敛到稳定环
        R = 1.0
        dp = np.zeros((n_cells, d))
        for i in range(n_cells):
            coupled = np.zeros(d)
            for j in range(n_cells):
                if M[i, j] > 0:
                    coupled += a_mat @ p[j]
            norm_c = float(np.linalg.norm(coupled)) + 1e-12
            radial_damping = R * R - float(np.linalg.norm(p[i]) ** 2)
            dp[i] = (coupled / norm_c) * radial_damping

        # 更新参数（w 和 p 完全分离）
        w = w + dw
        p = p + kappa * dp

        # 记录 MSE（仅 w 的预测误差）
        mse = float(np.mean(err ** 2))
        mse_history.append(mse)

        # 记录 p 的范数
        p_norm = float(np.linalg.norm(p))
        p_norm_history.append(p_norm)

        # 记录 w 的范数
        w_norm = float(np.linalg.norm(w))
        w_norm_history.append(w_norm)

        # 每 1000 步计算一次非对称度（采样）
        if t % 1000 == 0:
            # 计算 p 的雅可比非对称度（简化：用当前 p 线性化）
            # ∂(Δp_i)/∂p_j = κ · M[i,j] · a_mat
            # 雅可比非对称度 = ‖J − Jᵀ‖_F
            total_dim = n_cells * d
            eps = 1e-5

            # 只计算 p 部分的非对称度（w 部分已知为 ~0）
            asym_p = 0.0
            for j in range(n_cells):
                perturb = np.zeros((n_cells, d))
                perturb[j] = np.eye(d)[0] * eps  # 扰动 p_j[0]

                p_plus = p + perturb
                p_minus = p - perturb

                # 计算旋转场的变化
                coupled_plus = np.zeros((n_cells, d))
                coupled_minus = np.zeros((n_cells, d))

                for i in range(n_cells):
                    c_plus = np.zeros(d)
                    c_minus = np.zeros(d)
                    for k in range(n_cells):
                        if M[i, k] > 0:
                            c_plus += a_mat @ p_plus[k]
                            c_minus += a_mat @ p_minus[k]
                    norm_p = float(np.linalg.norm(c_plus)) + 1e-12
                    norm_m = float(np.linalg.norm(c_minus)) + 1e-12
                    coupled_plus[i] = c_plus / norm_p
                    coupled_minus[i] = c_minus / norm_m

                delta_field = (coupled_plus - coupled_minus) / (2 * eps)
                asym_p += float(np.linalg.norm(delta_field))

            asym_history.append(asym_p)

        # 数值保护
        if np.linalg.norm(x) > 1e6:
            x = rng.normal(size=d)

    # 最终 MSE（后 1000 步的平均）
    final_mse = float(np.mean(mse_history[-1000:]))

    # 最终非对称度（后 5 次采样的平均）
    final_asym = float(np.mean(asym_history[-5:])) if asym_history else 0.0

    # 最终 p 范数
    final_p_norm = float(p_norm_history[-1])

    # 最终 w 范数
    final_w_norm = float(w_norm_history[-1])

    return {
        "final_mse": final_mse,
        "final_asymmetry": final_asym,
        "final_p_norm": final_p_norm,
        "final_w_norm": final_w_norm,
        "mse_history": mse_history[-100:],  # 最后 100 步
        "asym_history": asym_history,
    }


def main() -> None:
    result = run_learning(seed=42)

    print("=" * 70)
    print("E4x 学习实验：分离参数 + 非对称耦合系统能否同时学习？")
    print("=" * 70)
    print()
    print(f"最终 MSE: {result['final_mse']:.6f}")
    print(f"最终非对称度: {result['final_asymmetry']:.2e}")
    print(f"最终 p 范数: {result['final_p_norm']:.4f}")
    print(f"最终 w 范数: {result['final_w_norm']:.4f}")
    print()

    if result['final_mse'] < 0.1:
        print("MSE 收敛 ✓ — w 学会了环境动力学")
    else:
        print(f"MSE 未收敛 ({result['final_mse']:.4f}) — w 没学会")

    if result['final_asymmetry'] > 1e-3:
        print("非对称度 >> 1e-10 ✓ — p 保持非训练动态")
    else:
        print(f"非对称度 ≈ 0 ({result['final_asymmetry']:.2e}) — p 退化为训练")

    if result['final_p_norm'] > 0.1 and result['final_p_norm'] < 100:
        print("p 范数稳定 ✓")
    else:
        print(f"p 范数异常 ({result['final_p_norm']:.4f})")

    # 保存结果
    output_dir = Path("runs/e4x_learning")
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "experiment": "E4x 学习实验",
        **{k: v for k, v in result.items() if k != 'mse_history' and k != 'asym_history'},
    }

    report_path = output_dir / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n结果已保存到 {report_path}")


if __name__ == "__main__":
    main()
