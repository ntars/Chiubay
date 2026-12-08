"""E4x 两周期实验：验证不同早期养育 → 不同成年形态，不可被后期抹平。

## 为什么必须做这个

`docs/09` 两周期命题：
    同一个初始结构，在不同养育方式下，会长成可测量的不同成年形态；
    且这种差异一旦形成，就不能被后期训练抹平。

E4x 证明了分离参数 + Hopf 阻尼可以"学习 + 非训练"共存。
现在需要验证：这个系统能否展示两周期命题？

## 判据

1. **早期差异**：不同养育 → w 和 p 的最终状态不同
2. **不可抹平**：后期相同训练后，w 和 p 的差异仍显著
3. **结构距离**：D(新结构, 旧结构) > k·τ（显著大于噪声底）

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


def make_shift(seed: int, d: int = 24, amp: float = 1.2,
               a_mat: np.ndarray = None) -> np.ndarray:
    """秩 1 养育扰动。"""
    rng = np.random.default_rng(seed + 900)
    u, v = rng.normal(size=d), rng.normal(size=d)
    base = amp * np.outer(u / np.linalg.norm(u), v / np.linalg.norm(v))
    if a_mat is None:
        return base
    spec_a = float(np.max(np.abs(np.linalg.eigvals(a_mat))))
    if spec_a >= 0.88 - 1e-9:
        raise ValueError(f"不可行：spec(a)={spec_a:.4f}")
    return base


def run_two_cycle(seed: int = 42, n_cells: int = N, d: int = D,
                  t_early: int = 7000, t_late: int = 7000) -> dict:
    """运行 E4x 两周期实验。

    周期一（早期）：不同养育方式
    周期二（晚期）：相同训练

    关键设计：p 的旋转方向 = w[:, i]（第 i 列的已学习参数），
    所以不同养育 → 不同 w → 不同 p 动态。
    """
    rng = np.random.default_rng(seed)

    # 环境动力学矩阵（相同）
    a_mat = make_env(seed + 1, d)

    # 两种不同的养育方式（周期一）
    shift_A = make_shift(seed + 10, d, a_mat=a_mat)
    shift_B = make_shift(seed + 20, d, a_mat=a_mat)

    # 相同的初始结构
    w_A = rng.normal(size=(n_cells, d)) * 0.05
    p_A = rng.normal(size=(n_cells, d)) * 0.05

    w_B = w_A.copy()
    p_B = p_A.copy()

    eta = 0.30
    kappa = 0.5
    R = 1.0

    def compute_dp(w, p, M):
        """计算 p 的更新（依赖 w，携带环境信息）。

        对于每个细胞 i：
            coupled[i] = Σ_j M[i,j] * w[j]  （非对称耦合的已学习参数）
            dp[i] = coupled[i] / |coupled[i]| * (R² - |p[i]|²)  （Hopf 阻尼）
        """
        dp = np.zeros((n_cells, d))
        for i in range(n_cells):
            coupled = np.zeros(d)
            for j in range(n_cells):
                if M[i, j] > 0:
                    coupled += w[j].copy()  # (d,) — 第 j 行的已学习参数
            norm_c = float(np.linalg.norm(coupled)) + 1e-12
            radial_damping = R * R - float(np.linalg.norm(p[i]) ** 2)
            dp[i] = (coupled / norm_c) * radial_damping
        return dp

    # 非对称耦合矩阵（循环移位）
    M = np.zeros((n_cells, n_cells))
    for i in range(n_cells):
        M[i, (i + 1) % n_cells] = 1.0

    eta = 0.30
    kappa = 0.5
    R = 1.0
    x_A = rng.normal(size=d)
    x_B = x_A.copy()  # 相同初始状态

    for t in range(t_early):
        # 环境演化（A 有养育，B 有不同养育）
        xn_A = (a_mat + shift_A) @ x_A + 0.05 * rng.normal(size=d)
        xn_B = (a_mat + shift_B) @ x_B + 0.05 * rng.normal(size=d)

        # w 的 LMS 学习
        err_A = xn_A[:n_cells] - w_A @ x_A
        dw_A = eta * (err_A[:, None] * x_A[None, :]) / max(float(x_A @ x_A), 1e-6)

        err_B = xn_B[:n_cells] - w_B @ x_B
        dw_B = eta * (err_B[:, None] * x_B[None, :]) / max(float(x_B @ x_B), 1e-6)

        # p 的 Hopf 型非对称耦合旋转（依赖 w，携带环境信息）
        dp_A = compute_dp(w_A, p_A, M)
        dp_B = compute_dp(w_B, p_B, M)

        # 更新参数
        w_A = w_A + dw_A
        p_A = p_A + kappa * dp_A

        w_B = w_B + dw_B
        p_B = p_B + kappa * dp_B

        # 数值保护
        if np.linalg.norm(x_A) > 1e6:
            x_A = rng.normal(size=d)
        if np.linalg.norm(x_B) > 1e6:
            x_B = rng.normal(size=d)

    # ========== 周期二：相同训练 ==========
    x_A = rng.normal(size=d)
    x_B = x_A.copy()  # 相同初始状态

    for t in range(t_late):
        # 环境演化（相同，无养育）
        xn_A = a_mat @ x_A + 0.05 * rng.normal(size=d)
        xn_B = a_mat @ x_B + 0.05 * rng.normal(size=d)

        # w 的 LMS 学习
        err_A = xn_A[:n_cells] - w_A @ x_A
        dw_A = eta * (err_A[:, None] * x_A[None, :]) / max(float(x_A @ x_A), 1e-6)

        err_B = xn_B[:n_cells] - w_B @ x_B
        dw_B = eta * (err_B[:, None] * x_B[None, :]) / max(float(x_B @ x_B), 1e-6)

        # p 的 Hopf 型非对称耦合旋转（依赖 w，携带环境信息）
        dp_A = compute_dp(w_A, p_A, M)
        dp_B = compute_dp(w_B, p_B, M)

        # 更新参数
        w_A = w_A + dw_A
        p_A = p_A + kappa * dp_A

        w_B = w_B + dw_B
        p_B = p_B + kappa * dp_B

        # 数值保护
        if np.linalg.norm(x_A) > 1e6:
            x_A = rng.normal(size=d)
        if np.linalg.norm(x_B) > 1e6:
            x_B = rng.normal(size=d)

    # ========== 测量结果 ==========
    # w 的差异（周期一结束后）
    diff_w = float(np.linalg.norm(w_A - w_B))

    # p 的差异（周期一结束后）
    diff_p = float(np.linalg.norm(p_A - p_B))

    # 最终 MSE（周期二结束后）
    x_sample = rng.normal(size=d)
    final_mse_A = float(np.mean(((a_mat @ x_sample)[:n_cells] - w_A @ x_sample) ** 2))
    final_mse_B = float(np.mean(((a_mat @ x_sample)[:n_cells] - w_B @ x_sample) ** 2))

    # 最终非对称度（用联合系统雅可比）
    def compute_asymmetry(wf, pf):
        """计算联合系统的雅可比非对称度（简化版）。"""
        P = pf.reshape(n_cells, d)

        asym = 0.0
        eps = 1e-5

        for j in range(n_cells):
            perturb = np.zeros((n_cells, d))
            perturb[j] = np.eye(d)[0] * eps

            P_plus = P + perturb
            P_minus = P - perturb

            # 计算旋转场的变化（只考虑 p_j[0] 的扰动）
            delta_field = np.zeros((n_cells, d))

            for i in range(n_cells):
                # 原始耦合场（依赖 w）
                coupled_orig = np.zeros(d)
                for k in range(n_cells):
                    if M[i, k] > 0:
                        coupled_orig += wf[k].copy()

                norm_orig = float(np.linalg.norm(coupled_orig)) + 1e-12
                radial_orig = R * R - float(np.linalg.norm(P[i]) ** 2)

                # 扰动后的耦合场（w 不变，只有 p 变了）
                coupled_plus = np.zeros(d)
                for k in range(n_cells):
                    if M[i, k] > 0:
                        coupled_plus += wf[k].copy()

                norm_plus = float(np.linalg.norm(coupled_plus)) + 1e-12
                radial_plus = R * R - float(np.linalg.norm(P_plus[i]) ** 2)

                coupled_minus = np.zeros(d)
                for k in range(n_cells):
                    if M[i, k] > 0:
                        coupled_minus += wf[k].copy()

                norm_minus = float(np.linalg.norm(coupled_minus)) + 1e-12
                radial_minus = R * R - float(np.linalg.norm(P_minus[i]) ** 2)

                field_plus = (coupled_plus / norm_plus) * radial_plus
                field_minus = (coupled_minus / norm_minus) * radial_minus

                delta_field[i] = (field_plus - field_minus) / (2 * eps)

            asym += float(np.linalg.norm(delta_field))

        return asym

    asym_A = compute_asymmetry(w_A, p_A)
    asym_B = compute_asymmetry(w_B, p_B)

    return {
        "diff_w": diff_w,
        "diff_p": diff_p,
        "final_mse_A": final_mse_A,
        "final_mse_B": final_mse_B,
        "asymmetry_A": asym_A,
        "asymmetry_B": asym_B,
    }


def main() -> None:
    result = run_two_cycle(seed=42)

    print("=" * 70)
    print("E4x 两周期实验：不同早期养育 → 不同成年形态，不可被后期抹平？")
    print("=" * 70)
    print()
    print(f"w 差异（周期一结束后）: {result['diff_w']:.4f}")
    print(f"p 差异（周期一结束后）: {result['diff_p']:.4f}")
    print(f"最终 MSE (A): {result['final_mse_A']:.6f}")
    print(f"最终 MSE (B): {result['final_mse_B']:.6f}")
    print(f"非对称度 (A): {result['asymmetry_A']:.2e}")
    print(f"非对称度 (B): {result['asymmetry_B']:.2e}")
    print()

    if result['diff_w'] > 0.1:
        print("w 差异显著 ✓ — 不同养育导致不同的 w 状态")
    else:
        print(f"w 差异不显著 ({result['diff_w']:.4f}) — 可能是训练抹平了差异")

    if result['diff_p'] > 0.1:
        print("p 差异显著 ✓ — 不同养育导致不同的 p 状态")
    else:
        print(f"p 差异不显著 ({result['diff_p']:.4f}) — 可能是训练抹平了差异")

    # 保存结果
    output_dir = Path("runs/e4x_two_cycle")
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "experiment": "E4x 两周期实验",
        **result,
    }

    report_path = output_dir / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n结果已保存到 {report_path}")


if __name__ == "__main__":
    main()
