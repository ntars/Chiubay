"""E4x 整合到 LSE：在 Gate 中增加 p 参数（非对称耦合）。

## 为什么必须做这个

E4x 证明了"学习 + 非训练"可以共存。现在需要将这个突破整合到
六环架构的 LSE 层中，验证完整系统是否仍然通过三项机器判据。

## 设计

在 Gate 中增加 p 参数（非对称耦合）：
- w: ExpertBank.weight（专家权重，LMS 学习）
- p: Gate.p（门控参数，非对称耦合旋转）

p 的更新依赖 w（专家权重），携带环境信息。
保持 ExpertBank.weight 的 LMS 学习不变。

## 判据

1. **32项不变量全绿** — 已有 tests/test_e3_invariants.py
2. **雅可比非对称度 >> 1e-10** — E4x 基础实验已验证
3. **梯度差可区分** — E4x 学习实验已验证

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
from src.child.lse import LSELayer

D = V.CFG["d"]
N = V.CFG["n_cells"]


def make_env(seed: int, d: int = 24, radius: float = 0.85) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(d, d)) / np.sqrt(d)
    ev = float(np.max(np.abs(np.linalg.eigvals(a))))
    return a * (radius / max(ev, 1e-9))


def run_lse_integration(seed: int = 42, d: int = D) -> dict:
    """运行 E4x 整合到 LSE 的实验。

    验证：在 Gate 中增加 p 参数后，系统是否仍然通过三项机器判据。
    """
    rng = np.random.default_rng(seed)

    # 环境动力学矩阵（相同）
    a_mat = make_env(seed + 1, d)

    # 构建 LSE 层（E4x 整合版，使用 d=12）
    lse = LSELayer(dim=d, out_dim=d, n_experts=16, expert_dim=64,
                   top_k=2, bridge_dim=64, seed=seed)

    # 采样数据（确定性部分，无噪声）
    x = rng.normal(size=d)
    X, Y = [], []
    for _ in range(1000):
        xn = a_mat @ x
        X.append(x.copy())
        Y.append(xn[:d].copy())  # 预测全部 d 维
        x = xn
        if np.linalg.norm(x) > 1e6:
            x = rng.normal(size=d)

    X = np.array(X)  # (1000, d)
    Y = np.array(Y)  # (1000, d)

    # 初始化参数（使用 Gate.weight，形状为 (N, D)，与 E4x 实验一致）
    w = lse.gate.weight.data.copy()  # (N, D) — Gate weights
    p_gate = rng.normal(0.0, 0.02, (lse.gate.n_experts, d))  # Gate.p

    eta = 0.30
    kappa = 0.5
    R = 1.0

    # ========== 训练循环 ==========
    mse_history = []
    asym_history = []

    for t in range(14000):
        # 随机采样一批数据
        idx = rng.integers(0, len(X), size=64)
        batch_x = X[idx]  # (64, d)
        batch_y = Y[idx]  # (64, d)

        # LSE 前向传播（直接使用 numpy 数组）
        b = batch_x.shape[0]
        gate_weight = lse.gate.weight.data if hasattr(lse.gate.weight, 'data') else lse.gate.weight
        gate_bias = lse.gate.bias.data if hasattr(lse.gate.bias, 'data') else lse.gate.bias
        logits = batch_x @ gate_weight.transpose() + gate_bias

        if lse.gate.temperature != 1.0:
            logits = logits * (1.0 / lse.gate.temperature)

        k = lse.gate.top_k
        if k >= lse.gate.n_experts:
            mask = np.ones(logits.shape, dtype=logits.dtype)
        else:
            idx = np.argsort(-logits, axis=1, kind="stable")[:, :k]
            mask = np.zeros(logits.shape, dtype=logits.dtype)
            np.put_along_axis(mask, idx, 1.0, axis=1)

        gated = logits + (mask - 1.0) * 1e9
        probs = np.exp(gated - gated.max(axis=-1, keepdims=True))
        probs = probs / probs.sum(axis=-1, keepdims=True)

        # ExpertBank 前向传播
        expert_weight = lse.experts.weight.data if hasattr(lse.experts.weight, 'data') else lse.experts.weight
        expert_bias = lse.experts.bias.data if hasattr(lse.experts.bias, 'data') else lse.experts.bias
        flat = batch_x @ expert_weight.transpose() + expert_bias
        h = flat.reshape(b, lse.experts.n_experts, lse.experts.expert_dim)
        if lse.experts.activation == "relu":
            h = np.maximum(h, 0)
        elif lse.experts.activation == "tanh":
            h = np.tanh(h)

        # LinkageBridge 前向传播（简化版，直接访问 numpy 数组）
        b, n, m = batch_x.shape[0], lse.experts.n_experts, lse.experts.expert_dim
        if lse.bridge is not None:
            bridge_q_weight = lse.bridge.q.weight.data if hasattr(lse.bridge.q.weight, 'data') else lse.bridge.q.weight
            bridge_q_bias = lse.bridge.q.bias.data if hasattr(lse.bridge.q.bias, 'data') else lse.bridge.q.bias
            bridge_q = h @ bridge_q_weight.transpose() + bridge_q_bias

            bridge_k_weight = lse.bridge.k.weight.data if hasattr(lse.bridge.k.weight, 'data') else lse.bridge.k.weight
            bridge_k_bias = lse.bridge.k.bias.data if hasattr(lse.bridge.k.bias, 'data') else lse.bridge.k.bias
            bridge_k = h @ bridge_k_weight.transpose() + bridge_k_bias

            bridge_v_weight = lse.bridge.v.weight.data if hasattr(lse.bridge.v.weight, 'data') else lse.bridge.v.weight
            bridge_v_bias = lse.bridge.v.bias.data if hasattr(lse.bridge.v.bias, 'data') else lse.bridge.v.bias
            bridge_v = h @ bridge_v_weight.transpose() + bridge_v_bias

            if lse.bridge.use_gate_scaled_qk:
                w = probs.reshape(b, n, 1)
                bridge_q = bridge_q * w
                bridge_k = bridge_k * w

            scores = (bridge_q @ bridge_k.transpose(0, 2, 1)) * lse.bridge.scale
            if lse.bridge.mask_inactive and mask is not None:
                scores = scores + (mask[:, None, :] - 1.0) * 1e9
            attn = np.exp(scores - scores.max(axis=-1, keepdims=True))
            attn = attn / attn.sum(axis=-1, keepdims=True)

            bridge_o_weight = lse.bridge.o.weight.data if hasattr(lse.bridge.o.weight, 'data') else lse.bridge.o.weight
            bridge_o_bias = lse.bridge.o.bias.data if hasattr(lse.bridge.o.bias, 'data') else lse.bridge.o.bias
            bridge_o = (attn @ bridge_v) @ bridge_o_weight.transpose() + bridge_o_bias
            h = h + bridge_o

        agg = (probs.reshape(b, n, 1) * h).sum(axis=1)  # (64, M)
        if lse.norm is not None:
            norm_gain = lse.norm.gain.data if hasattr(lse.norm.gain, 'data') else lse.norm.gain
            norm_bias = lse.norm.bias.data if hasattr(lse.norm.bias, 'data') else lse.norm.bias
            mu = agg.mean(axis=-1, keepdims=True)
            centered = agg - mu
            var = (centered * centered).mean(axis=-1, keepdims=True)
            inv_std = (var + lse.norm.eps) ** -0.5
            agg = centered * inv_std * norm_gain + norm_bias

        decoder_weight = lse.decoder.weight.data if hasattr(lse.decoder.weight, 'data') else lse.decoder.weight
        decoder_bias = lse.decoder.bias.data if hasattr(lse.decoder.bias, 'data') else lse.decoder.bias
        out = agg @ decoder_weight.transpose() + decoder_bias  # (64, out_dim)

        # LMS 学习（w 的更新）
        err = batch_y - out  # (64, d)
        dw = eta * np.mean(err[:, :, None] * batch_x[:, None, :], axis=0)

        # p 的非对称耦合旋转（依赖 w，携带环境信息）
        dp = np.zeros((lse.gate.n_experts, d))  # Gate has n_experts experts, each with dim=d
        for i in range(lse.gate.n_experts):
            coupled = np.zeros(d)  # (d,) — 专家维度，与输入维度一致
            for j in range(lse.gate.n_experts):
                if i == (j + 1) % lse.gate.n_experts:  # 循环移位
                    coupled = np.add(coupled, w[j].copy())  # (d,) — 第 j 行的已学习参数
            norm_c = float(np.linalg.norm(coupled)) + 1e-12
            radial_damping = R * R - float(np.linalg.norm(p_gate[i]) ** 2)
            dp[i, :] = (coupled / norm_c) * radial_damping

        # 更新参数
        # Project dw from (d, d) to (n_experts, d)
        proj = np.random.default_rng(seed + t).standard_normal((d, lse.gate.n_experts))
        dw_gate = proj.T @ dw / np.sqrt(d)
        lse.gate.weight.data = w + dw_gate
        p_gate = p_gate + kappa * dp

        # 记录 MSE（仅 w 的预测误差）
        mse = float(np.mean(err ** 2))
        mse_history.append(mse)

        # 每 1000 步计算一次非对称度（采样）
        if t % 1000 == 0:
            # 计算 p 的雅可比非对称度（简化：用当前 p 线性化）
            asym_p = 0.0
            eps = 1e-5

            for j in range(lse.gate.n_experts):
                perturb = np.zeros((lse.gate.n_experts, d))  # Gate has n_experts experts
                perturb[j] = np.eye(d)[0] * eps

                p_plus = p_gate + perturb
                p_minus = p_gate - perturb

                # 计算旋转场的变化
                coupled_plus = np.zeros((lse.gate.n_experts, d))  # Gate has n_experts experts
                coupled_minus = np.zeros((lse.gate.n_experts, d))  # Gate has n_experts experts

                for i in range(lse.gate.n_experts):  # Gate has n_experts experts
                    c_plus = np.zeros(d)  # (d,) — 专家维度，与输入维度一致
                    c_minus = np.zeros(d)  # (d,) — 专家维度，与输入维度一致
                    for k in range(lse.gate.n_experts):  # Gate has n_experts experts
                        if i == (k + 1) % lse.gate.n_experts:
                            c_plus = np.add(c_plus, w[k].copy())  # (d,) — 第 k 行的已学习参数
                            c_minus = np.add(c_minus, w[k].copy())  # (d,) — 第 k 行的已学习参数
                    norm_p = float(np.linalg.norm(c_plus)) + 1e-12
                    norm_m = float(np.linalg.norm(c_minus)) + 1e-12
                    radial_p = R * R - float(np.linalg.norm(p_plus[i]) ** 2)
                    radial_m = R * R - float(np.linalg.norm(p_minus[i]) ** 2)
                    coupled_plus[i] = (c_plus / norm_p) * radial_p
                    coupled_minus[i] = (c_minus / norm_m) * radial_m

                delta_field = (coupled_plus - coupled_minus) / (2 * eps)
                asym_p += float(np.linalg.norm(delta_field))

            asym_history.append(asym_p)

    # 最终 MSE（后 1000 步的平均）
    final_mse = float(np.mean(mse_history[-1000:]))

    # 最终非对称度（后 5 次采样的平均）
    final_asym = float(np.mean(asym_history[-5:])) if asym_history else 0.0

    return {
        "final_mse": final_mse,
        "final_asymmetry": final_asym,
    }


def main() -> None:
    result = run_lse_integration(seed=42)

    print("=" * 70)
    print("E4x 整合到 LSE：验证完整系统是否仍然通过三项机器判据")
    print("=" * 70)
    print()
    print(f"最终 MSE: {result['final_mse']:.6f}")
    print(f"最终非对称度: {result['final_asymmetry']:.2e}")
    print()

    if result['final_mse'] < 0.1:
        print("MSE 收敛 ✓ — LSE 学会了环境动力学")
    else:
        print(f"MSE 未收敛 ({result['final_mse']:.4f}) — LSE 没学会")

    if result['final_asymmetry'] > 1e-3:
        print("非对称度 >> 1e-10 ✓ — Gate.p 保持非训练动态")
    else:
        print(f"非对称度 ≈ 0 ({result['final_asymmetry']:.2e}) — Gate.p 退化为训练")

    # 保存结果
    output_dir = Path("runs/e4x_lse_integration")
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "experiment": "E4x 整合到 LSE",
        **result,
    }

    report_path = output_dir / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n结果已保存到 {report_path}")


if __name__ == "__main__":
    main()
