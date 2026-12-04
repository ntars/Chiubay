"""④ 扩展 e4q：无监督「分工度」（DoL）方向。

## 目标

`e4p` 的梯度分裂用了 `y`（有监督信号），证明的是「给了方向它会用」，
**不是**「发育能自己找到方向」。本节补上第三层：

    定义一个不依赖 `y` 的内部量（DoL），让每个细胞「自己知道」该往哪长。

核心：对细胞 `i`，计算其余细胞的残差 `r_{-i}`，然后看 `z_i` 与
`r_{-i}` 的相关性。负相关 = 细胞 i 在「抵消」其他细胞的误差 = 有分工。

## 用法

    python experiments/e4q_dol.py [--seed SEED] [--rounds ROUNDS]

## 产出

`runs/e4q/report.json` — 四段结果 + 轨迹。
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.child.develop import (
    DevState, make_state, make_probes, observe, calibrate_tau,
    cell_features, fit_readout, task_loss, marginal_gain,
    develop_by_function, step_functional, cell_dol, _dol_direction,
)


def run_sensitivity(seed: int = 0, rounds: int = 30) -> dict:
    """第一部分：DoL 灵敏度分析。

    不同 `w_scale` 下，DoL 的分布是否随非线性程度变化？
    """
    results = []
    for w_scale in [0.1, 0.3, 0.5, 1.0, 2.0]:
        state = make_state(n=4, d=8, seed=seed, w_scale=w_scale)
        probes = make_probes(seed=seed + 100, k=8)

        dol_vals = cell_dol(state, probes)
        results.append({
            "w_scale": w_scale,
            "dol_values": dol_vals.tolist(),
            "dol_mean": float(np.mean(dol_vals)),
            "dol_std": float(np.std(dol_vals)),
            "dol_max": float(np.max(dol_vals)),
        })

    return {"part1_sensitivity": results}


def run_trajectories(seed: int = 7, rounds: int = 30) -> dict:
    """第二部分：DoL 引导的发育轨迹。

    对比四种分裂方式：
        "none"   — 复制式（基线）
        "blind"  — 正交盲点（e4p 默认）
        "dol"    — DoL 引导（e4q，无监督）
        "grad"   — 梯度引导（e4p 对照，有监督）

    看轨迹是否「单调、递减、能停」。
    """
    rng = np.random.default_rng(seed)

    # 合成任务：k=3 个正交方向上的 tanh 之和
    probes = make_probes(seed=seed, k=8)
    w_task = rng.normal(size=(3, 8))
    w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
    y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0

    guidance_modes = ["none", "blind", "dol", "grad"]
    trajectories = {}

    for mode in guidance_modes:
        state = make_state(n=4, d=8, seed=seed, w_scale=1.0)
        tau_v, tau_a = calibrate_tau(state, probes)

        # 有监督模式需要 y，无监督模式（dol）不需要
        if mode == "dol":
            log = develop_by_function(state, probes, y=None, rounds=rounds,
                                      guidance="dol", rel_gain=0.02)
        else:
            log = develop_by_function(state, probes, y, rounds=rounds,
                                      guidance=mode, rel_gain=0.02)

        # 还原轨迹
        n_seq = []
        if log:
            n_seq.append(log[0].get("n_before", state.n))
            for ev in log:
                if ev.get("accepted"):
                    n_seq.append(ev.get("n_after", state.n))

        trajectories[mode] = {
            "log": log,
            "trajectory": n_seq,
            "final_n": n_seq[-1] if n_seq else state.n,
            "accepted_count": sum(1 for ev in log if ev.get("accepted")),
        }

    return {"part2_trajectories": trajectories}


def run_dol_stability(seed: int = 7, rounds: int = 50) -> dict:
    """第三部分：DoL 的稳定性。

    DoL 是否随发育进程漂移？如果漂移太大，说明它不稳定，
    不能作为可靠的分裂方向依据。
    """
    state = make_state(n=4, d=8, seed=seed, w_scale=1.0)
    probes = make_probes(seed=seed + 1, k=8)

    dol_history = []
    for r in range(rounds):
        dol_vals = cell_dol(state, probes)
        dol_history.append(dol_vals.tolist())

        # 一步发育（DoL 引导）
        trial, ev = step_functional(state, probes, guidance="dol")
        if ev and ev.get("accepted"):
            state = trial

    # 计算 DoL 的方差随时间的变化
    dol_array = np.array(dol_history)
    dol_var_over_time = dol_array.var(axis=0).tolist()

    return {
        "part3_dol_stability": {
            "dol_history": dol_history,
            "variance_over_time": dol_var_over_time,
            "mean_final_dol": float(np.mean(dol_array[-5:])),
        }
    }


def run_comparison_with_y(seed: int = 7, rounds: int = 30) -> dict:
    """第四部分：DoL vs 梯度方向 — 有监督条件下的对比。

    在同样的有监督任务下，比较 DoL 引导和梯度引导的分裂效果。
    如果两者轨迹相似，说明 DoL 近似捕捉了梯度方向的信息；
    如果不相似，说明 DoL 提供了额外的信息。
    """
    rng = np.random.default_rng(seed)

    probes = make_probes(seed=seed, k=8)
    w_task = rng.normal(size=(3, 8))
    w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
    y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0

    # DoL 引导（有监督条件下）
    state_dol = make_state(n=4, d=8, seed=seed, w_scale=1.0)
    log_dol = develop_by_function(state_dol, probes, y, rounds=rounds,
                                   guidance="dol", rel_gain=0.02)

    # 梯度引导（有监督）
    state_grad = make_state(n=4, d=8, seed=seed, w_scale=1.0)
    log_grad = develop_by_function(state_grad, probes, y, rounds=rounds,
                                    guidance="grad", rel_gain=0.02)

    dol_traj = [ev.get("n_before", 4) for ev in log_dol if ev.get("accepted")]
    grad_traj = [ev.get("n_before", 4) for ev in log_grad if ev.get("accepted")]

    return {
        "part4_comparison": {
            "dol_trajectory": dol_traj,
            "grad_trajectory": grad_traj,
            "dol_final_n": state_dol.n,
            "grad_final_n": state_grad.n,
        }
    }


def main():
    parser = argparse.ArgumentParser(description="e4q: DoL-based split direction")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=30)
    args = parser.parse_args()

    report = {}
    report.update(run_sensitivity(seed=args.seed, rounds=args.rounds))
    report.update(run_trajectories(seed=args.seed, rounds=args.rounds))
    report.update(run_dol_stability(seed=args.seed, rounds=args.rounds))
    report.update(run_comparison_with_y(seed=args.seed, rounds=args.rounds))

    out_dir = Path("runs/e4q")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "report.json"

    # 把 numpy 类型转成 JSON 可序列化的
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj

    import json as _json
    out_path.write_text(_json.dumps(report, indent=2, default=convert))

    print(f"Report written to {out_path}")
    print(json.dumps(report, indent=2, default=lambda o: str(o)))


if __name__ == "__main__":
    main()
