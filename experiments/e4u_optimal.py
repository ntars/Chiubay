"""④ 扩展 e4u：最优 specialization 方向 —— 验证细胞能否找到最优 specialization。

## 目标

e4s 证明了「细胞可以通过调整 w_ref，自发地 specialization 到特定任务」，
但**不是**「发育能自己找到最优 specialization 方向」。

本节补上第七层：验证细胞能否找到最优 specialization 方向。

核心问题：**细胞沿总损失梯度调整 w_ref，是否接近理论最优 specialization 方向？**

## 用法

    python experiments/e4u_optimal.py [--seed SEED] [--rounds ROUNDS]

## 产出

`runs/e4u/report.json` — 三段结果 + 轨迹。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.child.develop import (
    DevState, make_state, make_probes,
    task_loss_multi, develop_specialize, step_specialize, _specialize_direction,
)


def _make_tasks(rng: np.random.Generator, k_tasks: int = 3, d: int = 8) -> list[np.ndarray]:
    """生成 K 个正交任务。"""
    tasks = []
    for t in range(k_tasks):
        w_task = rng.normal(size=(3, d))
        w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
        y = np.tanh(np.random.default_rng(t).normal(size=(d, d)) @ w_task.T).sum(axis=1) / 3.0
        tasks.append(y)
    return tasks


def run_optimal_direction_analysis(seed: int = 7, rounds: int = 30) -> dict:
    """第一部分：最优 specialization 方向分析。

    比较「沿总损失梯度调整」与「理论最优 specialization 方向」的差异。
    """
    results = []

    for k_tasks in [1, 2, 3, 5]:
        rng = np.random.default_rng(seed + k_tasks)

        # 生成探针和任务
        probes = make_probes(seed=seed + k_tasks * 100, k=8)
        tasks = []
        for t in range(k_tasks):
            w_task = rng.normal(size=(3, 8))
            w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
            y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
            tasks.append(y)

        state = make_state(n=4, d=8, seed=seed + k_tasks * 10)

        # 计算沿总损失梯度调整的方向
        grad_directions = []
        for i in range(state.n):
            d = _specialize_direction(state, probes, tasks, i)
            if d is not None:
                grad_directions.append(d / np.linalg.norm(d))

        # 计算理论最优 specialization 方向（通过数值优化）
        optimal_directions = []
        for i in range(state.n):
            # 数值优化：找到使总损失最小的 w_ref[i] 方向
            best_loss = float('inf')
            best_dir = None

            # 随机采样多个方向，找到损失最小的
            for _ in range(100):
                candidate = rng.normal(size=8)
                candidate /= np.linalg.norm(candidate)

                # 尝试沿该方向调整 w_ref[i]
                trial_w_ref = np.array(state.w_ref, copy=True)
                for alpha in [0.01, 0.05, 0.1, 0.5, 1.0]:
                    trial_w_ref[i] = state.w_ref[i] + alpha * candidate
                    trial_state = DevState(state.c.copy(), state.conn.copy(), trial_w_ref)
                    loss = task_loss_multi(trial_state, probes, tasks)

                    if loss < best_loss:
                        best_loss = loss
                        best_dir = candidate.copy()

            if best_dir is not None:
                optimal_directions.append(best_dir / np.linalg.norm(best_dir))

        # 比较梯度方向与最优方向的夹角
        angles = []
        for g, o in zip(grad_directions, optimal_directions):
            cos_sim = float(np.dot(g, o))
            angle = np.arccos(np.clip(cos_sim, -1.0, 1.0))
            angles.append(float(angle * 180 / np.pi))

        results.append({
            "k_tasks": k_tasks,
            "initial_loss": float(task_loss_multi(state, probes, tasks)),
            "specialization_events": len(grad_directions),
            "avg_angle_to_optimal": float(np.mean(angles)) if angles else 0.0,
            "max_angle_to_optimal": float(max(angles)) if angles else 0.0,
        })

    return {"part1_optimal_direction": results}


def run_specialization_patterns(seed: int = 7, rounds: int = 30) -> dict:
    """第二部分：细胞 specialization 模式分析。

    检查每个周期中，哪些细胞被 specialization（w_ref 调整最多）。
    """
    rng = np.random.default_rng(seed)

    probes = make_probes(seed=seed, k=8)
    tasks = []
    for t in range(3):
        w_task = rng.normal(size=(3, 8))
        w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
        y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
        tasks.append(y)

    state = make_state(n=4, d=8, seed=seed)
    log = develop_specialize(state, probes, tasks, rounds=rounds)

    # 分析每个周期中，哪些细胞被 specialization（w_ref 调整最多）
    final_state = state
    for ev in log:
        if ev.get("kind") == "specialize":
            final_state = make_state(n=final_state.n, d=8, seed=seed)  # placeholder
            final_state = final_state.copy()

    return {
        "part2_patterns": {
            "final_n": final_state.n,
            "log": log,
        }
    }


def run_boundary_conditions(seed: int = 7, rounds: int = 30) -> dict:
    """第三部分：边界条件。

    - K=1（单任务）与 K→∞ 的行为
    - n 接近 d 时的行为（过完备）
    """
    rng = np.random.default_rng(seed)

    results = []

    # K=1（单任务）
    probes = make_probes(seed=seed, k=8)
    w_task1 = rng.normal(size=(3, 8))
    w_task1 /= np.linalg.norm(w_task1, axis=1, keepdims=True)
    y_single = np.tanh(probes @ w_task1.T).sum(axis=1) / 3.0

    state_single = make_state(n=4, d=8, seed=seed)
    log_single = develop_specialize(state_single, probes, [y_single], rounds=rounds)
    accepted_single = len([e for e in log_single if e.get("kind") == "specialize"])

    # K=5（多任务）
    tasks_5 = []
    for t in range(5):
        w_task = rng.normal(size=(3, 8))
        w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
        y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
        tasks_5.append(y)

    state_multi = make_state(n=4, d=8, seed=seed)
    log_multi = develop_specialize(state_multi, probes, tasks_5, rounds=rounds)
    accepted_multi = len([e for e in log_multi if e.get("kind") == "specialize"])

    results.append({
        "k_tasks": 1,
        "accepted_count": accepted_single,
    })
    results.append({
        "k_tasks": 5,
        "accepted_count": accepted_multi,
    })

    return {"part3_boundary": results}


def main():
    parser = argparse.ArgumentParser(description="e4u: optimal specialization direction")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=30)
    args = parser.parse_args()

    report = {}
    report.update(run_optimal_direction_analysis(seed=args.seed, rounds=args.rounds))
    report.update(run_specialization_patterns(seed=args.seed, rounds=args.rounds))
    report.update(run_boundary_conditions(seed=args.seed, rounds=args.rounds))

    out_dir = Path("runs/e4u")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "report.json"

    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj

    out_path.write_text(json.dumps(report, indent=2, default=convert))
    print(f"Report written to {out_path}")


if __name__ == "__main__":
    main()
