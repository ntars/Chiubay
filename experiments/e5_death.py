"""E5 死亡判据：细胞何时「死」？

## 目标

当前所有方法都用了 y（标签），所以证明的是「给了方向它会用」，
**不是**「发育能自己找到方向」。

本节补上 E5：死亡判据。

核心问题：**细胞何时应该「死」？**

## 用法

    python experiments/e5_death.py [--seed SEED] [--rounds ROUNDS]

## 产出

`runs/e5/report.json` — 三段结果 + 轨迹。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.child.develop import (
    DevState, make_state, make_probes,
    cell_structural_contribution, step_death, develop_death, task_loss_multi,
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


def run_death_analysis(seed: int = 7, rounds: int = 30) -> dict:
    """第一部分：死亡方向分析。

    不同任务数下，细胞的结构贡献如何变化？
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

        # 计算每个细胞的结构贡献
        contributions = []
        for i in range(state.n):
            contrib = cell_structural_contribution(state, probes, i)
            contributions.append(float(contrib))

        results.append({
            "k_tasks": k_tasks,
            "initial_loss": float(task_loss_multi(state, probes, tasks)),
            "structural_contributions": contributions,
        })

    return {"part1_death_analysis": results}


def run_specialization_patterns(seed: int = 7, rounds: int = 30) -> dict:
    """第二部分：细胞死亡模式分析。

    检查每个周期中，哪些细胞「死」了（结构贡献最低）。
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
    log = develop_death(state, probes, rounds=rounds)

    # 分析每个周期中，哪些细胞「死」了（结构贡献最低）
    final_state = state
    for ev in log:
        if ev.get("kind") == "death":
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
    log_single = develop_death(state_single, probes, rounds=rounds)
    accepted_single = len([e for e in log_single if e.get("kind") == "death"])

    # K=5（多任务）
    tasks_5 = []
    for t in range(5):
        w_task = rng.normal(size=(3, 8))
        w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
        y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
        tasks_5.append(y)

    state_multi = make_state(n=4, d=8, seed=seed)
    log_multi = develop_death(state_multi, probes, rounds=rounds)
    accepted_multi = len([e for e in log_multi if e.get("kind") == "death"])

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
    parser = argparse.ArgumentParser(description="E5: death criterion")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=30)
    args = parser.parse_args()

    report = {}
    report.update(run_death_analysis(seed=args.seed, rounds=args.rounds))
    report.update(run_specialization_patterns(seed=args.seed, rounds=args.rounds))
    report.update(run_boundary_conditions(seed=args.seed, rounds=args.rounds))

    out_dir = Path("runs/e5")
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
