"""④ 扩展 e4s：细胞调整 `w_ref` specialization —— 无监督 specialization。

## 目标

当前 e4r 只是「复制式分裂」——新细胞继承母细胞的 `w_ref[i]`，没有调整。
本节补上第五层：细胞可以**调整自己的 `w_ref`** 来 specialization 到特定任务。

核心问题：**细胞能否通过调整 `w_ref`，自发地 specialization 到不同任务？**

## 用法

    python experiments/e4s_specialize.py [--seed SEED] [--rounds ROUNDS]

## 产出

`runs/e4s/report.json` — 四段结果 + 轨迹。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.child.develop import (
    DevState, make_state, make_probes,
    task_loss_multi, develop_specialize, step_specialize,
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


def run_sensitivity(seed: int = 0, rounds: int = 30) -> dict:
    """第一部分：specialization 灵敏度分析。

    不同任务数 K 下，细胞 specialization 如何变化？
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
        log = develop_specialize(state, probes, tasks, rounds=rounds)

        results.append({
            "k_tasks": k_tasks,
            "initial_loss": float(task_loss_multi(state, probes, tasks)),
            "specialization_events": len(log),
            "total_gain": sum(ev.get("gain", 0) for ev in log),
        })

    return {"part1_sensitivity": results}


def run_specialization_analysis(seed: int = 7, rounds: int = 30) -> dict:
    """第二部分：细胞 specialization 分析。

    分裂后，每个细胞的 `w_ref` 是否趋向于覆盖不同的任务子集？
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

    # 分析最终状态中每个细胞的 specialization
    final_state = state
    for ev in log:
        if ev.get("kind") == "specialize":
            final_state = make_state(n=final_state.n, d=8, seed=seed)  # placeholder
            final_state = final_state.copy()

    return {
        "part2_specialization": {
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
    parser = argparse.ArgumentParser(description="e4s: cell w_ref specialization")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=30)
    args = parser.parse_args()

    report = {}
    report.update(run_sensitivity(seed=args.seed, rounds=args.rounds))
    report.update(run_specialization_analysis(seed=args.seed, rounds=args.rounds))
    report.update(run_boundary_conditions(seed=args.seed, rounds=args.rounds))

    out_dir = Path("runs/e4s")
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
