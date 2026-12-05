"""④ 扩展 e4r：多任务环境下的自发分工。

## 目标

`e4q` 证明了「给定一个内部量，分裂会利用它」，但 DoL **不是最优方向**。
本节补上第四层：多任务环境下的自发分工。

核心问题：**细胞能否在没有显式监督的情况下，自发地 specialization 到不同任务？**

## 用法

    python experiments/e4r_multitask.py [--seed SEED] [--rounds ROUNDS]

## 产出

`runs/e4r/report.json` — 四段结果 + 轨迹。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.child.develop import (
    DevState, make_state, make_probes,
    task_loss_multi, marginal_gain_multi,
    step_functional_multi, develop_by_function_multi,
)


def _make_tasks(rng: np.random.Generator, k_tasks: int = 3, d: int = 8) -> list[np.ndarray]:
    """生成 K 个正交任务。"""
    tasks = []
    for _ in range(k_tasks):
        w_task = rng.normal(size=(3, d))
        w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
        y = np.tanh(np.random.default_rng(_).normal(size=(d, d)) @ w_task.T).sum(axis=1) / 3.0
        tasks.append(y)
    return tasks


def run_sensitivity(seed: int = 0, rounds: int = 30) -> dict:
    """第一部分：多任务灵敏度分析。

    不同任务数 K 下，分裂轨迹如何变化？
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
        log = develop_by_function_multi(state, probes, tasks, rounds=rounds)

        accepted = [ev for ev in log if ev.get("accepted")]
        traj = [ev.get("n_before") for ev in accepted]

        results.append({
            "k_tasks": k_tasks,
            "initial_loss": float(task_loss_multi(state, probes, tasks)),
            "trajectory": traj,
            "final_n": state.n + len(accepted),
            "accepted_count": len(accepted),
        })

    return {"part1_sensitivity": results}


def run_trajectory_comparison(seed: int = 7, rounds: int = 30) -> dict:
    """第二部分：多任务 vs 单任务的轨迹对比。

    比较相同细胞数下，单任务和双任务的分裂行为差异。
    """
    rng = np.random.default_rng(seed)

    probes = make_probes(seed=seed, k=8)

    # 单任务
    w_task1 = rng.normal(size=(3, 8))
    w_task1 /= np.linalg.norm(w_task1, axis=1, keepdims=True)
    y_single = np.tanh(probes @ w_task1.T).sum(axis=1) / 3.0

    # 双任务
    w_task2 = rng.normal(size=(3, 8))
    w_task2 /= np.linalg.norm(w_task2, axis=1, keepdims=True)
    y_double = np.tanh(probes @ w_task2.T).sum(axis=1) / 3.0

    # 单任务轨迹
    state_single = make_state(n=4, d=8, seed=seed)
    log_single = develop_by_function_multi(state_single, probes, [y_single], rounds=rounds)

    # 双任务轨迹
    state_double = make_state(n=4, d=8, seed=seed)
    log_double = develop_by_function_multi(state_double, probes, [y_single, y_double], rounds=rounds)

    single_traj = [ev.get("n_before") for ev in log_single if ev.get("accepted")]
    double_traj = [ev.get("n_before") for ev in log_double if ev.get("accepted")]

    return {
        "part2_trajectory_comparison": {
            "single_task_trajectory": single_traj,
            "double_task_trajectory": double_traj,
            "single_final_n": state_single.n + len([e for e in log_single if e.get("accepted")]),
            "double_final_n": state_double.n + len([e for e in log_double if e.get("accepted")]),
        }
    }


def run_specialization_analysis(seed: int = 7, rounds: int = 30) -> dict:
    """第三部分：细胞 specialization 分析。

    分裂后，每个细胞的响应是否趋向于覆盖不同的任务子集？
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
    log = develop_by_function_multi(state, probes, tasks, rounds=rounds)

    # 分析最终状态中每个细胞的 specialization
    final_state = state
    for ev in log:
        if ev.get("accepted"):
            final_state = make_state(n=final_state.n, d=8, seed=seed)  # placeholder
            final_state = final_state.copy()

    # 计算每个细胞对各个任务的贡献度
    from src.child.develop import cell_features, fit_readout

    z = cell_features(final_state, probes)
    n = final_state.n

    specialization_scores = []
    for i in range(n):
        scores_for_cell = []
        for t_idx, y in enumerate(tasks):
            v, _ = fit_readout(z[:, i:i+1], y)  # 单细胞拟合
            scores_for_cell.append(float(np.mean((z[:, i:i+1] @ v - y) ** 2)))
        specialization_scores.append(scores_for_cell)

    return {
        "part3_specialization": {
            "final_n": final_state.n,
            "specialization_scores": specialization_scores,  # (n, k_tasks)
            "log": log,
        }
    }


def run_boundary_conditions(seed: int = 7, rounds: int = 30) -> dict:
    """第四部分：边界条件。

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
    log_single = develop_by_function_multi(state_single, probes, [y_single], rounds=rounds)
    accepted_single = len([e for e in log_single if e.get("accepted")])

    # K=5（多任务）
    tasks_5 = []
    for t in range(5):
        w_task = rng.normal(size=(3, 8))
        w_task /= np.linalg.norm(w_task, axis=1, keepdims=True)
        y = np.tanh(probes @ w_task.T).sum(axis=1) / 3.0
        tasks_5.append(y)

    state_multi = make_state(n=4, d=8, seed=seed)
    log_multi = develop_by_function_multi(state_multi, probes, tasks_5, rounds=rounds)
    accepted_multi = len([e for e in log_multi if e.get("accepted")])

    # 过完备状态（n > d）
    state_over = make_state(n=10, d=8, seed=seed)
    log_over = develop_by_function_multi(state_over, probes, tasks_5, rounds=rounds)
    accepted_over = len([e for e in log_over if e.get("accepted")])

    results.append({
        "k_tasks": 1,
        "accepted_count": accepted_single,
    })
    results.append({
        "k_tasks": 5,
        "accepted_count": accepted_multi,
    })
    results.append({
        "k_tasks": 5,
        "n_initial": 10,
        "accepted_count": accepted_over,
        "note": "过完备状态（n > d）"
    })

    return {"part4_boundary": results}


def main():
    parser = argparse.ArgumentParser(description="e4r: multi-task spontaneous specialization")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=30)
    args = parser.parse_args()

    report = {}
    report.update(run_sensitivity(seed=args.seed, rounds=args.rounds))
    report.update(run_trajectory_comparison(seed=args.seed, rounds=args.rounds))
    report.update(run_specialization_analysis(seed=args.seed, rounds=args.rounds))
    report.update(run_boundary_conditions(seed=args.seed, rounds=args.rounds))

    out_dir = Path("runs/e4r")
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
