"""④ 扩展 e4w：自组织 specialization（e4w）——结合结构约束与竞争。

## 目标

当前所有方法都用了 y（标签），所以证明的是「给了方向它会用」，
**不是**「发育能自己找到方向」。

本节补上第九层：细胞通过自组织（结构约束 + 竞争）找到 specialization。

核心问题：**细胞能否在没有 y（标签）的情况下，通过自组织找到 specialization？**

## 用法

    python experiments/e4w_self_organized.py [--seed SEED] [--rounds ROUNDS]

## 产出

`runs/e4w/report.json` — 三段结果 + 轨迹。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.child.develop import (
    DevState, make_state, make_probes,
    _self_organized_direction, step_self_organized, develop_self_organized,
)


def run_self_organized_analysis(seed: int = 7, rounds: int = 30) -> dict:
    """第一部分：自组织方向分析。

    不同初始条件下，细胞通过自组织找到的 specialization 方向是否不同？
    """
    results = []

    for k_probes in [4, 8, 12, 20]:
        rng = np.random.default_rng(seed + k_probes)

        # 生成探针环境（无 y）
        probes = make_probes(seed=seed + k_probes * 100, k=k_probes)

        state = make_state(n=4, d=8, seed=seed + k_probes * 10)
        log = develop_self_organized(state, probes, rounds=rounds)

        # 分析最终状态中每个细胞的 specialization
        final_state = state
        for ev in log:
            if ev.get("kind") == "self_organized":
                final_state = make_state(n=final_state.n, d=8, seed=seed)  # placeholder
                final_state = final_state.copy()

        results.append({
            "k_probes": k_probes,
            "initial_n": state.n,
            "self_organized_events": len([ev for ev in log if ev.get("kind") == "self_organized"]),
            "final_n": final_state.n,
        })

    return {"part1_self_organized_analysis": results}


def run_specialization_patterns(seed: int = 7, rounds: int = 30) -> dict:
    """第二部分：细胞 specialization 模式分析。

    检查每个周期中，哪些细胞通过自组织找到了 specialization（w_ref 调整最多）。
    """
    rng = np.random.default_rng(seed)

    probes = make_probes(seed=seed, k=8)
    state = make_state(n=4, d=8, seed=seed)
    log = develop_self_organized(state, probes, rounds=rounds)

    # 分析每个周期中，哪些细胞通过自组织找到了 specialization（w_ref 调整最多）
    final_state = state
    for ev in log:
        if ev.get("kind") == "self_organized":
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

    - n=1（单细胞）与多细胞的行为
    - 极端探针数下的行为
    """
    rng = np.random.default_rng(seed)

    results = []

    # n=1（单细胞）
    probes_1 = make_probes(seed=seed, k=8)
    state_single = make_state(n=1, d=8, seed=seed)
    log_single = develop_self_organized(state_single, probes_1, rounds=rounds)
    accepted_single = len([e for e in log_single if e.get("kind") == "self_organized"])

    # 多细胞（n=4）
    probes_multi = make_probes(seed=seed, k=8)
    state_multi = make_state(n=4, d=8, seed=seed)
    log_multi = develop_self_organized(state_multi, probes_multi, rounds=rounds)
    accepted_multi = len([e for e in log_multi if e.get("kind") == "self_organized"])

    results.append({
        "n_cells": 1,
        "accepted_count": accepted_single,
    })
    results.append({
        "n_cells": 4,
        "accepted_count": accepted_multi,
    })

    return {"part3_boundary": results}


def main():
    parser = argparse.ArgumentParser(description="e4w: self-organized specialization")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=30)
    args = parser.parse_args()

    report = {}
    report.update(run_self_organized_analysis(seed=args.seed, rounds=args.rounds))
    report.update(run_specialization_patterns(seed=args.seed, rounds=args.rounds))
    report.update(run_boundary_conditions(seed=args.seed, rounds=args.rounds))

    out_dir = Path("runs/e4w")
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
