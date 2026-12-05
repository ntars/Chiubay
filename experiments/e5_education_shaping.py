"""E5 教育环实验：父母不能传递行为。

## 目标

验证教育环的可测后果（`docs/09` §5.3 M 栏）：
    若父母只塑形不教学，则**父母无法传递任何具体行为**。
    可测：随机塑形父母（无目的）与有目的塑形父母，孩子的结构复杂度应接近
    （因为学的是环境统计，不是父母意图）。

## 用法

    python experiments/e5_education_shaping.py [--seed SEED] [--rounds ROUNDS]

## 产出

`runs/e5_education/report.json` — 随机塑形 vs 有目的塑形的结构复杂度对比。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.child.education import (
    EducationEnvironment,
    ParentShaper,
    measure_structural_complexity,
)


def run_experiment(
    seed: int = 42,
    rounds: int = 100,
    d: int = 8,
    n_probes: int = 20,
) -> dict:
    """运行 E5 实验：随机塑形 vs 有目的塑形的结构复杂度对比。

    参数：
        seed: 随机种子
        rounds: 模拟轮数（塑形步数）
        d: 维度
        n_probes: 探针数

    返回：
        实验结果字典。
    """
    rng = np.random.default_rng(seed)

    # 随机塑形父母（无目的）
    random_shaper = ParentShaper(mode="random")
    env_random = EducationEnvironment(d=d, n_probes=n_probes)

    probes_list = []
    for step in range(rounds):
        env_random = random_shaper.shape(env_random, step, rounds)
        probes_list.append(env_random.generate(seed=step))

    probes_random = np.vstack(probes_list)
    complexity_random = measure_structural_complexity(probes_random)

    # 有目的塑形父母
    purposeful_shaper = ParentShaper(mode="purposeful")
    env_purposeful = EducationEnvironment(d=d, n_probes=n_probes)

    probes_list2 = []
    for step in range(rounds):
        env_purposeful = purposeful_shaper.shape(env_purposeful, step, rounds)
        probes_list2.append(env_purposeful.generate(seed=step))

    probes_purposeful = np.vstack(probes_list2)
    complexity_purposeful = measure_structural_complexity(probes_purposeful)

    # 比较：两种塑形的结构复杂度应接近
    ratio = max(complexity_random, complexity_purposeful) / \
            max(min(complexity_random, complexity_purposeful), 1e-6)

    return {
        "complexity_random": complexity_random,
        "complexity_purposeful": complexity_purposeful,
        "ratio": ratio,
        "passed": ratio < 2.0,  # 比率应 < 2.0
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E5 教育环实验")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=100)
    args = parser.parse_args()

    results = run_experiment(seed=args.seed, rounds=args.rounds)

    # 保存结果
    output_dir = Path("runs/e5_education")
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "experiment": "E5 教育环",
        "description": "父母不能传递行为（随机塑形 vs 有目的塑形的结构复杂度）",
        "seed": args.seed,
        "rounds": args.rounds,
        **results,
    }

    report_path = output_dir / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"结果已保存到 {report_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
