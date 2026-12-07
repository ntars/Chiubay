"""E2 耦合环实验：验证读写通道无 (S,A,R) 接口。

## 目标

验证耦合环的可测后果（`docs/09` §5.2 M 栏）：
    若接口真被取消，**任何需要 (S,A,R) 的算法都无法直接套用**。
    可测：尝试接入 REINFORCE 会在类型层面失败（无 action space）。

## 用法

    python experiments/e2_coupling_interface.py [--seed SEED] [--rounds ROUNDS]

## 产出

`runs/e2_coupling/report.json` — 耦合环接口验证结果。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.child.coupling import CouplingChannel


def verify_no_action_space(channel: CouplingChannel) -> dict:
    """验证耦合环没有 action space。

    参数：
        channel: 耦合通道实例

    返回：
        验证结果字典。
    """
    return {
        "has_action_space": channel.has_action_space(),
        "has_reward_function": channel.has_reward_function(),
        "has_observation_space": hasattr(channel, 'observation_space'),
    }


def verify_write_read_coupling(
    channel: CouplingChannel,
    rng: np.random.Generator,
) -> dict:
    """验证读写耦合通道的行为。

    参数：
        channel: 耦合通道实例
        rng: 随机数生成器

    返回：
        读写耦合结果字典。
    """
    n_cells = channel.n_cells
    d = channel.d

    # 生成随机预测值（写入）
    predictions = rng.normal(size=(n_cells, d))

    # 写入预测到缓冲区
    channel.write(predictions)

    # 生成随机探针（读取）
    probes = rng.normal(size=(20, d))

    # 读取探针（返回点积结果）
    read_result = channel.read(probes)

    # 验证：读取结果应该是探针与写入缓冲区的点积
    expected = probes @ channel.write_buffer.T

    # 验证读写耦合是否正确
    coupling_correct = np.allclose(read_result, expected)

    return {
        "write_shape": list(predictions.shape),
        "read_shape": list(read_result.shape),
        "coupling_correct": coupling_correct,
        "max_error": float(np.max(np.abs(read_result - expected))),
    }


def verify_reinforce_incompatibility(channel: CouplingChannel) -> dict:
    """验证 REINFORCE 无法直接接入耦合环（无 action space）。

    参数：
        channel: 耦合通道实例

    返回：
        REINFORCE 兼容性结果字典。
    """
    # 尝试获取 action space（应该失败）
    try:
        has_action = channel.has_action_space()
        action_available = not has_action  # False 表示没有 action space
    except Exception as e:
        return {
            "reinforce_compatible": False,
            "error": str(e),
        }

    return {
        "reinforce_compatible": action_available,
        "error_message": None if action_available else "No action space — REINFORCE cannot be applied directly",
    }


def run_experiment(
    seed: int = 42,
    rounds: int = 10,
    n_cells: int = 4,
    d: int = 8,
) -> dict:
    """运行 E2 实验：验证耦合环无 (S,A,R) 接口。

    参数：
        seed: 随机种子
        rounds: 模拟轮数
        n_cells: 细胞数
        d: 维度

    返回：
        实验结果字典。
    """
    rng = np.random.default_rng(seed)

    # 创建耦合通道
    channel = CouplingChannel(d=d, n_cells=n_cells)

    # 验证接口约束
    interface_check = verify_no_action_space(channel)

    # 验证读写耦合
    coupling_results = []
    for _ in range(rounds):
        result = verify_write_read_coupling(channel, rng)
        coupling_results.append(result)

    # 验证 REINFORCE 不兼容
    reinforce_check = verify_reinforce_incompatibility(channel)

    return {
        "interface_check": interface_check,
        "coupling_results": coupling_results,
        "reinforce_compatible": reinforce_check["reinforce_compatible"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E2 耦合环实验")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=10)
    args = parser.parse_args()

    results = run_experiment(seed=args.seed, rounds=args.rounds)

    # 保存结果
    output_dir = Path("runs/e2_coupling")
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "experiment": "E2 耦合环",
        "description": "验证读写通道无 (S,A,R) 接口（耦合环的硬约束）",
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
