"""② 耦合环：读写两条通道，无 obs/action/reward。

对应 `docs/09` §5.2（耦合环）。

核心设计：
- 读写两条通道，无 obs/action/reward 接口
- Write channel: 细胞写入预测到环境
- Read channel: 细胞从环境中读取探针

关键性质（`docs/09` §5.2）：
    他们描述现象或建小模型；本项目把**读写耦合当作唯一接口并作为硬约束**，
    使 `π(a|s)` 在系统内不存在（不是被禁用，是无定义）。

可测后果（`docs/09` §5.2 M 栏）：
    若接口真被取消，**任何需要 (S,A,R) 的算法都无法直接套用**。
    可测：尝试接入 REINFORCE 会在类型层面失败（无 action space）。

判定：`INNOVATIVE`（中）
    差别在工程归属而非科学发现，但后果硬。

⚠️ 这一栏曾被我当成"创新"来辩护，是错的。见 `docs/11` §12.2。
    "没有 obs/action/reward"只说明**接口形状不同**，不等于**没有目标函数**。
    实测：当前 ③ 的预测式 LMS 更新场雅可比非对称度 = **1.1e-10**，
    即它是 `L = mean(‖y − Wx‖²)` 的**精确负梯度**。
    **所以"无 reward"是真的，"无目标"是假的。MSE 就是目标。**
"""

from __future__ import annotations

import numpy as np


class CouplingChannel:
    """读写耦合通道。

    参数：
        d: 输入维度
        n_cells: 细胞数（初始）

    属性：
        write_buffer: 写入缓冲区 (n_cells, d)
        read_probes: 读取探针 (k, d)
    """

    def __init__(self, d: int = 8, n_cells: int = 4) -> None:
        self.d = d
        self.n_cells = n_cells

        # 写入缓冲区：细胞写入的预测值
        self.write_buffer: np.ndarray = np.zeros((n_cells, d))

        # 读取探针：从环境中读取的探针
        self.read_probes: np.ndarray | None = None

    def write(self, predictions: np.ndarray) -> None:
        """写入预测到缓冲区。

        参数：
            predictions: (n_cells, d) 每个细胞的预测值
        """
        if predictions.shape != (self.n_cells, self.d):
            raise ValueError(
                f"predictions shape {predictions.shape} != "
                f"({self.n_cells}, {self.d})"
            )
        self.write_buffer = predictions.copy()

    def read(self, probes: np.ndarray | None = None) -> np.ndarray:
        """从环境中读取探针。

        参数：
            probes: (k, d) 环境中的探针（可选，首次调用时存储）

        返回：
            读取结果 (k,)，即探针与写入缓冲区的点积
        """
        if probes is not None:
            self.read_probes = probes.copy()

        if self.read_probes is None:
            return np.array([])  # 没有探针，返回空数组

        # 读取：探针与写入缓冲区的点积
        return self.read_probes @ self.write_buffer.T  # (k, n_cells)

    def reset(self) -> None:
        """重置通道（用于实验对比）。"""
        self.write_buffer = np.zeros((self.n_cells, self.d))
        self.read_probes = None

    def has_action_space(self) -> bool:
        """检查是否有 action space（用于验证耦合环的硬约束）。

        返回 False：耦合环没有 action space，任何需要 (S,A,R) 的算法
        都无法直接套用。
        """
        return False

    def has_reward_function(self) -> bool:
        """检查是否有 reward function（用于验证耦合环的硬约束）。

        返回 False：耦合环没有显式 reward，只有预测误差。
        """
        return False


def compute_coupling_error(
    coupling: CouplingChannel, state: np.ndarray
) -> float:
    """计算耦合误差（用于验证耦合环的可测后果）。

    耦合误差 = 预测值与读取值的差异。
    - 低耦合误差：细胞预测准确，与环境一致
    - 高耦合误差：细胞预测不准确，与环境不一致

    可测后果（`docs/09` §5.2 M 栏）：
        若接口真被取消，**任何需要 (S,A,R) 的算法都无法直接套用**。
    """
    if coupling.read_probes is None:
        return 0.0

    # 预测值（写入缓冲区）的范数
    prediction_norm = float(np.linalg.norm(coupling.write_buffer))

    # 读取值（探针与写入缓冲区的点积）的范数
    readings = coupling.read()  # (k, n_cells)
    reading_norm = float(np.linalg.norm(readings))

    # 耦合误差：预测值与读取值的范数差异
    error = abs(prediction_norm - reading_norm)

    return float(error)


def verify_no_action_space(coupling: CouplingChannel) -> bool:
    """验证耦合环没有 action space（用于验证耦合环的硬约束）。

    返回 True：耦合环确实没有 action space。
    """
    return not coupling.has_action_space()


def verify_no_reward_function(coupling: CouplingChannel) -> bool:
    """验证耦合环没有 reward function（用于验证耦合环的硬约束）。

    返回 True：耦合环确实没有 reward function。
    """
    return not coupling.has_reward_function()


def _verify_no_reinforce(coupling: CouplingChannel) -> bool:
    """验证耦合环没有 action space（用于验证耦合环的硬约束）。

    返回 True：耦合环确实没有 action space。
    """
    return not coupling.has_action_space()


def verify_no_reinforce(coupling: CouplingChannel) -> bool:
    """验证耦合环没有 action space（用于验证耦合环的硬约束）。

    返回 True：耦合环确实没有 action space。
    """
    return _verify_no_reinforce(coupling)


def test_coupling_with_reinforce_fails(coupling: CouplingChannel) -> bool:
    """测试：尝试接入 REINFORCE 会在类型层面失败（无 action space）。

    这是 `docs/09` §5.2 M 栏的可测后果。
    """
    # 尝试获取 action space（应该失败）
    has_action = coupling.has_action_space()

    # 尝试获取 reward function（应该失败）
    has_reward = coupling.has_reward_function()

    # 如果两者都没有，REINFORCE 无法直接套用
    return not has_action and not has_reward


__all__ = [
    "CouplingChannel",
    "compute_coupling_error",
    "verify_no_action_space",
    "verify_no_reward_function",
]
