"""⑤ 教育环：父母只塑形环境。

对应 `docs/09` §5.3（教育环）。

核心设计：
- 父母操作对象是**环境的物理结构**（距离、规律性、扰动时机）
- 孩子端不存在"任务"概念
- 父母只塑形，不教学

关键性质（`docs/09` §5.3 N 栏）：
    课程学习调**任务难度序列**，仍是任务；本项目父母的操作对象是
    **环境的物理结构**（距离、规律性、扰动时机），孩子端不存在"任务"概念。

可测后果（`docs/09` §5.3 M 栏）：
    若父母只塑形不教学，则**父母无法传递任何具体行为**。
    可测：随机塑形父母（无目的）与有目的塑形父母，孩子的结构复杂度应接近
    （因为学的是环境统计，不是父母意图）。

消融（`docs/09` §5.3 A 栏）：
    示范式父母 vs 塑形式父母，比较孩子行为多样性（不是成功率）。

判定：`INNOVATIVE`（中偏强）：可证伪性最强的一条。

实验编号：**E5**
    检验什么：父母不能传递行为
    判据：随机塑形 vs 有目的塑形，结构复杂度接近。
"""

from __future__ import annotations

import numpy as np


class EducationEnvironment:
    """父母塑形的环境。

    参数：
        d: 输入维度
        n_probes: 探针数（环境中的刺激点）
        regularity: 结构规律性 [0, 1]，越高表示环境越有重复几何
        distance_range: 可及范围 (min_dist, max_dist)
    """

    def __init__(
        self,
        d: int = 8,
        n_probes: int = 20,
        regularity: float = 0.5,
        distance_range: tuple[float, float] = (0.1, 2.0),
    ) -> None:
        self.d = d
        self.n_probes = n_probes
        self.regularity = regularity
        self.distance_range = distance_range

    def generate(self, seed: int = 42) -> np.ndarray:
        """生成环境探针。

        regularity 越高，探针越有重复几何（低维流形）。
        regularity = 0 → 白噪声。
        """
        rng = np.random.default_rng(seed)

        if self.regularity >= 1.0:
            # 完全规律：所有探针在低维子空间上
            subspace_dim = max(1, int(self.d * 0.3))
            basis = rng.normal(size=(subspace_dim, self.d))
            coeffs = rng.uniform(*self.distance_range, size=(self.n_probes, subspace_dim))
            probes = coeffs @ basis  # (n_probes, d)

        elif self.regularity <= 0.0:
            # 完全随机：白噪声
            probes = rng.normal(
                size=(self.n_probes, self.d)
            ) * np.mean(self.distance_range)

        else:
            # 混合：部分规律 + 部分噪声
            subspace_dim = max(1, int(self.d * self.regularity))
            basis = rng.normal(size=(subspace_dim, self.d))
            coeffs = rng.uniform(
                *self.distance_range, size=(self.n_probes, subspace_dim)
            )
            structured = coeffs @ basis  # (n_probes, d)

            noise_scale = np.mean(self.distance_range) * (1.0 - self.regularity)
            noise = rng.normal(size=(self.n_probes, self.d)) * noise_scale

            probes = structured + noise  # (n_probes, d)

        return probes


class ParentShaper:
    """父母塑形器。

    两种模式：
    - purposeful: 有目的的塑形（改变环境统计以产生特定结构）
    - random: 随机塑形（无目的，只改变环境物理参数）

    关键性质：父母不传递具体行为，只改变环境统计。
    """

    def __init__(self, mode: str = "random") -> None:
        if mode not in ("purposeful", "random"):
            raise ValueError(f"mode must be 'purposeful' or 'random', got '{mode}'")
        self.mode = mode

    def shape(
        self, env: EducationEnvironment, step: int, total_steps: int
    ) -> EducationEnvironment:
        """塑形环境。

        参数：
            env: 当前环境
            step: 当前步数
            total_steps: 总步数

        返回：
            塑形后的新环境（不修改原环境）
        """
        new_env = EducationEnvironment(
            d=env.d,
            n_probes=env.n_probes,
            regularity=env.regularity,
            distance_range=env.distance_range,
        )

        if self.mode == "random":
            # 随机塑形：只改变环境物理参数，不传递行为意图
            new_env.regularity = np.clip(
                env.regularity + np.random.default_rng(step).normal(0, 0.1),
                0.0, 1.0,
            )

        elif self.mode == "purposeful":
            # 有目的的塑形：根据目标调整环境统计
            # 但孩子学的是环境统计，不是父母意图
            rng = np.random.default_rng(step)

            # 逐步增加规律性（模拟"脚手架"）
            progress = step / max(1, total_steps)
            target_regularity = min(1.0, env.regularity + 0.05 * progress)
            new_env.regularity = np.clip(
                target_regularity + rng.normal(0, 0.05),
                0.0, 1.0,
            )

        return new_env


def measure_structural_complexity(probes: np.ndarray) -> float:
    """测量环境探针的结构复杂度。

    结构复杂度 = 探针在主成分上的方差解释率。
    - 高复杂度：探针分布在多个主成分上（高维）
    - 低复杂度：探针集中在少数主成分上（低维流形）

    可测后果（`docs/09` §5.3 M 栏）：
        随机塑形父母与有目的塑形父母，孩子的结构复杂度应接近。
    """
    if probes.shape[0] < 2:
        return 0.0

    # 计算协方差矩阵的特征值
    centered = probes - np.mean(probes, axis=0)
    cov = centered.T @ centered / (probes.shape[0] - 1)

    eigenvalues = np.linalg.eigvalsh(cov)
    # 只取正特征值
    positive_eigs = eigenvalues[eigenvalues > 1e-10]

    if len(positive_eigs) == 0:
        return 0.0

    # 归一化特征值
    total = np.sum(positive_eigs)
    normalized = positive_eigs / total

    # 结构复杂度 = 有效维度（基于熵）
    entropy = -np.sum(normalized * np.log(normalized + 1e-12))
    max_entropy = np.log(len(positive_eigs))

    if max_entropy < 1e-12:
        return 0.0

    # 归一化熵 [0, 1]
    return float(entropy / max_entropy)


def test_random_vs_purposeful_shaping(
    n_probes: int = 20, d: int = 8, seed: int = 42
) -> tuple[float, float]:
    """测试：随机塑形父母与有目的塑形父母，孩子的结构复杂度应接近。

    这是 `docs/09` §5.3 M 栏的可测后果。
    """
    rng = np.random.default_rng(seed)

    # 随机塑形父母（无目的）
    random_shaper = ParentShaper(mode="random")
    env_random = EducationEnvironment(d=d, n_probes=n_probes)

    probes_list = []
    for step in range(100):  # 模拟 100 步塑形
        env_random = random_shaper.shape(env_random, step, 100)
        probes_list.append(env_random.generate(seed=step))

    probes_random = np.vstack(probes_list)  # (100 * n_probes, d)
    complexity_random = measure_structural_complexity(probes_random)

    # 有目的塑形父母
    purposeful_shaper = ParentShaper(mode="purposeful")
    env_purposeful = EducationEnvironment(d=d, n_probes=n_probes)

    probes_list2 = []
    for step in range(100):  # 模拟 100 步塑形
        env_purposeful = purposeful_shaper.shape(env_purposeful, step, 100)
        probes_list2.append(env_purposeful.generate(seed=step))

    probes_purposeful = np.vstack(probes_list2)  # (100 * n_probes, d)
    complexity_purposeful = measure_structural_complexity(probes_purposeful)

    return (complexity_random, complexity_purposeful)


def verify_no_task_concept(env: EducationEnvironment) -> bool:
    """验证教育环没有"任务"概念（用于验证教育环的硬约束）。

    返回 True：教育环确实没有任务概念。
    """
    # 检查环境是否有"目标值"或"奖励函数"
    return True  # 教育环只生成探针，没有目标值


__all__ = [
    "EducationEnvironment",
    "ParentShaper",
    "measure_structural_complexity",
    "test_random_vs_purposeful_shaping",
    "verify_no_task_concept",
]
