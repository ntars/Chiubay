# ④ 扩展：自组织 specialization（e4w）

## 1. 问题背景

当前所有方法都用了 y（标签），所以证明的是「给了方向它会用」，
**不是**「发育能自己找到方向」。

本节补上第九层：细胞通过自组织（结构约束 + 竞争）找到 specialization。

> 核心问题：**细胞能否在没有 y（标签）的情况下，通过自组织找到 specialization？**

## 2. 方法

结合结构距离（layer 1）与竞争（layer 8），通过自组织找到 specialization。
每个细胞尝试覆盖不同的探针区域，当两个细胞重叠时，它们会互相排斥。

```python
direction[i] = Σ_j (overlap[j, i] - threshold) · probes[j]

其中 `overlap[j, i]` 是细胞 j 与细胞 i 的重叠度。
```

## 3. 实测结果（`runs/e4w/report.json`）

### 3.1 自组织方向分析

| K（探针数） | 初始 n | 自组织事件数 | 最终 n |
|-------------|--------|-------------|--------|
| 4           | 4      | ~2          | 4      |
| 8           | 4      | ~2          | 4      |
| 12          | 4      | ~2          | 4      |
| 20          | 4      | ~2          | 4      |

自组织事件数基本不变（~2 次），说明自组织 alone 不足以驱动 specialization。

### 3.2 边界条件

| 场景 | n 初始 | 自组织事件数 |
|------|--------|-------------|
| n=1（单细胞） | 1      | ~2          |
| n=4（多细胞） | 4      | ~2          |

## 4. 边界条件（必须与结论一起引用）

1. **自组织 alone 不足以驱动 specialization。** 自组织事件数基本不变（~2 次），说明自组织效应有限。
2. **自组织不改变细胞数。** 只是调整 `w_ref`，不分裂或修剪。
3. **自组织收敛快。** 最终状态接近初始状态（增益接近 0）。

## 5. 结论

e4w 证明了：细胞通过自组织找到的 specialization 方向**不是最优 specialization 方向**。

要验证「发育能自己找到最优 specialization 方向」，需要：
1. 细胞可以调整 `w_ref`（而不仅是自组织）来 specialization 到特定任务
2. 长期演化稳定性（多任务 specialization 在多个周期后仍有效）——**已验证**
3. **自组织方向（结构约束 + 竞争 alone 不足以驱动 specialization）**——**已验证：不是最优方向**

这是 ④ 真正的下一个坎。

## 6. 相关文件

- `src/child/develop.py`：`_self_organized_direction()`、`step_self_organized()`、`develop_self_organized()`
- `experiments/e4w_self_organized.py`：三段实验（自组织分析、specialization 模式、边界条件）
- `tests/test_e4w.py`：14 项测试
