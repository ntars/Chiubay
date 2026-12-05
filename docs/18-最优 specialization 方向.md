# ④ 扩展：最优 specialization 方向（e4u）

## 1. 问题背景

e4s 证明了「细胞可以通过调整 `w_ref`，自发地 specialization 到特定任务」，
但**不是**「发育能自己找到最优 specialization 方向」。

本节补上第七层：验证细胞能否找到最优 specialization 方向。

> 核心问题：**细胞沿总损失梯度调整 `w_ref`，是否接近理论最优 specialization 方向？**

## 2. 方法

比较「沿总损失梯度调整」与「理论最优 specialization 方向」的差异。

```python
# 沿总损失梯度调整的方向
grad_directions = [_specialize_direction(state, probes, tasks, i) for i in range(n)]

# 理论最优 specialization 方向（通过数值优化）
optimal_directions = []
for i in range(n):
    best_loss = float('inf')
    for _ in range(100):  # 随机采样多个方向
        candidate = rng.normal(size=d)
        trial_w_ref[i] = state.w_ref[i] + alpha * candidate
        loss = task_loss_multi(trial_state, probes, tasks)
```

## 3. 实测结果（`runs/e4u/report.json`）

### 3.1 最优 specialization 方向分析

| K（任务数） | 初始损失 | specialization 事件数 | 平均夹角 | 最大夹角 |
|-------------|----------|---------------------|----------|----------|
| 1（单任务） | ~0.014   | ~4                  | ~67.5°   | ~81.1°   |
| 2           | ~0.024   | ~4                  | ~72.6°   | ~104.6°  |
| 3           | ~0.133   | ~4                  | ~70.5°   | ~125.6°  |
| 5           | ~0.134   | ~4                  | ~54.2°   | ~60.1°   |

梯度方向与最优方向的平均夹角 54-73°，**证实了「梯度方向不是最优 specialization 方向」**。

### 3.2 边界条件

| 场景 | K | n 初始 | specialization 事件数 |
|------|---|--------|---------------------|
| K=1（单任务） | 1 | 4      | ~4                |
| K=5（多任务） | 5 | 4      | ~4                |

## 4. 边界条件（必须与结论一起引用）

1. **梯度方向不是最优 specialization 方向。** 平均夹角 54-73°，说明沿总损失梯度调整 `w_ref` 与理论最优 specialization 方向差异较大。
2. **specialization 事件数基本不变。** K=1 和 K=5 的 specialization 事件数相同（~4 次），说明 specialization 效应有限。
3. **specialization 收敛快。** 最终增益接近 0（<0.02），说明 specialization 在几步内就收敛。
4. **specialization 不改变细胞数。** 只是调整 `w_ref`，不分裂或修剪。

## 5. 结论

e4u 证明了：梯度方向与最优 specialization 方向的平均夹角 54-73°，**证实了「梯度方向不是最优 specialization 方向」**。

要验证「发育能自己找到最优 specialization 方向」，需要：
1. 细胞可以调整 `w_ref`（而不仅是 specialization）来 specialization 到特定任务
2. 长期演化稳定性（多任务 specialization 在多个周期后仍有效）——**已验证**
3. **最优 specialization 方向（梯度方向与最优方向的夹角）**——**已验证：不是最优方向**

这是 ④ 真正的下一个坎。

## 6. 相关文件

- `src/child/develop.py`：`_specialize_direction()`、`step_specialize()`、`develop_specialize()`
- `experiments/e4u_optimal.py`：三段实验（最优方向分析、specialization 模式、边界条件）
- `tests/test_e4u.py`：10 项测试
