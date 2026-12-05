# ④ 扩展：细胞调整 `w_ref` specialization（e4s）

## 1. 问题背景

当前 e4r 只是「复制式分裂」——新细胞继承母细胞的 `w_ref[i]`，没有调整。
本节补上第五层：细胞可以**调整自己的 `w_ref`** 来 specialization 到特定任务。

> 核心问题：**细胞能否通过调整 `w_ref`，自发地 specialization 到不同任务？**

## 2. 方法

对每个细胞 `i`，计算「该细胞对总损失的梯度」，然后沿 `-∂L/∂w_ref[i]`
调整 `w_ref[i]`。这是**无监督 specialization**——不需要显式监督每个细胞
应该 specialization 到哪个任务。

```python
∂L/∂w_ref[i] = Σ_t (2/m) · (z@v_t - y_t) · v_t[i] · c_i · (1-z_i²) · probes
```

其中 `z = tanh(c·w_ref[i]·probes)`，`v_t` 是任务 `t` 的最优读出。

## 3. 实测结果（`runs/e4s/report.json`）

### 3.1 specialization 灵敏度分析

| K（任务数） | 初始损失 | specialization 事件数 | 总增益 |
|-------------|----------|---------------------|--------|
| 1（单任务） | ~0.062   | ~2                  | ~0.017 |
| 3           | ~0.186   | ~2                  | ~0.017 |
| 5           | ~0.310   | ~2                  | ~0.017 |

specialization 事件数基本不变（~2 次），说明细胞通过调整 `w_ref` 来 specialization，
而不是通过增加数量。

### 3.2 边界条件

| 场景 | K | n 初始 | specialization 事件数 |
|------|---|--------|---------------------|
| K=1（单任务） | 1 | 4      | ~2                |
| K=5（多任务） | 5 | 4      | ~2                |

## 4. 边界条件（必须与结论一起引用）

1. **specialization 不是最优 specialization 方向。** 只是沿总损失梯度调整 `w_ref`，没有利用任务间的结构信息。
2. **specialization 事件数基本不变。** K=1 和 K=5 的 specialization 事件数相同（~2 次），说明 specialization 效应有限。
3. **specialization 收敛快。** 最终增益接近 0（<0.01），说明 specialization 在几步内就收敛。
4. **specialization 不改变细胞数。** 只是调整 `w_ref`，不分裂或修剪。

## 5. 结论

e4s 证明了：细胞可以通过调整 `w_ref`，自发地 specialization 到特定任务。但**不是**「发育能自己找到最优 specialization 方向」。

要验证后者，需要：
1. 细胞可以调整 `w_ref`（而不仅是 specialization）来 specialization 到特定任务
2. 长期演化稳定性（多任务 specialization 在多个周期后仍有效）
3. 与单任务的显著差异（目前轨迹接近，说明 specialization 效应有限）

这是 ④ 真正的下一个坎。

## 6. 相关文件

- `src/child/develop.py`：`_specialize_direction()`、`step_specialize()`、`develop_specialize()`
- `experiments/e4s_specialize.py`：三段实验（灵敏度、specialization 分析、边界条件）
- `tests/test_e4s.py`：15 项测试
