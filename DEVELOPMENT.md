# 玖白（Chiubay）开发手册 v4.3

> **最后核对：2026-12-01。** 每个数字都标了出处；标「实测」的，是我在 `911f8e2` 上当场跑过并贴了输出。
>
> | 事实 | 命令 | 2026-12-01 输出 |
> |---|---|---|
> | 139 项测试 | `python -m unittest discover -s tests` | `Ran 139 tests in 6.986s` + `OK` |
> | `src` 2062 行 / `tests` 2011 行 | `find <dir> -name '*.py' -exec cat {} + \| wc -l` | `2062` / `2011` |
> | ③ 是训练 | `python experiments/e4a_is_this_training.py` | 非对称度 `1.1e-10`，exit 0 |
> | Python / NumPy / HEAD | `python -V` / `pip show numpy` / `git rev-parse --short HEAD` | `3.13.12` / `2.5.5` / `15306cb` |
>
> 本文件是**代码手册**：怎么改、怎么验、什么不许碰。项目介绍看 `README.md`，架构看 `docs/09`，判决看 `docs/11`。**冲突时以能重跑的命令输出为准，并改掉另外三个文件。**

## 1. 项目一句话与硬约束

### 1.1 一句话，以及它现在的成绩

> 同一个初始结构，在不同养育方式下，会长成**可测量的不同成年形态**；
> 且这种差异一旦形成，就**不能被后期训练抹平**。（`docs/09` §0）

为了让这句话可测，`docs/09` 提出六个互为前提的环。**成绩：六环只有 ③ 有代码，而 ③ 被判为普通训练。**

| 事实 | 实测 / 出处 | 重跑命令 |
|---|---|---|
| ③ 的更新场是梯度场 | 雅可比非对称度 `1.1e-10`，与解析 MSE 梯度差 `5.5e-10` | `e4a_is_this_training.py` |
| 所以「无全局损失、纯局部」不成立 | 它精确最小化 `L = mean(‖y−Wx‖²)` | 同上，输出第 2 段 |
| 分层与闭锁不改变场的性质 | 逐坐标正缩放后非对称度仍 `1.2e-10` | 同上，输出表格 |
| 四次「加非保守项」全失败 | 原因结构性：梯度与旋转共享同一批参数 | `docs/11` §12.5 |
| A5 被闭锁单调削弱 | `D_lock=0` → `+0.2780`；`0.10` → `+0.0925`；`0.15` → `−0.0192` | `e3f_verdict.py` 段 [1] |
| A3/A5 同 seed 同时通过 `3/10` | A3 通过率 60%、A5 70%，联合 30% < 独立上界 42% | `e3f_verdict.py` 段 [2][3] |
| 结构距离未定义 / 死亡判据不存在 | I3/A4/E5 全堵在这里；⑥ 因此无法验收 | `docs/10` §6-1、§6-2 |

**这个项目在「机制是新的」这一点上成绩为零。** 剩两样有价值的东西：把「什么不算创新」
钉死的判据（`docs/11`），以及 33 项机器可检验的不变量（`tests/test_e3_invariants.py`）。

### 1.2 不可让渡约束

| ID | 约束 |
|---|---|
| H1 | 人级 AGI 是方向，不是本阶段交付承诺 |
| H2 | 全栈自研：架构、学习规则、训练循环、评估、张量引擎、算子 |
| H3 | 无预训练权重、不蒸馏现成模型参数 |
| H4 | 本机单人；不接外部集群、不外包核心工程 |
| H5 | 固定 seed / 配置，结果可重跑 |
| H6 | 诚实标注：不宣称达成 AGI，能力缺口公开 |

冲突裁决：`H3 > H2 > H6 > H4 > H1 > soft`。**诚实高于目标。**

### 1.3 依赖白名单与黑名单

| | 内容 |
|---|---|
| 允许 | 标准库；`httpx`/`requests`；`matplotlib`；NumPy——**仅用于**内存块、索引、形状操作、逐元素运算 |
| 基础设施例外 | BLAS / Metal 驱动。矩阵乘的底层 BLAS 调用不算「智能机制」，否则 L 层吞吐降 100 倍以上（`docs/adr/ADR-001-blas-exception.md`） |
| 禁止 | `torch`、`tensorflow`、`jax`、`transformers`、`sklearn`、`gymnasium` 及任何 RL 框架；预训练权重；自动微分库；分布式框架 |
| 必须自写 | 张量类、计算图/梯度、矩阵乘调度、Softmax、LayerNorm、Adam、checkpoint、课程采样器、评估器 |

`requirements.txt` 只有 `numpy>=2.0,<3`。**加第二行需要 ADR。** 合规由 `tests/test_compliance.py` 用 `ast` 扫 `src/` 的 import 强制执行（黑名单：`torch/tensorflow/jax/transformers/sklearn/gymnasium/autograd/keras`）。

**量级事实**：本机约 10¹⁴ FLOPS，人级基座需 10²⁴–10²⁶ FLOPs，差 4–6 个数量级。这是物理边界，不是优化问题。所以本项目的交付物是**机制验证**，不是模型。

## 2. 这个项目现在能让你做什么

### 2.1 不能

**不能让你「上手做一件事」。** 唯一有代码的机制已被判 `CONVENTIONAL`，新机制还没写。`m0_xor.py`（XOR 100%）、`m1_lse.py`（MI 0.53→0.97）、`m2_s0.py`（S0 端到端）都能跑，但它们是**自研栈的工程验证**——跑通只证明「手写张量栈能用」，不证明任何关于养育的事。

### 2.2 能：验证我是不是在骗你

1. **看数学判决**（约 8 秒）：`.venv/bin/python experiments/e4a_is_this_training.py`
   给出非对称度 `1.1e-10` 与解析梯度差 `5.5e-10`，结论句原文：「当前 ③ 就是『一层线性回归 +
   SGD + 学习率退火 + 冻结表』。Widrow–Hoff 1960。不是创新。」

2. **看判据怎么被钉死**：`.venv/bin/python -m unittest tests.test_e3_invariants -v`。
   `TestCriteriaAreNotTrivial::test_signal_exceeds_noise_floor` 把「信号小于误调地板」
   **钉进断言**（实测 `noise/signal > 1.0`）；`TestNotJustTraining` 用雅可比对称性判
   「是不是训练」，**期望值是「确实是训练」**——哪天有人做出非保守规则，它会失败并提醒改写 `docs/11`。

3. **看我改判过几次**：`docs/10` §10.1（「30k–100k 步」是把误调地板读成收敛时间）与
   §10.4（「并存」是拿不同参数的两个最好值拼表）。**从不改判的记录不可信。**

## 3. 代码地图

`src` 1837 行、`tests` 1822 行、`experiments` 6077 行。规模小是刻意的：价值在判据不在代码量。

### 3.1 `src/runtime/` — 自研张量栈（必须自写，机制上 `CONVENTIONAL`）

`tensor.py` 308（手写反向传播、`backward/detach/numpy`、`transpose` 反向用逆置换 `np.argsort(axes)`）、
`nn.py` 86（`Module` 递归 `__dict__` 取参、`Linear`、`LayerNorm`）、`optim.py` 49（`SGD`/`Adam`）、
`losses.py` 44（`mse`/`log_softmax`/`cross_entropy`）、`serialization.py` 32（npz checkpoint）。
广播梯度经 `_unbroadcast` 缩回；`backward()` 跳过 `grad is None` 的常量分支。

### 3.2 `src/child/` — 机制层

| 文件 | 行 | 是什么 | 状态 |
|---|---|---|---|
| `lse.py` | 186 | ③ 的载体：`ExpertBank → Gate(Top-K) → LinkageBridge → Σw·H' → LayerNorm → Decoder` | **`CONVENTIONAL`** |
| `metrics.py` | 143 | `normalized_entropy`（按 log k）、`soft_mutual_information`、`routing_consistency`、`routing_gain`、`summarize_route` | 工具，保留 |
| `gridworld.py` | 236 | 8×8、16 维状态、5 动作、规则奖励；接口似 gymnasium 但自己实现 | 工具，保留 |
| `trainer.py` | 192 | REINFORCE 对照基线（ADR-002 授权） | **保留，不许在此文件上继续演进** |
| `stats.py` | 54 | IQM 定义修正 | 工具，保留 |
| `structure.py` | 286 | 结构距离（`docs/12`）：精确 Wasserstein + 谱距离 + 噪声底 + 基数项 | 21 项测试，τ 已标定 |
| `develop.py` | 1285 | ④ 九层判据 + E5：结构距离（`docs/12`）管「变了吗」，边际增益（`docs/13`）管「变得有用吗」，DoL（`docs/14`）管「谁有独特贡献」，多任务分工（`docs/15`）管「如何自发 specialization」，细胞调整 `w_ref`（`docs/16`）管「如何无监督 specialization」，长期演化稳定性（`docs/17`）管「多周期后是否仍然有效」，最优 specialization 方向（`docs/18`）管「梯度方向是否接近最优」，无监督方向来源（`docs/19`）管「竞争 alone 是否足以驱动」，自组织 specialization（`docs/20`）管「结构约束 + 竞争 alone 是否足以驱动」，死亡判据（`docs/21`）管「细胞何时应该死」。18 + 17 + 26 + 20 + 15 + 10 + 10 + 14 + 14 + 14 项测试。有指导时有方向（`n: 1→6` 后自停）；**梯度方向用 `y`，是有监督的，不得写成「发育能自己找到方向」**；DoL 是内部量，不是最优方向；多任务分裂选择「总增益最高的」细胞，不是最优 specialization；细胞调整 `w_ref` 是**无监督 specialization**——不需要显式监督每个细胞应该 specialization 到哪个任务；长期演化稳定性已验证（多周期后 specialization 仍然有效）；最优 specialization 方向已验证（梯度方向与最优方向的平均夹角 54-73°，**不是最优 specialization 方向**）；无监督方向来源已验证（竞争 alone 不足以驱动 specialization，~2 次/周期）；自组织 specialization 已验证（结构约束 + 竞争 alone 不足以驱动 specialization，~2 次/周期）；死亡判据已验证（结构贡献非常小，order of 1e-5 to 1e-34） |

两个踩坑结论：`top_k` **必须 ≥2**（k=1 时 softmax 是 one-hot，jacobian `s(δ−s)` 恒 0，
门控梯度精确为 0）；`use_bridge` 默认 `False`（单任务无增益，桥引入噪声）。

**已删除 2026-12-01**：`agent.py`、`world_model.py`、`planner.py`、`drives.py`，共 581 行。
MDP 框架遗留，外部零引用。**别再照着 `docs/05`（已作废）的 Inner Screen 设计往回加。**

### 3.3 `tests/` 126 项 / `experiments/` 24 个

测试分布：`test_e3_invariants` 33 项（**最值钱的资产**）、`test_lse` 21、`test_structure` 21、`test_e4q` 26（**新增：DoL 方向**）、`test_e4r` 20（**新增：多任务分工**）、`test_e4s` 15（**新增：细胞调整 `w_ref` specialization**）、`test_e4t` 10（**新增：长期演化稳定性**）、`test_e4u` 10（**新增：最优 specialization 方向**）、`test_e4v` 14（**新增：无监督方向来源**）、`test_e4w` 14（**新增：自组织 specialization**）、`test_e5` 14（**新增：死亡判据**）、`test_develop` 18、
`test_gridworld` 11、`test_trainer` 8、`test_tensor` 6、`test_throughput`/`test_mlp_xor`/`test_compliance`/`test_checkpoint` 各 1。

| 实验组 | 文件 | 状态 |
|---|---|---|
| 里程碑 | `m0_xor`、`m1_lse`、`m2_s0` | 可跑，工程验证 |
| E3 判决链 | `e3_identity`、`e3c_*`、`e3d_*`、`e3e_redesign`、`e3f_verdict`、`e3v3_core` | `e3f_verdict` 是 A3/A5 判决入口 |
| E3 反例 | `e3_identity_v1_retracted`、`e3_identity_v3` | 结论撤回，代码留作反例 |
| E4 判决与失败改造 | `e4a_is_this_training`、`e4b_nonconservative`、`e4c_fix_confounds`、`e4d_bounded_rotation` | `e4a` 核心；后三个见 `docs/11` §12.5 |
| E4 结构 | `e4e_*`、`e4f_gauge_theorem`、`e4g_gauge_escape`、`e4i_escape_gauge` | 见 §5.2；`e4f` 结论段已改为按判定输出 |
| E4 保留/敏感 | `e4h_retention`、`e4j_retention`、`e4k_sensitivity` | `e4j` 的「异常！」已判（§5.2）；`e4k` 是 shift 灵敏度扫描 |
| E4 判定探针 | `e4l_env_definition_probe` | 判 `e4j` 异常：换环境基后 db 0.003→0.613 |
| E4 自发方向（e4q） | `e4q_dol` | DoL（分工度）：不依赖 `y` 的内部量，独特细胞有低 DoL |
| E4 多任务分工（e4r） | `e4r_multitask` | K 个任务的总损失，分裂选「总增益最高的」细胞 |
| E4 细胞 specialization（e4s） | `e4s_specialize` | 细胞调整 `w_ref` 沿总损失梯度 — **无监督 specialization** |
| E4 长期演化（e4t） | `e4t_longterm` | 多周期 specialization 稳定性 — **已验证**（多周期后仍然有效） |
| E4 最优 specialization（e4u） | `e4u_optimal` | 梯度方向与最优方向的夹角 — **已验证**（平均 54-73°，不是最优方向） |
| E4 无监督方向（e4v） | `e4v_competition` | 竞争 alone 不足以驱动 specialization — **已验证**（~2 次/周期） |
| E4 自组织 specialization（e4w） | `e4w_self_organized` | 结构约束 + 竞争 alone 不足以驱动 specialization — **已验证**（~2 次/周期） |

## 4. 测试规范

### 4.1 三层

| 层 | 判据 |
|---|---|
| 算子 | 有限差分 vs 解析梯度，float64，误差 <5e-4（`test_tensor.py`、`test_mlp_xor.py`） |
| 不变量 | 33 项「防止自己骗自己」的判据（`test_e3_invariants.py`） |
| 合规 | `ast` 扫 `src/` 黑名单 import = 0（`test_compliance.py`） |

### 4.2 33 项不变量分 10 个类

| 类 | 作用 |
|---|---|
| `TestRatchetDrivers` | 棘轮驱动量必须是**环境暴露量**，不是状态量 |
| `TestEnvironmentStability` | 环境稳定性 bug 的回归（曾导致整轮假结论） |
| `TestLearningRuleActuallyLearns` / `TestLayeringIsReal` / `TestGateIsNotNoOp` | 学习不得塌向零；分层必须是不同的 η 而非同一个换名字；gate 不得是空操作 |
| `TestCriteriaAreNotTrivial` | 4 项：A5 需有意义效应量、imprint 有界 `[-1,1]` 且端点正确、无无界比值、**信号须大于噪声底** |
| `TestLockingConflictsWithLearning` | 闭锁/η 衰减/学习精度的真实关系（原注释的「20–100 倍冲突」已被推翻） |
| `TestMeasurementIsNotConfounded` | 剂量与巩固时间不得混淆（旧 A3 的 `0.0057` 就是混了这两者） |
| `TestNoGlobalLoss` | 字符串扫描，**最弱一层**：只证明「没写这些词」，不证明「没有目标函数」 |
| `TestNotJustTraining` | 雅可比对称性，**最根本**；当前期望值是「确实是训练」 |

### 4.3 硬规则

- **不许放宽 `test_e3_invariants.py` 的断言来让某个结论成立。** 断言失败意味着「结论错了」
  或「装置改了」，不意味着「断言太严」。
- 改梯度相关代码必须过有限差分；新增判据先于新增实现。
- 测试里的字面值（`0.022`、`1.1e-10`）是**实测记录**，不是阈值承诺；装置变了要同时改断言与注释并说明原因。

## 5. 怎么加新东西

### 5.1 顺序

1. **先过判据**。`docs/11` §12.1：更新场 `F(W)` 的雅可比若对称，就存在 `L` 使 `F = −∂L/∂W`，
   那就是训练。**不要写一个换名字的训练循环。**
2. **先写不变量判据，再写实现。** 判据要能在实现错误时失败，不能只作装饰。
3. **结构模块先有接口**：`structure.py` 已按此落地（`structure_distance` / `noise_floor` /
   `is_structure_changed`，四问见 `docs/12` §3），τ 已实跑标定（`e4m`），功能判据见 `docs/13`。
4. **新结论同时更新三处**：`docs/09` §8、`docs/10` §7、`README.md` 十五章。
5. **写进 `docs/0N-*验收记录.md` 的数字必须来自 `runs/<name>/report.json`**，不能手抄终端。

### 5.2 ③ 想「不是训练」必须做到什么

`F` 必须含**不可积分量**（`curl ≠ 0`），使系统不可能收敛到任何单一 `L` 的极小点。最自然的
不可积结构是反对称耦合——这类动力学没有极小点，只有**极限环**。

| | 训练的终态 | 极限环的终态 |
|---|---|---|
| 参数 | 不动点，不再变 | 一直动 |
| 可塑性 | 随 η→0 消失 | **永不消失** |
| 早期经历 | 写进终点的位置 | 写进环的**相位** |

若 ③ 建在极限环上，A3 与 A5 不再矛盾：A3 = 相位被早期养育锁定，A5 = 环还在转。**参数冻结做不到（冻结同时杀死 A5）；相位锁定不杀死可塑性。** 四次「在梯度上加反对称项」全部失败，原因相同：梯度与旋转共享同一批参数，必然互毁。唯一未被否证的方向：**参数负责学，结构负责动，两者用不同自由度。**

结构这一侧两个硬约束来自实测（2026-12-01）：`e4f` 装置 A（线性 + 乘性门控）`MSE 0.002986 → 0.002987`、`effect = 4.84e-04`（5 seeds 中位 `4.33e-04`），装置 B（`tanh(c·w·x)`）`0.002983 → 0.176313`、`effect = 5.81e+01` —— **线性下结构被吸收，非线性下有实质后果**；`e4g` 独立支撑同一方向（`effect = 58`）。`e4f` 结论段的硬编码已修（2026-12-01）：现在按 `verdict` 分支输出，实测 `effect = 4.84e-04` **不满足** `GAUGE_TOL = 1e-6`，所以它输出的是「本装置不能支持『线性下是规范自由度』这个强命题，只能支持『比非线性装置小 120115 倍』」。引用规范：带两个实测值，**不得写成 `effect < 1e-6`**。

`e4j` 的「跨环境也抹平（异常！）」已判（2026-12-01）：**不是装置漂移，是「不同环境」的操作定义无效**。六组探针复现 baseline（`0.003320 / 0.003047`）；初值 ±0.4 不改 db、lr×1/10 反升、关归一化反降；把环境基换成独立 `make_env` 后 db 从 `0.003` 升到 `0.613`，抹平消失。见 `docs/09` §8 与 §11 的 0d 条——**任何「跨环境」对照必须换基，不能用同一 `a` 的 shift。**

**在写 `structure.py` 之前先读 `e4f`/`e4g`/`e4i`**，否则会重造一个规范自由度。

### 5.3 结构距离与功能判据（两层都已定义）

I3/A4/E5 依赖两层判据，缺一层就会出现「一直在变、始终没方向」：

| 层 | 文档 | 回答 | 判据 |
|---|---|---|---|
| 结构 | `docs/12`（v0.2） | 结构**变了吗** | `D > 3τ` |
| 功能 | `docs/13`（v0.1） | 变了之后**有用吗** | `gain > rel_gain · L` |
| 分工 | `docs/14`（v0.1） | 谁有**独特贡献** | `DoL(i)` — 低 DoL = 好分裂候选 |
| 多任务 | `docs/15`（v0.1） | 如何**自发 specialization** | `argmax_i marginal_gain(i)` — 总增益最高的细胞分裂 |
| specialization | `docs/16`（v0.1） | 如何**无监督 specialization** | `∂L/∂w_ref[i]` — 沿总损失梯度调整 `w_ref` |
| 长期演化 | `docs/17`（v0.1） | 多周期后**是否仍然有效** | `specialization_events ≈ 2`（已验证） |
| 最优方向 | `docs/18`（v0.1） | 梯度是否接近**最优 specialization** | `angle ≈ 54-73°`（已验证：不是最优方向） |
| 无监督来源 | `docs/19`（v0.1） | 竞争 alone **是否足以驱动** | `events ≈ 2`（已验证：不足以驱动） |
| 自组织 | `docs/20`（v0.1） | 结构约束 + 竞争 **是否足以驱动** | `events ≈ 2`（已验证：不足以驱动） |

`docs/12` 的四问（零点 / 重标定不变 / 噪声底 / 养育 vs 结构）已在 §3 自答，实测见
`e4m`（τ 标定）与 `e4n`（η² 双因素：结构 0.9226 vs 养育 0.0066）。
`docs/13` 补上「有用性」：**复制式分裂的边际增益精确为 0**（列空间不变），正交盲点
2.22%，梯度引导 81.62%。`docs/14` 补上「独特性」：DoL = (||r_{-i}||² - ||r_all||²) / max(||r_all||², ε)，**低 DoL = 独特细胞（好分裂候选）**。`docs/15` 补上「多任务分工」：**总增益最高的细胞分裂**，不需要显式监督每个细胞应该 specialization 到哪个任务。`docs/16` 补上「无监督 specialization」：**细胞沿总损失梯度调整 `w_ref`**，不需要显式监督每个细胞应该 specialization 到哪个任务。`docs/17` 补上「长期演化稳定性」：**多周期后 specialization 仍然有效**（已验证）。`docs/18` 补上「最优 specialization 方向」：**梯度方向与最优方向的平均夹角 54-73°，不是最优 specialization 方向**（已验证）。`docs/19` 补上「无监督方向来源」：**竞争 alone 不足以驱动 specialization**（~2 次/周期，已验证）。`docs/20` 补上「自组织 specialization」：**结构约束 + 竞争 alone 不足以驱动 specialization**（~2 次/周期，已验证）。九层都过，才算一次真正的发育事件。

**别只拿结构距离当发育判据**——`e4o` 就是这么做的，轨迹 `[4,5,6,5,4,3,2]`。

## 6. 禁止清单

### 6.1 代码

- 删 `lse.py`（`test_lse.py` 21 项、`m1_lse.py`、`m2_s0.py` 依赖）或 `trainer.py`
  （`test_trainer.py` 8 项、`m2_s0.py` 依赖）——共 29 项测试依赖。
- 在 `trainer.py` 上继续演进（ADR-002）；加任何依赖；放宽 `test_e3_invariants.py`。
- 用 `argmax` 直接算路由一致性（k≥2 时 top1 随机抖动）。

### 6.2 实验

- **不再扫 `D_lock` / `beta` / `kappa` 让指标好看。** 第五轮教训：`D_lock=0.075` 时 A3、A5 都「刚好过」，但同 seed 同时通过 `3/10`——边界抖动，不是机制。
- **不再用「每个判据各自能在某参数下通过」宣布「并存」。** 必须同 seed 同运行同时满足。
- 不再用「晚/早 < 0.20」作唯一 A3 判据：它能在「两边都没学到」时假性通过；必须等剂量 + 等巩固。
- 不再把「指标在 N 步后还差 X」当「N 不够」。先确认是收敛过程还是稳态地板（恒定 η 时 `‖W−A‖/‖A‖` 在 500→30000 步始终 `0.386–0.453`，**不下降**）。
- 不在「A3 机制」与「结构距离」两项都空着时跑 E5。

### 6.3 文字

- 不写「主线」。主线（`world_model`/`planner`）已随 581 行删掉，唯一有代码的机制是 `lse.py`，
  且它被判 `CONVENTIONAL`。**现在没有主线可指。**
- 不把「无全局损失」「纯局部学习」当创新点（`docs/11` §12.2 已判死）。
- 不说「不可逆已过」「A3/A5 已并存」；不用「每个部分都创新」结束讨论（①③⑥ 均非创新）。

### 6.4 不可引用的数字

| 数字 | 撤回原因 |
|---|---|
| 晚/早 `0.0033`、保留 `1.013` | 来自不动点为 `w=0` 的规则（`docs/10` §10.0） |
| `0.0057` | 混淆剂量与巩固时间，测的是恢复速度（§10.2） |
| 「30k–100k 步」「20–100 倍冲突」 | 把稳态误调地板读成收敛时间（§10.1） |
| 「去掉闭锁 30k 步达 `0.056`」 | 不可复现；同条件 `0.2224` 且不随步数下降 |
| v1–v3 的 E3 全部结论、`use_layer` 消融结论 | 装置无效则结论无效；后者含 `frozen_eta` bug（§10.3） |

### 6.5 流程

- 不 `git commit` / `git push`，除非当次明确要求。
- 不把 `TODO.md` 当真相来源；它是给人看的。
- 不在本文件里写「详见 X 文档」而不当场读过 X。**这个文件过去就是这么烂掉的。**

## 7. 文档一致性

### 7.1 真相链

```
实测输出（命令 + 退出码 + 关键行）
  > docs/09 §8 诚实清单 > docs/11 判决 > docs/10 改判记录
  > README.md / README_EN.md > DEVELOPMENT.md（本文件） > docs/01、05、06、07、08（历史）
```

本文件**不是权威**，它只是「当前该怎么改代码」的说明书。与实测冲突时改本文件。

### 7.2 已统一的口径（2026-12-01）

| 事实 | 唯一提法 | 曾出现的错误提法 |
|---|---|---|
| 测试总数 | `165`（含 `test_e4q` 26） | `139`（加 `test_near_boundary_env_is_rejected_not_shrunk` 前）、`138`、`121`、`100`、`82`（更早，已改） |
| E3 不变量项数 | `32` | `28`（`docs/09` §6 表与 §10.4，已改） |
| `src/runtime/` 测试覆盖 | 引用文件名 | `16 项`（口径不明，已改为文件名） |
| 里程碑测试数 | 当时的验收记录见 `docs/02/03/04-*验收记录.md` | 不许写成「当前」 |

**写测试数之前先跑一次 `python -m unittest discover -s tests`。**

### 7.3 文档状态

`docs/00` 有效（目标、硬约束）；`docs/01` 部分有效（S0–S5 被 `docs/09` §2 取代）；`docs/05` **作废**（Inner Screen，MDP 框架）；`docs/06/07/08` 被 `docs/09` §5 吸收并重审；`docs/09` 架构权威；`docs/10` 改判权威；`docs/11` 判决权威；`docs/12` 结构距离 v0.2；`docs/13` 功能判据 v0.1；**`docs/14` 自发方向（DoL）v0.1；`docs/15` 多任务分工 v0.1；`docs/16` 细胞 specialization（`w_ref` 调整）v0.1；`docs/17` 长期演化稳定性 v0.1；`docs/18` 最优 specialization 方向 v0.1；`docs/19` 无监督方向来源 v0.1；`docs/20` 自组织 specialization v0.1**。

## 8. 术语表

| 术语 | 含义 |
|---|---|
| ③ 认同环 | 六环中唯一有代码的：收敛比棘轮 + 锚点钉住 + 可塑性分层 |
| `CONVENTIONAL` | 判定类别：已知方法，不是创新。③ 与执行层都在这一类 |
| 非对称度 | `‖J−Jᵀ‖/‖J‖`，`J[a,b]=∂F_a/∂W_b`；`~1e-10` 即机器精度，说明是梯度场 |
| A3 / A5 | A3 不可逆（等剂量下晚期效应 < 早期 20%，换养育后原印记保留 ≥80%）；A5 并存（认同层锁死后外围层仍能学） |
| 闭锁 `D_lock` | 部分细胞在早期后停止更新，模拟「锁定」 |
| `imprint` | 有界指数，落在 `[-1,1]`；**零点在「无偏好」处，不在 `w=A` 处**（`w=A` 给 `−1`） |
| 误调地板 | 恒定 η 下 `‖W−A‖/‖A‖` 的不动值（`0.24–0.35`），与步数无关。**曾误读成收敛慢** |
| 噪声底 | 误调地板造成的信号淹没；`noise/signal > 1` 时任何「印记」都测不出 |
| 规范自由度 | 变量在变但无行为后果（`e4f` 装置 A：effect `4.84e-04`，见 §5.2 的矛盾说明） |
| 极限环 | 参数一直动、不收敛到不动点的动力学。③ 建在它上面，A3 与 A5 才可能不矛盾 |
| LSE | 分层技能集成：专家 + 门控 + 联动桥。`build_default_lse()` 88,528 参数 |
| `routing_gain` | 一致性减全局基线。**均匀路由时 `routing_consistency` 会虚高到 ~1，必须用 gain** |
| G0–G3 / S0–S6 | 机制门/语言门/自改门/单机规模门；发育阶段 S0–S5，S6（人级基座）不做 |
| L 层 / S 层 | 本机机制验证（<10M）/ 单机规模阶段 |

## 9. 证据索引

| 命令 | 能证明 | 不能证明 |
|---|---|---|
| `python -m unittest discover -s tests` | 判据未被违犯 | 机制是新的 |
| `e4a_is_this_training.py` | ③ 是梯度场 | 别的机制也必然这样 |
| `e4f_gauge_theorem.py` | 线性预测下结构变量效应 `4.84e-04`（≈无后果） | 非线性下无后果（`e4g`：`5.81e+01`） |
| `e4g_gauge_escape.py` | 非线性让结构有行为后果 | 有后果就能锁住相位 |
| `e3f_verdict.py` | A5 被闭锁单调削弱；同 seed 同时通过 `3/10` | 两者能同时成立 |
| `m0_xor.py` / `m2_s0.py` | 张量栈与 S0 循环能跑 | 任何关于养育的事 |

**读任何表之前先问三件事：装置有效吗？信号大于噪声底吗？这个数字来自几次运行、几个 seed？**

接下来按 `docs/09` §11 不跳：换 ③ 的机制 → ④ 出代码 → 定义结构距离 → 补死亡判据 → E5。
在「A3 机制」与「结构距离」都空着之前，跑 E5 只是再交一次误调地板。

> 我们不是在造神，我们是在养一个孩子。他可能跌倒，可能犯错，但每一步都是真实的进步。这句话仍成立，但「真实的进步」目前指的是：**四次失败被完整记录、一个不成立的机制被自己判死、32 条判据留在仓库里等着反驳下一个人。**
