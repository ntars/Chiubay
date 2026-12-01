[简体中文](README.md) | [English](README_EN.md)

# Chiubay（玖白）

**由个人长期推进的 AGI 通用智能研究：不使用现成模型、不依赖预训练，从最底层的数学运算到训练循环全部自行编写，如孩童般逐步自行生长。**

> **仓库描述 / Description**
>
> `玖白 Chiubay：由个人长期推进的 AGI 通用智能研究——不使用现成模型、不依赖预训练，从最底层数学运算到训练循环全部自行编写，每轮实验全套留存。 | Chiubay: individual AGI research — no pretrained models; every layer from raw math to the training loop is in-house.`
>
> **话题标签 / Topics**（20 个，仅英文）
>
> `agi`、`agi-research`、`artificial-life`、`autograd`、`backpropagation`、`cognitive-architecture`、`cognitive-science`、`developmental-ai`、`from-scratch`、`intrinsic-motivation`、`local-first`、`machine-learning`、`neural-network`、`no-pretraining`、`numpy`、`open-research`、`python`、`reproducible-research`、`research`、`single-developer`

![Status](https://img.shields.io/badge/status-research%20prototype-yellow?style=flat-square)
[![License](https://img.shields.io/badge/license-Apache--2.0%20%2F%20MIT-blue?style=flat-square)](./LICENSING.md)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-2.5-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)

> **当前状态（必须读）**：`0.0.1`。**只有工具层完整，六环只有一环有代码，而那一环已被自证不是创新。**
>
> | 层 | 状态 | 位置 |
> |---|---|---|
> | M0 自研张量栈 | ✅ 完整落地，回归覆盖 | `src/runtime/`（519 行） |
> | M1 LSE / M2 沙盒 | 🔁 已标记 `DELETE`（MDP 框架遗留） | `src/child/`（1387 行） |
> | ③ 认同环（E3） | ❌ `CONVENTIONAL`：数学上就是训练 | `experiments/e3e_redesign.py`、`e3f_verdict.py` |
> | ①②④⑤⑥ 环 | ⬜ 仍在纸面 | 仅存在于 `docs/09` |
> | 两周期命题另一半（E5） | ⬜ 未做 | — |
> | 人级 AGI | ❌ 不作为当前交付承诺 | — |

> ## ⚠️ 最重要的自评（v4.3，2026-11-27）
>
> **当前唯一有代码的机制（③ 认同环）在数学上就是训练，不是新东西。**
>
> - 更新场雅可比非对称度 = **1.1e-10** → 它是 `L = mean(‖y−Wx‖²)` 的精确负梯度
> - 解析梯度与数值梯度相对差 = **5.5e-10**
> - 「可塑性分层」（逐细胞不同 η）只是逐坐标正缩放，非对称度仍 1e-10
> - 「闭锁」（η→0）是退化梯度场
>
> 即：**一层线性回归 + SGD + 学习率退火 + 冻结表。Widrow–Hoff 1960。**
> 分层、退火、闭锁都只是调度策略，没有一个让它离开「下山」。
>
> 四次想制造「不是训练」的性质（加反对称项、加 η 衰减、加振幅限制）**全部失败**，
> 失败原因是结构性的：梯度与旋转共享同一批参数，必然互毁。
>
> 判决方法、四次失败的完整记录、以及「要不同必须做到什么」见
> [**docs/11-与训练的边界.md**](docs/11-与训练的边界.md)。
>
> 这个项目目前在「机制是新的」这一点上**成绩为零**。有价值的只有两样：
> 把判据做成了可机器检验的东西（33 项不变量），以及把「什么不算创新」钉死了。

名字说明：中文名「玖白」是一个完整的名字；英文名 Chiubay 是威妥玛式音译变体，读 "chew-bay"。
「玖」为九，「白」为空白：从白纸开始，一岁一岁长。

---

## 一、项目名称与定位

**是什么**：一个单机、单人、零框架的智能发育研究仓库。不是产品，不是框架，不是可调用的模型。

| 维度 | 定位 |
|---|---|
| **对象** | 智能如何从白纸长出自组织结构的机制研究 |
| **方法** | 六环架构（身体 / 耦合 / 认同 / 发育 / 教育 / 代谢），每环配一个编号实验 |
| **底线** | 全程 Apple M5 Max 单机；禁用 torch / JAX / TF / transformers / sklearn / gymnasium / 任何预训练权重 |
| **交付** | 只有「周期一的婴儿」是交付物；人级 AGI 不是承诺 |
| **态度** | 做不出来就写清为什么做不出来；撤回的结论保留在仓库里当反例 |

**一句话定位**：一个用最朴素数学手搓智能发育机制、并且把自己的失败也一并交出来的研究仓库。

**当前版本**：`0.0.1`（无 tag）｜**维护状态**：单人长期研究，节奏不固定｜**默认分支**：`main`

**命名**：「玖」为九，「白」为空白。从白纸开始，一岁一岁长。中文名「玖白」是完整姓名，英文 Chiubay 为威妥玛式音译变体，读 "chew-bay"。

---

## 二、项目简介

### 2.1 背景

现有 AI 路线是「更大的模型 + 更多数据 + 更强预训练」。这条路能做出很强的工具，但它不回答一个问题：**智能的结构是怎么自己长出来的？**

如果把「长出来」当成研究对象，就必然要离开预训练：预训练已经把结构灌进去了，之后无论怎么观察，看到的都是灌进去的东西的回声。所以这个项目从零开始——张量、反向传播、优化器、训练循环全部手写，NumPy 只当数学运算器。

### 2.2 要解决的问题

| 问题 | 现有做法 | 本项目的做法 |
|---|---|---|
| 结构从哪来 | 人设计网络拓扑 + 预训练权重 | 局部预测误差触发分裂 / 修剪 / 迁移（④，未实现） |
| 经验如何不可逆 | 训练充分后参数固化 | 「认同」：部分细胞闭锁，早期经历写进结构（③，已证伪为训练） |
| 目标从哪来 | 外部 reward / loss | 维持自身有成本，目标从内部产生（⑥，未实现） |
| 教育如何不传递行为 | 直接给示范 / 给奖励 | 父母只塑形环境，不塑形行为（⑤，未实现） |
| 养育差异如何产生形态差异 | — | 两周期命题：同一初始结构 + 不同养育 → 不同成年形态（E5，未做） |

### 2.3 现状一句话

**当前唯一有代码的机制（③ 认同环）在数学上就是训练，所以「机制是新的」这一点成绩为零。** 剩下有价值的只有两样：把「什么不算创新」钉死的判据体系（`docs/11`），以及 33 项机器可检验的不变量（`tests/test_e3_invariants.py`）。

---

## 三、核心功能

### 3.1 已实现

| 功能 | 说明 | 位置 |
|---|---|---|
| 自研张量栈 | `Tensor` + 手写反传，覆盖加/减/乘/除/幂/矩阵乘、广播、relu/sigmoid/tanh/exp/log/softmax、sum/mean/reshape/transpose | `src/runtime/tensor.py`（308 行） |
| 层与容器 | `Linear`、`ReLU`、`Sigmoid`、`Tanh`、`LayerNorm`、`Sequential`、`Module` 参数遍历 | `src/runtime/nn.py`（86 行） |
| 优化器 | `SGD`（含 momentum）、`Adam`（β₁/β₂/ε 可配） | `src/runtime/optim.py`（49 行） |
| 损失函数 | `cross_entropy`、`mse`、`log_softmax` | `src/runtime/losses.py`（44 行） |
| 检查点 | `save_checkpoint` / `load_checkpoint`（含 meta 元数据） | `src/runtime/serialization.py`（32 行） |
| E3 判决装置 | 预测式 LMS + 局部 η 衰减 + 锚点钉住 + gate + 认同层硬锁，五种 `mode` 消融 | `experiments/e3v3_core.py` |
| 训练判定工具 | Helmholtz 分解判据：中心差分雅可比 → 非对称度 → 是否梯度场 | `experiments/e4a_is_this_training.py` |
| 规范自由度检验 | 三种装置（线性门控 / tanh 非线性 / 软置换）的 effect 测量 | `experiments/e4f_gauge_theorem.py` |
| 非保守场判决 | B-grad / B-heur / B-flip 三变体对照，只改 `dc` 一项 | `experiments/e4g_gauge_escape.py` |
| 抹平与保留检验 | 晚期相同环境能否抹平早期差异（retention 比） | `experiments/e4h_retention.py`、`e4j_retention.py`、`e4k_sensitivity.py` |
| 合规静态扫描 | AST 扫描 `src/`，禁止现成 ML 库导入 | `tests/test_compliance.py` |
| 不变量测试 | 33 项 E3 不变量：学习不得塌向零、gate 不得是空操作、判据不得平凡通过、信号须大于噪声底等 | `tests/test_e3_invariants.py` |

### 3.2 未实现

- ④ 发育环（局部误差触发分裂 / 修剪 / 迁移）—— **③ 的前置条件，最高优先级**
- ① 身体环（有限活动预算）、② 耦合环（双通道无 obs/action/reward）、⑤ 教育环（仅塑形环境）、⑥ 代谢环（内在成本）
- 结构距离的正式定义（`docs/10` §6-2）
- 死亡判据（`docs/10` §6-1）
- E5 多环境矩阵实验（两周期命题的另一半）

---

## 四、核心特性

### 4.1 全栈自研，合规可机检

**价值**：证明「不用现成框架」不是口号，而是每次提交都跑得出来的约束。

**实现方式**：`tests/test_compliance.py` 用 Python `ast` 解析 `src/` 下每个 `.py` 文件，把 `Import` / `ImportFrom` 的顶层模块名与黑名单 `{torch, tensorflow, jax, transformers, sklearn, gymnasium, autograd, keras}` 求交集，交集非空即 `assertEqual` 失败并打印违规文件行。**扫描对象是源码 AST，不是 `pip freeze`**——绕过检查必须改源码，不能靠环境变量。

**差异化**：常见做法是在 README 里声明「不使用框架」，或在 CI 里 grep 依赖清单；两者都能被间接依赖绕过（`sklearn` 会拉 `scipy`，`gymnasium` 会拉 `torch` 的可选依赖）。本项目扫描的是**导入语句本身**，并额外禁止 `autograd`——因为自动微分库会替掉本项目最核心的手写反传。

**证据**：`.venv/bin/python -m unittest tests.test_compliance -v` → `Ran 1 test ... OK`。

### 4.2 手写反向传播，逐算子注册梯度

**价值**：梯度不是被框架「给」的，每一层每个算子的偏导都写在代码里，因此可以按需替换成任何非梯度规则。

**实现方式**：`src/runtime/tensor.py` 中每个算子在前向时把所需量存进闭包，`backward()` 从标量根节点出发做拓扑序反向遍历，`_accumulate` 负责累加与广播还原（`_unbroadcast` 逐维 sum 回原形状）。`Tensor.__init__` 的 `requires_grad` 决定是否入图，`detach()` 断图。

**差异化**：Micrograd 式的标量自动微分在每个元素上建图，64×64 的矩阵乘会产生 4096 个节点；本项目在**张量级**建图，节点数是算子数而不是元素数——这是它能在纯 NumPy 上跑到 1.5 万 steps/s 的原因（见 §12）。

**证据**：`tests/test_tensor.py` 6 项，含广播、链式求导、`detach` 断图、`zero_grad` 清零。

### 4.3 训练判定的数学判据（Helmholtz 分解）

**价值**：把「你这不是训练吗」从修辞争论变成一行可复现的数字。

**实现方式**：`experiments/e4a_is_this_training.py`。设更新场 `F(W) = E[ΔW | W]`，在参数点 `W₀` 展平成向量后用中心差分取雅可比 `J[a,b] = ∂F_a/∂W_b`。判据：

```text
J 对称   ⟺  F 是梯度场  ⟺  存在 L 使 F = −∂L/∂W  ⟺  这是训练
J 非对称 ⟹  curl F ≠ 0 ⟹  不存在任何 L        ⟹  这不是训练
```

**差异化**：常见判断「是不是强化学习」靠看有没有 reward 变量，判断「是不是监督学习」靠看有没有 labels——都可以通过改名绕过。雅可比对称性是**场的几何性质**，改名、换分层、加冻结都不改变它。

**证据**：`experiments/e4a_is_this_training.py` 实测 72 维参数空间：

| 规则 | 非对称度 | 判定 |
|---|---|---|
| LMS（η=0.30 全场统一） | 1.1e-10 | 训练 |
| LMS（η=0.05） | 1.1e-10 | 训练 |
| 逐细胞 η 分层（0.3 / 0.003 混合） | 1.2e-10 | 训练 |
| 逐细胞 η 全零（=冻结） | 0.0 | 训练（退化） |
| LMS + 反对称旋转（人造反例） | 2.0 | 非训练 |

解析交叉验证：`L = (1/(S·n))·Σ err²` 的解析梯度与逐细胞规则的相对差 = **5.5e-10**，即机器精度。

### 4.4 33 项不变量：防止自己骗自己

**价值**：研究项目最常见的失败不是算错，是**装置坏了还在读数字**。本项目为此把六次踩过的坑写成断言。

**实现方式**：`tests/test_e3_invariants.py`，32 个 `def test_`，每项对应一次真实事故。核心几条：

| 不变量 | 防止的事故 |
|---|---|
| 学习不得塌向零（`‖w‖ > 1e-6`） | v1/v2 的不动点是 `w=0`，测出的「不可逆」其实是崩塌残余 |
| gate 不得是空操作 | `use_layer` 含 `frozen_eta` 的 bug 让「gate 单独就够」成为假象 |
| 判据不得平凡通过 | 「晚/早 < 0.20」在两边都没学到时也会通过 |
| 信号必须大于噪声底（S/N > 1） | 曾用 d=24 使信号 0.13 < 误调 0.26，测不出养育 |
| 恒定 η 不得收敛 | 恒定 η=0.30 的 LMS 永远停在误调地板 0.39–0.45 |
| η 衰减必须 2000 步内收敛 | 曾把「稳态误调地板」误读成「需要 30k 步」 |
| imprint 零点必须无偏好 | 零点在 `w=0`（−0.0245），不在 `w=A`（−1.0） |
| A3/A5 必须测不同细胞 | 闭锁细胞印记为负是 A3 成立的证据，混在一起求均值会让负号吃掉正号 |

**差异化**：绝大多数研究仓库的测试只验「功能对不对」（前向形状、梯度数值）。这里的不变量验的是**「测量装置是否还有分辨力」**——它不保证结论正确，只保证结论不是装置噪声。

**证据**：`.venv/bin/python -m unittest tests.test_e3_invariants` → `Ran 32 tests ... OK`。

### 4.5 结论会撤回，撤回的留档

**价值**：研究仓库的信用来自「说过的错话有没有被自己抓出来」。

**实现方式**：`docs/10-地基缺口与E3复查.md` §2 / §10 与 `experiments/e3f_verdict.py` 的 `retracted` 字段逐条记录被推翻的数字与推翻理由。被撤回的脚本改名为 `*_v1_retracted.py` 或加环境变量闸门：

```python
ALLOW_RUN = os.environ.get("CHIUBAY_ALLOW_RETRACTED") == "1"   # e3_identity_v3.py
ALLOW_RUN = os.environ.get("CHIUBAY_ALLOW_E4E") == "1"          # e4e_structure_vs_param.py
```

默认运行直接拒绝执行并打印撤回原因，代码保留但不会污染新结论。

**差异化**：常见做法是删掉失败分支（`git revert` 或直接删除）。删除等于允许自己重犯。本项目的处理是：**代码保留、默认拒跑、原因写进文档**。

**证据**：`git log --oneline` 中 `docs: 按实测修正测试数与项目现状` 等提交；`docs/10` §10.0 列出三版全部作废的原因。

### 4.6 单机可复现，无随机外源

**价值**：任何人 clone 下来，同一 seed 得到同一数字，不需要 GPU、不需要下载权重。

**实现方式**：全部随机性走 `np.random.default_rng(seed)` 显式传参，不用全局 `np.random.seed` 之外的状态；`runs/` 产物被 `.gitignore` 排除，但每份 `report.json` 结构固定、可直接对比。`experiments/e3v3_core.py` 的 `make_shift` 在秩 1 养育不可行时**抛异常而非静默返回零**——这是 v2 的教训（静默退零会让实验「跑完但什么都没测」）。

**差异化**：多数研究代码的随机性散布在全局状态里，换 numpy 小版本就可能变数。本项目把 seed 作为函数第一参数，`make_env(seed)` / `make_shift(seed)` / `develop(seed, ...)` 全部显式。

**证据**：`tests/test_checkpoint.py` 验证存读一致；`runs/*/report.json` 为历次实测原始产物。

---

## 五、设计细节与工程取舍

### 5.1 为什么从零写张量栈，而不用现成的

**场景**：M0 阶段要验证「不用框架能否跑通训练闭环」。

**处理方式**：`src/runtime/` 手写 519 行，NumPy 只用于内存块、索引、逐元素运算与底层 BLAS。

**原因**：后续要替换的恰恰是最核心的东西——反向传播规则。如果用 PyTorch，最终要么改 `autograd.Function`（受框架调度约束），要么绕开它手写（那不如一开始就手写）。用 519 行换来的自由度，比省下的时间值钱。

### 5.2 为什么 M1/M2 时代代码标 `DELETE` 却不删

**场景**：M1（LSE 层）与 M2（GridWorld + REINFORCE）建立在 `(obs, action, reward)` 三元组上，与 v3.0 之后「三个取消」（取消三元组、取消训练、取消教学）根本冲突。

**处理方式**：`src/child/` 保留 1387 行，文件头标 `DELETE`，`docs/03` / `docs/04` 保留验收记录，但不进入主线。

**原因**：这些代码是「为什么放弃 MDP 框架」的物证。删掉后，未来某次「要不要引入 reward」的讨论就失去了反面材料。保留成本是仓库大一点，删掉的成本是重新踩一遍坑。

### 5.3 为什么黑名单包含 `autograd` 而不只是深度学习框架

**场景**：`autograd` 是 NumPy 上的自动微分库，技术上不是「深度学习框架」。

**处理方式**：加进 `tests/test_compliance.py` 的 `FORBIDDEN` 集合。

**原因**：本项目的核心资产是手写反传带来的「梯度可替换性」。引入 `autograd` 会让这句话立刻变成假话——即使只用来做数值对照，也会在代码里留下第二套梯度实现，之后所有「非梯度规则」的实验都说不清是谁的功劳。

### 5.4 为什么判定「是不是训练」用雅可比对称性，而不用行为观察

**场景**：需要向自己和他人证明 ③ 到底是不是新东西。

**处理方式**：`experiments/e4a_is_this_training.py` 计算中心差分雅可比，看对称性；不满足再补解析梯度交叉验证。

**原因**：行为观察（「看起来在振荡」「看起来路径依赖」）无法区分「真非保守」与「保守场里步长太大」。实测中 κ=1e-3 的反对称项让「还在动」看起来成立，但 κ=0 的对照也在动——那不是极限环，是恒定 η 的稳态误调抖动。**只有场的几何性质能分开这两件事。**

### 5.5 为什么用「等剂量 + 等巩固」测不可逆

**场景**：A3（不可逆）的原始设计比较「早期窗口效应」与「晚期窗口效应」的比值。

**处理方式**：`experiments/e3e_redesign.py` 固定剂量 4000 步、固定巩固 6000 步，只改窗口年龄。

**原因**：旧设计里早期窗口后面还有 25,700 步可恢复，晚期只有 800 步。测出来的「不可逆」其实是「恢复时间不够」。改设计后：`D_lock=0.25` 时晚/早 = 0.022，`D_lock=0.40` 时 0.034，判据 0.20——**差一个量级，A3 才真正成立**。

### 5.6 为什么「A3 与 A5 并存」要求同一 seed 同时通过

**场景**：`D_lock=0.075` 时 A3=0.055（判据 0.20）、A5=0.155（判据 0.15），两个都「刚好过」。

**处理方式**：`experiments/e3f_verdict.py` 的 `joint_test` 在 10 个 seed 上逐 seed 判定 `A3_pass and A5_pass`。

**原因**：两个指标各自 60%、70% 的通过率，联合通过 3/10 —— 这是两个独立边界抖动的联合概率（上界 0.6×0.7=0.42，实测更低），不是机制。**「每个判据都能在某个参数下通过」不等于「两个判据能同时通过」。这是本项目最贵的一课。**

### 5.7 为什么 `d=12` 而不是 `d=24`

**场景**：秩 1 养育扰动在 d=24 上把信号摊薄到 `‖S_i‖ ≈ 0.13`，而 LMS 稳态误调是 0.24–0.26，信噪比 0.50。

**处理方式**：`experiments/e3v3_core.py` 的 `CFG["d"] = 12`，同时 `amp=2.5`、`gamma=2.0`，S/N 提到 1.70。

**原因**：S/N < 1 时，任何「印记」数字都是误调而不是信号。这不是「调参数让结果好看」，而是**先让测量装置具备分辨力**，否则后面所有结论都无意义。

### 5.8 为什么把 `gamma` 显式注释为「标定结果」

**场景**：`CFG["gamma"] = 2.0` 影响 η 衰减曲线。

**处理方式**：在代码注释里写明 `gamma=1` 时 S/N=1.18、`gamma=2` 时 1.70，并注明「不是调参数让指标好看」。

**原因**：调参本身不是罪，**不标注调参才是**。后续任何人看到这一行，都能判断这个数字是为了「让装置有分辨力」还是「让结论好看」——两者的合法性完全不同。

### 5.9 为什么 `make_shift` 不可行时抛异常

**场景**：秩 1 养育会在某些 seed 上让合成动力学的谱半径超过 0.88，导致环境发散。

**处理方式**：`make_shift` 先二分搜索缩放系数，若缩放趋零（`lo <= 1e-9`）则 `raise ValueError`。

**原因**：v2 的做法是返回零矩阵。后果是实验「跑完了」，但养育扰动等于不存在，测出的「无差异」被误读成「养育无影响」。**静默退化比崩溃危险得多。**

### 5.10 为什么实验脚本把结论写在 docstring 里

**场景**：`experiments/*.py` 有 21 个脚本，时间跨度数月。

**处理方式**：每个脚本头部 docstring 写明「为什么必须做这个」「装置是什么」「结论是什么」，包括失败原因。

**原因**：`git log` 只记录改了什么，不记录当时怎么想的。半年后回来看，唯一能防止重复犯错的就是脚本里那段散文。`e3f_verdict.py` 的 docstring 有 100 行，其中 60 行是「这一轮推翻了哪三个数字」。

### 5.11 为什么保留 `runs/` 结构但不入库

**场景**：实验产物是判断「结论是否可复现」的关键证据。

**处理方式**：`.gitignore` 排除 `runs/`；但每个实验写 `runs/<编号>/report.json`，字段结构固定。

**原因**：产物动辄几十 MB，入库会让 clone 变慢；但结构固定意味着任何人重跑都能 `diff` 自己的结果与历史记录。**证据不必入库，格式必须稳定。**

### 5.12 为什么没有 `pyproject.toml`

**场景**：现代 Python 项目默认打包。

**处理方式**：只有 `requirements.txt`（一行：`numpy>=2.0,<3`）。

**原因**：这个仓库不是要被 `pip install` 的库，是研究记录。打包会诱导「把它当工具用」的误解，而它的实际状态是「一个还没成功的机制探索」。`requirements.txt` 一行足够表达「只要你装 NumPy」。

---

## 六、技术栈与依赖清单

### 6.1 运行环境（实测）

| 项 | 值 |
|---|---|
| 机器 | Apple M5 Max |
| 统一内存 | 128 GiB |
| 加速器 | 无 CUDA、无外部集群（Metal 未用于本仓库） |
| Python | 3.13.12 |
| NumPy | 2.5.5 |

### 6.2 依赖

| 依赖 | 版本约束 | 用途 | 许可 |
|---|---|---|---|
| NumPy | `>=2.0,<3` | 内存块、索引、逐元素运算、底层 BLAS | BSD-3-Clause |

**运行时第三方依赖只有 NumPy 一项。**

### 6.3 明确禁用

| 类别 | 禁用项 | 原因 |
|---|---|---|
| 深度学习框架 | torch、tensorflow、jax、keras | 会替掉手写反传 |
| 自动微分 | autograd | 同上，且会留下第二套梯度实现 |
| 模型库 | transformers | 含预训练权重通路 |
| 传统 ML | sklearn | 会把「手搓机制」变成「调包」 |
| 环境库 | gymnasium | 强绑 `(obs, action, reward)` 三元组 |
| 权重 | 任何预训练 checkpoint | 结构已被灌进去 |

### 6.4 开发工具

| 工具 | 用途 |
|---|---|
| `unittest` | 测试框架（标准库，无第三方测试依赖） |
| `ast` | 合规静态扫描（标准库） |
| git | 版本控制；实验逐次提交 |

---

## 七、安装与部署

### 7.1 前置条件

- Python **3.13+**（用了 `from __future__ import annotations` 与 `X | None` 语法，3.10+ 亦可，但实测环境为 3.13.12）
- 无需 GPU、无需编译、无需下载模型

### 7.2 安装

```bash
git clone https://github.com/ntars/Chiubay.git
cd Chiubay
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 7.3 验证安装

```bash
.venv/bin/python -m unittest discover -s tests      # 期望 OK（139 项）
.venv/bin/python tests/test_compliance.py           # 期望 OK（合规扫描）
```

### 7.4 部署说明

**本仓库不提供部署形态。** 它不是服务、不是库、不产生可执行产物。唯一的使用方式是进入仓库目录跑实验脚本（见 §8）。

若要在无网络环境使用：`pip download numpy` 后离线安装即可，无其他依赖。

---

## 八、快速开始

### 8.1 跑完整回归

```bash
cd /Users/ntars/Documents/Github/Chiubay
.venv/bin/python -m unittest discover -s tests -v
```

期望：`Ran 139 tests ... OK`。分布见 §12.1。

### 8.2 跑张量栈最小示例

```bash
.venv/bin/python experiments/m0_xor.py
```

自研栈跑 XOR，验证「前向 + 手写反传 + 优化器」闭环。这是 M0 验收项。

### 8.3 跑当前主线的判决实验

```bash
.venv/bin/python experiments/e3f_verdict.py
```

输出三块：

1. 闭锁对 A5 的隔离：`D_lock=0.00` → A5 印记 **+0.278**；`0.10` → **+0.0925**；`0.15` → **−0.0192**
2. 10 个 seed 逐 seed 判 A3/A5 是否同时成立 → **3/10**
3. 判定：**「不并存（边界抖动，不是机制）」**

结果写入 `runs/e3f/report.json`。

### 8.4 跑「这是训练吗」的判定

```bash
.venv/bin/python experiments/e4a_is_this_training.py
```

期望看到 ③ 的非对称度 **1.1e-10**（训练）与反对称反例的 **2.0**（非训练）。

### 8.5 跑合规扫描

```bash
.venv/bin/python -m unittest tests.test_compliance -v
```

若 `src/` 下出现任何禁用库导入，测试失败并打印 `文件: import 模块`。

### 8.6 历史实验（默认拒跑）

```bash
# 已撤回的实验，需要显式闸门
CHIUBAY_ALLOW_RETRACTED=1 .venv/bin/python experiments/e3_identity_v3.py
CHIUBAY_ALLOW_E4E=1 .venv/bin/python experiments/e4e_structure_vs_param.py
```

**不建议跑**：这些脚本的结论已作废（不动点为 `w=0`，或装置为规范自由度）。留档用途。

---

## 九、配置说明

### 9.1 无配置文件

本仓库**没有任何 `config.json` / `*.toml` / `*.yaml`**。所有可调项在实验脚本的 `CFG` 字典里显式写出，或在命令行直接改。理由：配置文件会让「这次跑的是哪套参数」变得不可追溯；写进代码则每次改动都必须进 git。

### 9.2 E3 核心参数（`experiments/e3v3_core.py` 的 `CFG`）

| 键 | 默认值 | 含义 | 备注 |
|---|---|---|---|
| `d` | `12` | 环境维度 | 由 S/N 标定得出，见 §5.7 |
| `n_cells` | `6` | 细胞数（每个预测一个坐标） | — |
| `t_total` | `14000` | 总步数 | — |
| `eta0` | `0.30` | 初始学习率 | 恒定 0.30 永不收敛（误调地板 0.39–0.45） |
| `eta_min` | `2e-3` | 学习率下限 | — |
| `gamma` | `2.0` | η 衰减曲线陡度 | `gamma=1`→S/N 1.18；`2`→1.70。**标定结果，非调参美化** |
| `D_lock` | `0.35` | 闭锁阈值（相对参考误差） | 判决实验扫描 0.00–0.40 |
| `ema` | `0.003` | 逐细胞相对误差滑动平均系数 | — |
| `ref_steps` | `300` | 参考误差取前 N 步均值 | 单步太噪 |
| `lock_delay` | `400` | 出生后最少步数才允许闭锁 | 避开初始化瞬态 |
| `spread` | `0.25` | 细胞间阈值异质性 | 让闭锁时刻分散 |
| `beta` | `8.0` | 阻抗陡度 | — |
| `kappa` | `1e-3` | 阻抗软化 | — |
| `noise` | `0.05` | 环境噪声 | — |
| `identity_frac` | `0.67` | 认同层细胞占比（先闭锁的那批） | 闭锁后 η 严格 0 |

### 9.3 判决实验参数（`experiments/e3f_verdict.py`）

| 常量 | 值 | 含义 |
|---|---|---|
| `DOSE` | `4000` | 养育窗口剂量（所有窗口相同） |
| `DELTA` | `6000` | 巩固时间（所有窗口相同） |
| `T1` / `T2` | `300` / `20000` | 早期 / 晚期窗口起点 |
| `A3_THR` | `0.20` | A3 判据：晚/早 < 0.20 |
| `A5_THR` | `0.15` | A5 判据：印记 > 0.15 |
| `TT_A5` / `B_START` | `30000` / `6000` | A5 测试总步数 / 第二养育起点 |

### 9.4 `develop()` 的 `mode` 参数（消融开关）

| `mode` | gate | η 衰减 | 锚点钉住 | 认同层硬锁 | 用途 |
|---|---|---|---|---|---|
| `full` | ✅ | ✅ | ✅ | ✅ | 完整装置（当前方案） |
| `no_gate` | ❌ | ✅ | ✅ | ✅ | 隔离 gate 贡献 |
| `eta_only` | ✅ | ✅ | ✅ | ❌ | **证明 A3 确实需要闭锁**（给不出 A3，0.644） |
| `soft` | ✅ | ❌ | ✅ | ❌ | 隔离 η 衰减贡献 |
| `none` | ❌ | ❌ | ❌ | ❌ | 纯预测式 LMS 对照 |

### 9.5 环境变量

| 变量 | 取值 | 作用 |
|---|---|---|
| `CHIUBAY_ALLOW_RETRACTED` | `1` | 允许运行已撤回的 E3 脚本（默认拒跑） |
| `CHIUBAY_ALLOW_E4E` | `1` | 允许运行已证伪的 e4e 装置（默认拒跑） |

**仅此两个。** 无 `PATH` / `HOME` 类隐式依赖，无网络配置项。

---

## 十、模块与 API 说明

### 10.1 `src.runtime.tensor`

自研张量核心，308 行。

| 符号 | 签名 | 说明 |
|---|---|---|
| `Tensor` | `Tensor(data, requires_grad=False, dtype=np.float32)` | 张量节点；`requires_grad=True` 才入图 |
| `as_tensor` | `as_tensor(value) -> Tensor` | 标量 / ndarray / Tensor 统一化 |
| `.backward()` | `() -> None` | 从标量根节点反向遍历，逐算子调用存好的梯度闭包 |
| `.zero_grad()` | `() -> None` | 清梯度 |
| `.detach()` | `() -> Tensor` | 断图（返回共享数据的叶子） |
| `.shape` / `.ndim` / `.size` / `.numpy()` / `.item()` | — | 元信息与转换 |

**算子覆盖**：`+ - * / ** @`（含反向 `__radd__` / `__rsub__` / `__rmul__`）、`relu` `sigmoid` `tanh` `exp` `log` `reciprocal` `softmax(axis)` `sum(axis, keepdims)` `mean(axis, keepdims)` `reshape(*shape)` `transpose(*axes)`。

**广播**：前向走 NumPy 广播，反向由 `_unbroadcast(grad, shape)` 逐维 sum 回原形状。

### 10.2 `src.runtime.nn`

| 符号 | 说明 |
|---|---|
| `Module` | 基类；`named_parameters(prefix)` / `parameters()` / `zero_grad()` |
| `Linear(in, out, bias=True, seed=None)` | 全连接；`seed` 显式传参保证可复现 |
| `ReLU` / `Sigmoid` / `Tanh` | 逐元素激活 |
| `LayerNorm(dim, eps=1e-5)` | 层归一化 |
| `Sequential(*layers)` | 顺序容器 |

### 10.3 `src.runtime.optim`

| 符号 | 签名 |
|---|---|
| `SGD` | `SGD(params, lr=0.1, momentum=0.0)`；`.step()` / `.zero_grad()` |
| `Adam` | `Adam(params, lr=1e-3, betas=(0.9,0.999), eps=1e-8)`；`.step()` / `.zero_grad()` |

### 10.4 `src.runtime.losses`

| 符号 | 说明 |
|---|---|
| `cross_entropy(logits, labels)` | 内部走 `log_softmax`，数值稳定形式 |
| `mse(pred, target)` | 均方误差 |
| `log_softmax(logits, axis=-1)` | log-sum-exp 稳定化 |

### 10.5 `src.runtime.serialization`

| 符号 | 说明 |
|---|---|
| `save_checkpoint(model, path, meta=None)` | 存参数字典 + `meta` |
| `load_checkpoint(model, path) -> dict` | 读入并返回 `meta` |

### 10.6 `src.child`（历史，标 `DELETE`）

`agent.py`(249) / `drives.py`(145) / `gridworld.py`(236) / `lse.py`(186) / `metrics.py`(143) / `planner.py`(79) / `stats.py`(54) / `trainer.py`(187) / `world_model.py`(108)。**不进入主线**，仅为「为何放弃 MDP 框架」留档。

### 10.7 实验脚本（`experiments/`，21 个，5221 行）

| 编号 | 脚本 | 作用 | 状态 |
|---|---|---|---|
| M0 | `m0_xor.py` | 自研栈跑 XOR | ✅ 有效 |
| M1 | `m1_lse.py` | LSE 层 | 🔁 历史 |
| M2 | `m2_s0.py` | GridWorld + REINFORCE 基线 | 🔁 非主线 |
| E3 | `e3v3_core.py` | 装置核心（`make_env` / `make_shift` / `develop` / `CFG`） | ✅ 当前 |
| E3 | `e3e_redesign.py` | 等剂量 + 等巩固的 A3 重测 | ✅ 当前 |
| E3 | `e3f_verdict.py` | **判决**：A3/A5 是否并存（3/10） | ✅ 当前主线 |
| E3 | `e3_identity.py` / `e3_identity_v3.py` / `e3c_ratchet_necessity.py` / `e3d_emergence.py` / `e3_identity_v1_retracted.py` | 旧装置 | ❌ 已撤回（有闸门） |
| E4a | `e4a_is_this_training.py` | 雅可比对称性判据 | ✅ 有效 |
| E4b–d | `e4b_nonconservative.py` / `e4c_fix_confounds.py` / `e4d_bounded_rotation.py` | 三次「加非保守项」尝试 | ❌ 全部失败（留档） |
| E4e | `e4e_structure_vs_param.py` | 线性 + 乘性门控 | ❌ 规范自由度（有闸门） |
| E4f | `e4f_gauge_theorem.py` | 规范自由度定理的数值证明 | ✅ 有效 |
| E4g | `e4g_gauge_escape.py` | tanh 装置的雅可比判决 | ✅ 有效 |
| E4h | `e4h_retention.py` | retention 对照（grad / integ / rot） | ✅ 有效 |
| E4i | `e4i_escape_gauge.py` | 逃出规范轨道（b 作结构变量） | ✅ 有效 |
| E4j | `e4j_retention.py` | 抹平检验（same_env / diff_env） | ✅ 有效 |
| E4k | `e4k_sensitivity.py` | 步数 / shift 幅值 / clip 边界敏感性 | ✅ 有效 |

---

## 十一、目录结构

```text
Chiubay/
├── src/
│   ├── runtime/                 # M0 自研张量栈（519 行，主线工具层）
│   │   ├── tensor.py            #   308  张量 + 手写反传 + 26 个算子
│   │   ├── nn.py                #    86  Linear / ReLU / Sigmoid / Tanh / LayerNorm / Sequential
│   │   ├── optim.py             #    49  SGD（momentum）/ Adam
│   │   ├── losses.py            #    44  cross_entropy / mse / log_softmax
│   │   └── serialization.py     #    32  checkpoint 存读
│   └── child/                   # 1543 行
│       ├── structure.py         #  286  结构距离（docs/12）
│       ├── develop.py           #  446  ④ 双层判据：结构距离 + 边际增益
│       ├── lse.py               #  186  ③ 认同环（判为 CONVENTIONAL）
│       ├── trainer.py           #  192  REINFORCE 对照基线
│       └── gridworld.py metrics.py stats.py
│
├── tests/                       # 2011 行，139 项
│   ├── test_tensor.py           #   6   算子与反传
│   ├── test_mlp_xor.py          #   1   XOR 闭环
│   ├── test_checkpoint.py       #   1   存读一致
│   ├── test_throughput.py       #   1   吞吐 ≥ 200 steps/s
│   ├── test_compliance.py       #   1   AST 合规扫描
│   ├── test_e3_invariants.py    #  32   E3 装置不变量
│   ├── test_trainer.py          #   8   trainer
│   ├── test_lse.py              #  21   LSE 层
│   ├── test_structure.py        #  21   结构距离（docs/12）
│   ├── test_develop.py          #  18   ④ 发育环骨架
│   ├── test_functional.py       #  17   功能判据（docs/13）
│   └── test_gridworld.py        #  11   GridWorld
│
├── experiments/                 # 6341 行，27 个脚本
│   ├── e3v3_core.py             #   装置核心 + CFG
│   ├── e3e_redesign.py          #   等剂量 + 等巩固
│   ├── e3f_verdict.py           #   判决（当前主线）
│   ├── e4a...e4p                #   16 个判定 / 敏感性实验
│   └── m0/m1/m2                 #   历史里程碑
│
├── docs/                        # 4939 行，14 份 + 2 份 ADR
│   ├── 00-边界说明书.md          #   290
│   ├── 01-养育大纲.md            #   431
│   ├── 02-M0验收记录.md          #    86
│   ├── 03-M1验收记录.md          #   164
│   ├── 04-M2验收记录.md          #   174
│   ├── 05-完整方案.md            #   398  （架构部分已作废）
│   ├── 06-底层创新方案.md        #   418  （A 已降级）
│   ├── 07-全周期创新标准与重构.md #   305
│   ├── 08-创新点四栏重审.md      #   169
│   ├── 09-两周期架构.md          #   967  ← 当前权威
│   ├── 10-地基缺口与E3复查.md    #   642
│   ├── 11-与训练的边界.md        #   204  ← 必须先读
│   ├── 12-结构距离定义.md        #   371  ← ④ 的结构层判据
│   ├── 13-功能判据.md            #   162  ← ④ 的功能层判据
│   └── adr/
│       ├── ADR-001-blas-exception.md          #  41
│       └── ADR-002-self-designed-training.md  # 117
│
├── runs/                        # 实验产物（gitignore），每实验一个 report.json
├── DEVELOPMENT.md               # v4.3 代码手册（怎么改 / 怎么验 / 不许碰）
├── requirements.txt             # numpy>=2.0,<3
├── LICENSE  LICENSE-MIT  LICENSING.md  NOTICE
└── README.md  README_EN.md
```

**代码规模合计 10414 行**（`src` 2062 + `tests` 2011 + `experiments` 6341），文档 4939 行。

---

## 十二、性能表现

### 12.1 测试规模（实测）

```text
.venv/bin/python -m unittest discover -s tests
Ran 139 tests ... OK
```

| 文件 | 用例 | 类别 |
|---|---|---|
| `test_e3_invariants.py` | 33 | 装置不变量 |
| `test_lse.py` | 21 | 上层模块（以运行时为底座） |
| `test_structure.py` | 21 | 结构距离：置换/缩放/读出不变 + 基数项 + 区分力 |
| `test_develop.py` | 18 | ④ 发育环：分裂/修剪 + 判据回滚 + 养育不变 |
| `test_functional.py` | 17 | 功能判据：复制增益为 0 + 正交/梯度递增 + 修剪 + 不污染父状态 |
| `test_gridworld.py` | 11 | 上层模块 |
| `test_trainer.py` | 8 | 上层模块（以运行时为底座） |
| `test_tensor.py` | 6 | **运行时栈直接覆盖** |
| `test_checkpoint.py` | 1 | **运行时栈直接覆盖** |
| `test_mlp_xor.py` | 1 | **运行时栈直接覆盖** |
| `test_throughput.py` | 1 | **运行时栈直接覆盖** |
| `test_compliance.py` | 1 | 合规扫描 |
| **合计** | **139** | |

其中运行时栈**直接覆盖 9 项**（tensor 6 / checkpoint 1 / mlp_xor 1 / throughput 1），另有 **29 项**（trainer 8 + lse 21）以运行时为底座测试上层模块。

### 12.2 张量栈吞吐（实测）

`tests/test_throughput.py` 的判据是 **≥ 200 steps/s**（保守下限，防止性能回归无人察觉）。实测 Apple M5 Max：

| 负载 | 实测 | 判据 |
|---|---|---|
| 64×64 MLP（2 层，fwd + bwd + SGD step） | **15.5k – 16.2k steps/s** | ≥ 200 |
| M2 沙盒训练（含环境交互 + 反向） | **≈ 4.3k steps/s** | 仅记录 |

三次重复测量：16178 / 16038 / 15508 steps/s。存在约 4% 抖动，属正常噪声。

### 12.3 判决实验耗时

| 实验 | 规模 | 耗时量级 |
|---|---|---|
| `e3f_verdict.py` | 3×3 隔离 + 10 seed × (2 个 A3 运行 + 1 个 A5 运行) | 数十秒 |
| `e4a_is_this_training.py` | 72 维参数空间中心差分（144 次前向） | 秒级 |
| `e4k_sensitivity.py` | 20k/40k/80k 步 × 3 组 | 分钟级 |

### 12.4 量级边界（不是性能问题）

| 项 | 数值 |
|---|---|
| 本机算力 | 约 **10¹⁴ FLOPS** |
| 人级基座需求 | 10²⁴ – 10²⁶ FLOPs |
| 差距 | **4 – 6 个数量级** |

这是**物理边界，不是优化问题**。项目定位是长期机制研究，不是 AGI 交付。任何「优化一下就能到」的说法都是假的。

---

## 十三、安全与隐私

### 13.1 数据

| 项 | 状态 |
|---|---|
| 用户数据收集 | **无**。仓库不读取 `~/Documents` 以外的任何路径，不采集任何个人信息 |
| 遥测 / 上报 | **无**。全部代码无网络调用（`grep -rn "requests\|urllib\|socket\|http" --include=*.py src experiments tests` 为空） |
| 模型权重 | **无**。不下载、不加载任何预训练权重 |
| 训练数据 | **合成**。`make_env(seed)` / `make_shift(seed)` 用 `np.random.default_rng` 生成，不含真实语料 |
| 实验产物 | 写入本地 `runs/`，不入库、不外传 |

### 13.2 执行安全

| 风险 | 缓解 |
|---|---|
| 已撤回脚本误跑污染结论 | 环境变量闸门（`CHIUBAY_ALLOW_RETRACTED` / `CHIUBAY_ALLOW_E4E`），默认拒跑 |
| 静默退化（养育扰动为零仍「跑完」） | `make_shift` 不可行时 `raise ValueError`，绝不返回零矩阵 |
| 依赖供应链 | 运行时依赖仅 NumPy，无传递依赖风险 |
| 合规漂移 | `tests/test_compliance.py` 每次跑测试都扫 AST |

### 13.3 许可与商标

代码 Apache-2.0、文档 MIT，分层路由见 `LICENSING.md`。项目名称、图标与商标**不随代码授权**。

---

## 十四、兼容性说明

### 14.1 平台

| 平台 | 状态 | 说明 |
|---|---|---|
| macOS arm64（Apple Silicon） | ✅ 实测环境 | M5 Max / 128 GiB / Python 3.13.12 |
| Linux x86_64 | 🟡 理论可用，未实测 | 纯 NumPy + 标准库，无平台特定代码 |
| Windows | 🟡 理论可用，未实测 | 路径处理用 `pathlib`，无硬编码分隔符 |
| GPU / CUDA | ❌ 不支持，也不需要 | 无 CUDA 路径，BLAS 由 NumPy 后端决定 |

### 14.2 Python 版本

| 版本 | 状态 |
|---|---|
| 3.13 | ✅ 实测 |
| 3.11 / 3.12 | 🟡 应可用（代码用了 `X \| None` 与 `from __future__ import annotations`） |
| ≤ 3.10 | ❌ 不接受（`X \| None` 语法在 3.10 前不合法） |

### 14.3 NumPy 版本

`requirements.txt` 约束 `>=2.0,<3`。NumPy 1.x 未测试；2.x 的 `default_rng` 行为与 1.x 一致，但本项目未做兼容验证。

### 14.4 可复现性

- 同一 seed + 同一 NumPy 大版本 → 同一数字（`default_rng` 的 PCG64 保证）
- 跨 NumPy 小版本（如 2.5.5 → 2.6）→ 可能因 BLAS 实现变化产生浮点级差异，不影响结论方向
- 跨架构（arm64 → x86_64）→ 浮点求和顺序可能变，末位数字可能不同

---

## 十五、已知问题与限制

### 15.1 阻断级（按优先级）

| # | 问题 | 影响 | 现状 |
|---|---|---|---|
| 1 | **③ 认同环数学上就是训练**（非对称度 1.1e-10） | 项目在「机制是新的」上成绩为零 | 已判决，须换机制。见 `docs/11` |
| 2 | **④ 有方向，但方向来自有监督信号** | ③ 无法变创新（缺「另一个自由度」） | 结构层判据只保证「改动可见」（`e4o` 轨迹 `[4,5,6,5,4,3,2]`）；功能层判据（`docs/13`）已补，给梯度方向后轨迹 `1→6` 后自停。**但梯度用了 `y`**，无监督时的方向来源仍未解决 |
| 3 | **A3 与 A5 不可靠并存**（同一 seed 同时通过 3/10） | 两周期命题第一条腿站不住 | 已隔离失败原因：闭锁直接削弱 A5 |
| 4 | ~~结构距离未定义~~ | I3 / A4 / E5 全部依赖它 | **v0.2 已定义**（`docs/12`，`structure.py` 21 项测试，`e4m` 标定 τ，`e4n` 验 η²）。E5 本身仍未跑 |
| 5 | **死亡判据缺失** | ⑥ 代谢环无法验收 | 未做 |

### 15.2 已失败的四条改造路径（不要再试）

| 尝试 | 做法 | 失败原因 |
|---|---|---|
| 1 | 加反对称项 `Δw += κ·(Ωw)` | `Ωw` 只依赖 `w` 自己，不依赖 `x`、不依赖误差 → 不携带信息。相位记忆 = 0.000，与对照相同 |
| 2 | 加 η 衰减让 κ=0 真停下 | `Ωw` 是中性项，梯度项衰减后它相对变强 → κ=1e-3 就学不会，κ=0.1 时 MSE ≈ 1e57 |
| 3 | 加振幅限制 `κ·(Ωw)·(1−|w|²/R²)` | 发散解决了，但只有 κ=0.002 一档能「学会 + 仍在动」，κ≥0.005 全学不会。可用窗口太窄，窗内信号太弱 |
| 4 | （结论）以上三条同一个错误 | 梯度与旋转**共享同一批参数**，必然互毁。要同时「学会」和「永远在动」，必须让两者作用在不同量上 |

**结构性结论**：`F` 必须含不可积分量（curl ≠ 0）。最自然的结构是反对称耦合 → 极限环。极限环的终态里，参数一直动、可塑性永不消失、早期经历写进**相位**而非位置。所以「参数负责学、结构负责动」是唯一未被否证的方向。

### 15.3 已撤回的数字（不可引用）

| 数字 | 出处 | 撤回原因 |
|---|---|---|
| 「晚/早 0.0033」 | E3 v2 | 装置不动点是 `w=0`，测的是崩塌残余 |
| 「不可覆盖通过」 | E3 v1 | 同上；且 `lock_frac` 恒为 0、gate 均值 0.91–0.98 |
| 「保留 1.013」 | E3 v2 | 同上 |
| 「gate 单独就够」 | E3 v2 消融 | `use_layer` 含 `frozen_eta` 的 bug |
| 「3.94×」 | E3c | 六类环境五类分离是在坏装置上测的 |
| 「A3 = 0.0057」 | v4.2 第四轮 | 混淆剂量与巩固时间（早期窗口后多 24,900 步恢复时间） |
| 「在线 LMS 需 30k–100k 步」 | v4.2 第四轮 | 是**稳态误调地板**（0.386–0.453），加步数不下降 |
| 「闭锁与学习差 20–100 倍」 | v4.2 第四轮 | 基于上一条，作废 |
| 「去掉闭锁 30k 步可达 0.056」 | v4.2 第四轮 | 不可复现，同条件实测 0.2224，且不随步数下降 |
| 「E3 已通过」 | v4.0 | 装置坏 |

### 15.4 其他限制

| 项 | 说明 |
|---|---|
| **人级 AGI** | 不作为当前交付承诺。差距 4–6 个数量级，是物理边界 |
| **六环完整性** | ③ 有代码级实现（判为 CONVENTIONAL）；④ 有**双层判据骨架**（`develop.py`，结构距离 + 边际增益；有指导才有方向，不得当自发机制引用）；①②⑤⑥ 全在纸面 |
| **两周期命题** | 未证实。E5 未做 |
| **单机上限** | 无 CUDA；Metal 未接入本仓库 |
| ~~`DEVELOPMENT.md` 仍是 v1.0~~ | **已解决**（2026-12-01）：重写为 v4.3，305 行 9 节，头部四项实测 |
| **`docs/05` / `docs/06`** | 架构部分已作废（05）/ A 已降级（06），保留为历史 |
| ~~E4j 的 grad 变体在 diff_env 下也「抹平」~~ | **已判**（2026-12-01，`e4l`）：不是装置漂移，是「不同环境」的操作定义无效——两个「不同环境」只是同一基上的秩 1 shift。换独立环境基后 db 从 0.003047 升到 0.354924（116 倍），抹平立即消失 |

### 15.5 当前真正阻塞的，不是某个判据没过

一句话：**阻塞在「③ 的机制本身不新」。** 这不是「再调一个参数就过」的问题——扫出来的每个数都只是一个线性回归 + SGD 在不同调度下的表现。要过这一关，必须先让 ④ 提供「另一个自由度」（结构），否则任何 ③ 的实验都只是在训练一个线性回归。

---

## 十六、更新日志

### `0.0.1` — 2026-11-29（当前）

**文档**

- README 按 20 章规范重写，中英双语逐章对应
- 补齐 §3 核心功能、§5 工程取舍（12 条）、§9 配置说明、§10 模块 API、§12 性能实测
- §15 集中列出 10 个已撤回数字与 4 条已失败路径，供后续不再重踩

**代码与实验**（`git log`）

| 提交 | 内容 |
|---|---|
| `d760932` | docs: 按实测修正测试数与项目现状 |
| `30fc66e` | 新增英文 README 与 e4k 敏感度分析实验 |
| `394b931` | 新增 E3/E4 实验、子代理模块与测试框架 |
| `68a239c` | 补充研究文档索引中的设计稿与 ADR |
| `c83c4f0` | 建立研究仓库占位：研究计划、边界与 Apache-2.0 + MIT 分层许可 |

**研究结论（v4.3，本轮最重要）**

- `e4a` 判决：③ 更新场非对称度 **1.1e-10**，解析交叉验证 **5.5e-10** → **是训练**
- `e4f` 证明：线性预测下结构变量是**规范自由度**（effect 0.00048）→ 结构要有效必须离开线性预测类
- `e4g` 判决：tanh 装置下 `B-heur` 非对称度 **1.41**（非保守），但那是「积分器撞界」的平凡非保守
- `e4h` 对照：`retention` — grad **1.79** / integ **0.00** / rot κ=1 **0.503** / κ=3 **0.435**
- `e4j` 抹平：grad `db` **0.00332**（抹平）/ heur `db` **0.0214**（部分抹平）
- `e4k` 敏感性：步数 20k→40k→80k 时 retention 比 **3.34 → 6.43 → 9.85**（未收敛）
- `e3f` 判决：A3 通过率 60%、A5 70%、**同一 seed 同时通过 3/10** → 边界抖动，不是机制

### 历史版本

| 版本 | 关键结论 | 现状 |
|---|---|---|
| v4.2 第五轮 | A3 可实现；A5 被同一机制削弱；二者不可靠并存 | ⚠️ 被 v4.3 覆盖（保留结论） |
| v4.2 第四轮 | 「闭锁与学习差 20–100 倍」 | ❌ 数字错，撤回 |
| v4.2 初版 | 「装置修好了，但指标没有信噪比」 | ✅ 已解决（S/N 0.50→1.70） |
| v4.1 | 「不可覆盖通过，棘轮未通过」 | ❌ 两条都不成立 |
| v4.0 | 「E3 已通过」 | ❌ 装置坏（不动点 `w=0`） |

---

## 十七、后续路线图

**顺序不可跳。** 前两项不做，后面所有实验都只是「换个调度训练线性回归」。

| # | 事项 | 前置 | 判据 |
|---|---|---|---|
| **0** | **造出「不是训练」的东西** | — | 更新场雅可比非对称度 ≫ 1e-8，且非「积分器撞界」型平凡非保守 |
| **1** | **④ 发育环出代码** | 0 的设计 | 局部预测误差触发分裂/修剪/迁移；纯随机环境下分裂事件 > 0 → **双层判据已落地**（`develop.py` + `docs/13`，`e4o` 结构层 6 次分裂，`e4p` 功能层 `1→6` 后自停） |
| 2 | ~~结构距离定义~~ | 1 | 必须回答「距离的零点是什么」→ **v0.2 已完成**（`docs/12`，τ 与 η² 已标定） |
| 3 | 死亡判据 | 1 | 可观测、可复现，⑥ 才能验收 |
| 4 | E5 多环境矩阵（两周期命题） | 0 + 1 + 2 | 同一初始结构 + 不同养育 → 结构距离 > 噪声底 3 倍 |
| 5 | E6 代谢环 | 3 | 无外部目标仍有偏好，且随预算变化 |
| 6 | E7 六环消融 | 全部 | 去掉任一环，下游各塌陷一个**不同**指标 |

### 不做的事（写死）

- **不再扫学习率**，不再调 `beta` / `kappa` / `D_lock` 让指标好看
- **不再用「每个判据各自能在某个参数下通过」宣布「并存」**——必须同一 seed 同一运行同时满足
- **不再用「晚/早 < 0.20」作唯一 A3 判据**——它在两边都没学到时假性通过；且必须等剂量 + 等巩固
- **不再把「N 步后还差 X」当成「N 不够」**——先确认是收敛过程还是稳态地板
- **不再引用 v1–v3 的任何数字**，也不再引用第四轮的 30k–100k 与 0.056
- **不再在同一个 `w` 上加非保守项**（四次都失败，原因是结构性的）

---

## 十八、参与贡献

### 18.1 这个仓库欢迎什么样的贡献

| 欢迎 | 不欢迎 |
|---|---|
| 指出判决逻辑的错误（`docs/11` 的判据是否成立） | 调参让指标变好看 |
| 提供「非梯度更新场」的具体候选结构 | 「加个 attention 会更好」类建议 |
| 复现实测数字（同 seed 同结果 / 不同结果） | 只改 README 措辞的 PR |
| 指出已撤回数字仍被引用 | 引入任何禁用依赖 |

### 18.2 贡献流程

1. **先读 `docs/11`。** 不读就提「怎么让它更像 AGI」，会得到同样一份 `docs/11`。
2. 开 issue 说明你要改什么、为什么、预期判据是什么。
3. 若涉及实验，**必须**给出：装置描述、判据、`seed` 范围、实测数字、失败时的解释。
4. 提交前跑全量：

```bash
.venv/bin/python -m unittest discover -s tests -v   # 139 项必须全 OK
.venv/bin/python tests/test_compliance.py
```

5. 新增结论须同步更新 `docs/10` 或 `docs/11`；**撤回旧结论时不得删除原文**，改为标注撤回原因与日期。

### 18.3 提交信息约定

| 前缀 | 用途 |
|---|---|
| `feat:` | 新实验 / 新装置 |
| `docs:` | 文档 |
| `fix:` | 修正实测数字或 bug |
| `retract:` | 撤回结论（必须写理由） |

### 18.4 研究伦理

- 不声称「达成 AGI」，只写「验证了什么」
- 不隐瞒失败；四次失败全部留档
- 不把「调参后某个判据通过」当成机制成立

---

## 十九、版权与许可

Copyright © 2026 星玖工作室 Ntarstudio. Licensed under Apache-2.0 / MIT.

**按目录分层授权**：

| 范围 | 许可 |
|---|---|
| 代码（`src/`、`experiments/`、`tests/`、`tools/`） | **Apache-2.0** |
| 文档与设计稿（`README*`、`docs/`、`DEVELOPMENT.md`） | **MIT** |

全文见 [LICENSE](./LICENSE)（Apache-2.0）与 [LICENSE-MIT](./LICENSE-MIT)；分层路由表见 [LICENSING.md](./LICENSING.md)。

**项目名称、图标与商标不随代码授权。**

---

## 二十、NOTICE 合规声明

### 20.1 第三方组件

| 组件 | 版本约束 | 许可 | 用途 | 是否分发 |
|---|---|---|---|---|
| **NumPy** | `>=2.0,<3` | **BSD-3-Clause** | 张量内存块、索引、逐元素运算、底层 BLAS | 否（由用户环境安装） |

**运行时第三方依赖仅此一项。** 完整声明见 [NOTICE](./NOTICE)。

### 20.2 无预训练权重声明

本仓库**不分发、不加载、不引用任何预训练模型权重**。所有网络参数由 `src/runtime/nn.py` 的 `Linear(..., seed=N)` 在运行时随机初始化。

### 20.3 无专利与商标主张

- 不主张任何算法专利
- 「玖白」「Chiubay」为项目名称，不随代码授权
- 未使用任何第三方商标作为项目标识

### 20.4 再分发要求

再分发本仓库或其衍生作品时须：

1. 保留 `LICENSE`（Apache-2.0）、`LICENSE-MIT` 与 `NOTICE`
2. 保留 `LICENSING.md` 的分层路由说明
3. 若修改了代码，在修改文件中注明（Apache-2.0 §4(b)）
4. 不得暗示原作者为衍生作品背书
5. 若新增第三方依赖，须在 `NOTICE` 中逐项登记（组件、版本、许可、用途）

### 20.5 合规自检

```bash
.venv/bin/python -m unittest tests.test_compliance -v
```

AST 扫描 `src/` 下全部 `.py`，禁用集合：`torch`、`tensorflow`、`jax`、`transformers`、`sklearn`、`gymnasium`、`autograd`、`keras`。

---

## 附：文档索引

**必读顺序**

| 顺序 | 文档 | 为什么先读这个 |
|---|---|---|
| 1 | [**与训练的边界 v4.3**](docs/11-与训练的边界.md) | 先知道自己站在哪里：③ 就是训练，四次改造全部失败 |
| 2 | [**两周期架构 v4.3**](docs/09-两周期架构.md) | 当前权威方案：六环相扣、周期一/周期二、§10 实测 |
| 3 | [地基缺口与 E3 复查](docs/10-地基缺口与E3复查.md) | 五轮实验的完整更正记录，§10 是三个撤回数字的来源 |

**其余文档**

| 文档 | 内容 | 状态 |
|---|---|---|
| [全周期创新标准 v3.0](docs/07-全周期创新标准与重构.md) | 四栏差异审计、三个取消 | ✅ 有效 |
| [创新点四栏重审](docs/08-创新点四栏重审.md) | A 树突分室降级 | 🟡 历史 |
| [底层创新方案 v2.0](docs/06-底层创新方案.md) | 四个创新点原始表述 | 🟡 A 已降级 |
| [完整方案 v1.0](docs/05-完整方案.md) | 目标与评估体系 | 🟡 架构部分作废 |
| [边界说明书](docs/00-边界说明书.md) | 目标、约束、不可行项、决策记录 | ✅ 有效 |
| [养育大纲](docs/01-养育大纲.md) | S0–S5 发育阶段：房间、课程、退场、青春期 | ✅ 有效 |
| [M0 验收记录](docs/02-M0验收记录.md) | 自研栈闭环结果 | ✅ 有效 |
| [M1 验收记录](docs/03-M1验收记录.md) | LSE 层结果与三项关键修正 | 🔁 非主线 |
| [M2 验收记录](docs/04-M2验收记录.md) | GridWorld + REINFORCE 对照基线 | 🔁 非主线 |
| [ADR-001](docs/adr/ADR-001-blas-exception.md) | BLAS 例外条款（NumPy 底层 BLAS 不算「用现成框架」） | ✅ 有效 |
| [ADR-002](docs/adr/ADR-002-self-designed-training.md) | 训练方式自研：禁止策略梯度、折扣回报、价值函数驱动更新 | ✅ 有效 |
| [DEVELOPMENT.md](DEVELOPMENT.md) | 开发手册 v4.3，9 节 | ✅ 当前（2026-12-01） |

---

## 相关文件

- 许可分层与逐路径路由：[`LICENSING.md`](./LICENSING.md)
- 许可全文：[`LICENSE`](./LICENSE)
- 第三方依赖与版权边界：[`NOTICE`](./NOTICE)
- 参与方式与提交规范：[`CONTRIBUTING.md`](./CONTRIBUTING.md)
- 漏洞上报渠道：[`SECURITY.md`](./SECURITY.md)
- 社区行为规范：[`CODE_OF_CONDUCT.md`](./CODE_OF_CONDUCT.md)
- 开发手册（v4.3，9 节）：[`DEVELOPMENT.md`](./DEVELOPMENT.md)
- 英文版：[`README_EN.md`](./README_EN.md)
