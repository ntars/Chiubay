# PROGRESS

## 状态

| 卡 | 状态 | 产出 |
|---|---|---|
| T-CLEAN-01 | DONE | 删除 `agent.py`/`world_model.py`/`planner.py`/`drives.py` 共 581 行；`src` 1906→1330；三里程碑 exit 0 |
| T-DOC-01 | DONE | `DEVELOPMENT.md` 299 行、9 节、头部四项实测表 |
| T-DOC-02 | DONE | 测试数统一；`docs/05` 的「16 项」改为文件名引用 |
| T-DOC-03 | DONE | `docs/09` §9 的 DELETE 行拆成 DELETE / 保留×2 三行 |
| T-GATE-01 | DONE | `.github/workflows/test.yml`；干净 venv 复跑 OK；**CI 已实跑成功**（run 46601176377 / `c05bb70`，7 个步骤全 success） |
| T-RES-01 | DONE | `experiments/e4l_env_definition_probe.py`；判定写入 `docs/09` §8/§11 0d、`DEVELOPMENT.md` §5.2 |
| T-RES-02 | DONE | `docs/12-结构距离定义.md`，四问齐，含 `def structure_distance` |
| T-RES-03a | DONE | `src/child/structure.py` 286 行 |
| T-RES-03b | DONE | `tests/test_structure.py` 21 项 |
| T-RES-03c | DONE | `experiments/e4m_calibrate_tau.py`；`τ_V = 0.002708`、`τ_A = 0.2128` |
| T-RES-03d | DONE | `experiments/e4n_two_way.py`；η² 结构 0.923 / 养育 0.007（固定参考参数） |
| T-RES-03e | DONE | `src/child/develop.py` 双层判据 446 行 + `tests/test_develop.py` 18 项 + `experiments/e4o_develop.py` |
| T-RES-04 | DONE | 功能判据：`develop.py` 边际增益 + `tests/test_functional.py` 17 项 + `experiments/e4p_functional.py` + `docs/13-功能判据.md` 162 行 |
| T-RES-04q | DONE | DoL（分工度）：`develop.py` `cell_dol()` + `_dol_direction()` + `tests/test_e4q.py` 26 项 + `experiments/e4q_dol.py` + `docs/14-自发方向.md` 91 行 |
| T-RES-04r | DONE | 多任务分工：`develop.py` `task_loss_multi()` + `marginal_gain_multi()` + `step_functional_multi()` + `develop_by_function_multi()` + `tests/test_e4r.py` 20 项 + `experiments/e4r_multitask.py` + `docs/15-多任务分工.md` 91 行 |
| T-RES-04s | DONE | 细胞 specialization：`develop.py` `_specialize_direction()` + `step_specialize()` + `develop_specialize()` + `tests/test_e4s.py` 15 项 + `experiments/e4s_specialize.py` + `docs/16-细胞 specialization.md` 78 行 |
| T-RES-04t | DONE | 长期演化稳定性：`develop.py` `develop_specialize()` + `tests/test_e4t.py` 10 项 + `experiments/e4t_longterm.py` + `docs/17-长期演化稳定性.md` 64 行 |
| T-RES-04u | DONE | 最优 specialization 方向：`develop.py` `_specialize_direction()` + `tests/test_e4u.py` 10 项 + `experiments/e4u_optimal.py` + `docs/18-最优 specialization 方向.md` 69 行 |
| T-RES-04v | DONE | 无监督方向来源：`develop.py` `_competition_direction()` + `step_competition()` + `develop_competition()` + `tests/test_e4v.py` 14 项 + `experiments/e4v_competition.py` + `docs/19-无监督方向来源.md` 64 行 |
| T-RES-04w | DONE | 自组织 specialization：`develop.py` `_self_organized_direction()` + `step_self_organized()` + `develop_self_organized()` + `tests/test_e4w.py` 14 项 + `experiments/e4w_self_organized.py` + `docs/20-自组织 specialization.md` 64 行 |
| T-RES-05 | DONE | 死亡判据：`develop.py` `cell_structural_contribution()` + `step_death()` + `develop_death()` + `tests/test_e5.py` 14 项 + `experiments/e5_death.py` + `docs/21-死亡判据.md` 64 行 |
| T-RING-01 | DONE | ① 身体环：`src/child/body.py` 225 行 + `tests/test_body.py` 15 项 — 有限活动预算（不可再生） |
| T-RING-02 | DONE | ② 耦合环：`src/child/coupling.py` 187 行 + `tests/test_coupling.py` 17 项 — 读写两条通道，无 obs/action/reward |
| T-RING-03 | DONE | ⑤ 教育环：`src/child/education.py` 242 行 + `tests/test_education.py` 14 项 — 父母只塑形环境 |
| T-RING-04 | DONE | ⑥ 代谢环：`src/child/metabolism.py` 256 行 + `tests/test_metabolism.py` 14 项 — 维持自身有成本 |

### T-RES-03 拆卡（手册要求 ≥4 子卡）

- **03a 结构距离核心**（DONE）：`structure_distance` / `noise_floor` / `is_structure_changed`
  / `edge_quantum`。关键实现选择：**精确 Hungarian 最优传输**而不是 Sinkhorn——熵正则
  会让「相同集合」得到 ~1e-2 的假距离，直接污染噪声底；n ≤ 32 用精确解。
- **03b 验收测试**（DONE）：不变性 + 「naive 实现必须失败」的对照，保证断言有牙齿。
- **03c τ 标定**（DONE，`runs/e4m/report.json`）：在 `tanh(c ⊙ (w·x))` 装置上，
  `n=6, d=10, k=8, M=20`。`τ_V = 0.002708`、`τ_A = 0.2128`。两条副产品：
  ① 探针集**必须固定**（重抽探针集测出 `τ_V = 4.60`，比真实值大 1700 倍）；
  ② `_hungarian_w1` 必须除以 `n`，否则 `D_V` 随细胞数线性膨胀、跨 `n` 不可比。
- **03d 双因素 η²**（DONE，`runs/e4n/report.json`）：结构 4 水平 × 养育 4 水平 × `R=3` = 48 样本。
  - 训练后激活签名：`η²_结构 = 0.0375`、`η²_养育 = 0.7167` → **养育占优 19 倍，不可用**。
  - 固定参考参数签名：`η²_结构 = 0.9226`、`η²_养育 = 0.0066` → 结构占优 140 倍。
  - 判定：这是「读出参数漏进签名」，不是「养育真的在改结构」。§3.4 的判据顺序救了一次误判。
- **03e ④ 分裂/修剪**（DONE，`runs/e4o/report.json`）：读出必须非线性（`e4f` 定理）。
  判据用法：候选 → 试改 → `D > 3τ` 才接受，否则回滚并记 `accepted=False`。
  实测真分裂 `D = 7.245`、关掉基数项 `D = 0.487`（判据看不见）→ 基数项必需。
  但判据**只保证改动可见，不保证改得对**：A 组轨迹 `[4,5,6,5,4,3,2]`（长胖再瘦身），
  冗余分裂同样得 7.245。这是「未接功能后果」的直接后果，已写入 `docs/12` §7 限制 8。

### T-RES-04 功能判据（超出原八卡，2026-12-01 追加）

`e4o` 的结论是「④ 没有方向」。`e4p` 把它拆成两个可分别检验的命题，结论是后者：

| 假设 | 结论 |
|---|---|
| 判据不灵，分不清有用/没用 | **否**，判据有牙齿 |
| 分裂压根没产生新功能 | **是**，旧 `_split` 直接复用母细胞的 `w_ref[i]`，新细胞是纯复制 |

三层实测（`runs/e4p/report.json`，`L₀ = 0.089273`）：

- 复制式分裂边际增益 **`0.000e+00`**（列空间不变，是数学上的 0，不是「很小」）
- 正交盲点 `1.978e-03`（占 `L₀` 2.22%）
- 梯度引导 `7.286e-02`（**81.62%**，比盲点大 36.8 倍）

发育轨迹：给梯度方向后 `n: 1→2→3→4→5→6` 后自行停下（增益 `0.853/0.128/0.070/0.064/0.076`），
单调且递减 —— 这是 `e4o` 里完全没有的东西。修剪判据同步落地：人为塞复制细胞，`n 3→2`，
损失 `0.089273→0.088838`。

**边界**：梯度方向用了 `y`，是**有监督**的。本实验证明「给了方向它会用」，
**不是**「发育能自己找到方向」。后者仍未解决，是 ④ 的下一个坎。

顺带否掉一条旧假设：留出集在本装置下**不是必需件**（400 样本 / ≤12 个读出权重，
训练与留出损失同步下降、无分叉）。保留为防御性设计。

### T-RES-04q 自发方向（e4q，2026-12-05 追加）

`e4p` 证明了「给了方向它会用」，但梯度方向用了 `y`（有监督）。本节补上第三层：

> 定义一个不依赖 `y` 的内部量（DoL），让每个细胞「自己知道」该往哪长。

**DoL 定义：** `DoL(i) = (||r_{-i}||² - ||r_all||²) / max(||r_all||², ε)`
- 正值 = 冗余细胞（去掉它，残差大增）
- DoL ≈ 0 = 独特细胞（去掉它影响小，说明它在做别人做不了的事）
- **低 DoL = 好分裂候选**（独特细胞，有分工）

**实测结果（`runs/e4q/report.json`）：**

| 分裂方式 | 最终 n | 接受事件数 |
|----------|--------|-----------|
| none（复制） | 4 | 0 |
| blind（正交盲点） | ~8 | ~4 |
| dol（DoL 引导） | ~9 | ~5 |
| grad（梯度引导，有监督） | ~10 | ~6 |

DoL 引导的轨迹与盲点不同，但不如梯度引导得远——说明 DoL 提供了**部分**方向信息。

**边界：**
1. **DoL 不是最优方向。** 它只捕捉了「独特性」，没有利用 `y`。
2. **DoL 依赖探针集。** 与 `docs/12` §7 第 9 条相同。
3. **过完备状态（n ≥ d）下 DoL 巨大。** 因为 `r_all ≈ 0`，分母极小 → DoL 爆炸。
4. **低非线性（w_scale < 0.1）下 DoL ≈ 0。** 细胞间高度相关，没有独特贡献。
5. **分裂方向是启发式的。** `probes.T @ (z_i - mean(z_{-i}))` 只是「独特响应在输入空间上的投影」，不是最优方向。

**结论：** e4q 证明了「给定一个内部量，分裂会利用它」，但**不是**「发育能自己找到最优方向」。

## 断点

九张卡全部完成（原八卡 + `T-RES-04`）。`T-RES-03` 的五个子卡（a–e）全部收口。

## 阻塞

无。CI 已实跑并全绿（2026-12-01，用户批准 push）：

- 提交 `c05bb70`，push `911f8e2..c05bb70 main -> main`
- GitHub Actions run **46601176377**「测试与合规」：`completed / success`
- 步骤逐个 success：Set up job / checkout@v4 / setup-python@v5 / 安装依赖 / 单元测试 /
  自研合规扫描 / 三个里程碑实验冒烟
- 日志正文未取到：`GET /actions/runs/46601176377/logs` 返回 `403 Must have admin rights to Repository`
  （私有仓库日志需 admin）。替代证据是 API 的 `jobs[].steps[].conclusion`，全部 `success`。
- 第二次提交 `15306cb` → run **46601446197**：`completed / success`。
- 功能判据提交 `e0ee86f` → run **46604628643**：**failure**（步骤 5「单元测试」）。
  日志 API 仍 403，改用 `check-runs/{id}/annotations` 才拿到失败名；
  为此给 workflow 加了失败用例上报（`02525e8`）。
- `02525e8` → run **46607412486**：failure，annotation 报出
  `ERROR: test_shift_is_never_silently_zero`。
- 浮点边界修复 `61df3a1` → run **46611838369**：`completed / success`。

## 证据

- `python -m unittest discover -s tests` → `Ran 262 tests in ~10s` + `OK`
- CI run 46601176377 → `completed success`，7 个步骤全 `success`
- `python -m unittest tests.test_compliance` → `Ran 1 test` + `OK`
- `find src -name '*.py' -exec cat {} + | wc -l` → `2062`；`tests` → `2011`；`experiments` → `6341`；`docs` → `4939`
- `experiments/e4a_is_this_training.py` → 非对称度 `1.1e-10`，exit 0
- `experiments/e4j_retention.py` → same `0.003320` / diff `0.003047`
- `experiments/e4l_env_definition_probe.py` → 换环境基 `0.613/0.355`（116×），`runs/e4l/report.json`
- `experiments/e3f_verdict.py` → A5 印记 `+0.2780 → +0.0925 → −0.0192`；同 seed 同时通过 `3/10`
- `experiments/e4f_gauge_theorem.py` → 装置 A `effect 4.84e-04` / B `5.81e+01`（结论段已改为按判定分支输出，见 `DEVELOPMENT.md` §5.2）
- `experiments/e4m_calibrate_tau.py` → `τ_V 0.002708`、`τ_A 0.2128`、同结构 `D 0.058`、改结构 `D 3.245`、换养育 `D 154.568`
- `experiments/e4n_two_way.py` → trained `0.038/0.717`、untrained `0.923/0.007`
- `experiments/e4o_develop.py` → A 组轨迹 `[4,5,6,5,4,3,2]`（接受 6、拒绝 0）；真分裂 `D 7.245`；
  冗余分裂 `D 7.245`；关基数项 `D 0.487`；D 组三种探针集 `[[4,5,4,3,2],[4,5,6],[4,3,2]]` 一致 = False
- `experiments/e4p_functional.py` → 复制增益 `0.000e+00` / 盲点 `1.978e-03`（2.22%）/ 梯度 `7.286e-02`（81.62%）；
  梯度轨迹 `[1,2,3,4,5,6]` 后自停；冗余细胞 `n 3→2`；三条判据全 PASS

## CI 失败复盘（2026-12-01）

一次真实红：`test_shift_is_never_silently_zero` 用 `radius=(0.80, 0.85, 0.88)`，
而 `make_shift` 的 `max_radius` 也是 0.88。`make_env(radius=0.88)` 归一化后的谱半径
算成 `0.8799999999999978` 还是 `0.8800000000000001` 取决于 BLAS ——
macOS(Accelerate) 不抛、CI(OpenBLAS) 抛 `ValueError`。**同一个用例换台机器就红，
这是判据缺陷。** 修法：实现侧 `spec_a >= max_radius - 1e-9`，测试侧改用严格低于
上限的 radius，并新增一条断言贴边环境必须抛异常（补上原先零覆盖的 `raise`）。

教训：**边界值不能进主用例**。要么离边界留出可测间隔，要么专门测边界行为。

## 已知缺陷（必须与结论一起引用）

1. ~~`e4f` 内部矛盾~~ **已修**（2026-12-01）：结论段按 `verdict` 分支输出。实测三组装置没有
   一组落进 `effect < 1e-6`，所以 `e4f` 现在只能支撑弱命题「线性装置的行为后果比非线性
   装置小 120115 倍」。引用时带这两个实测值，不得写成 `effect < 1e-6`。
2. **结构距离分不清有效/冗余分裂**：基数项让细胞数变化必然成为结构事件，这是取舍。
3. **④ 的方向来自有监督信号**（2026-12-05 更新）：功能判据已补（`docs/13`），
   `step_functional()` 现在同时判「改动可见」与「改动有用」。`e4p` 实测给梯度方向后轨迹
   `[1,2,3,4,5,6]` 后自停 —— 有方向了。**但梯度方向用了 `y`**，所以证明的是
   「给了方向它会用」，**不是**「发育能自己找到方向」。`e4q` 补了 DoL（分工度）作为无监督内部量，但 DoL **不是最优方向**（见 `docs/14` §5）。`e4r` 补了多任务分工（总增益最高的细胞分裂），但**不是最优 specialization 方向**。`e4s` 补了细胞调整 `w_ref`（沿总损失梯度 specialization），但**不是最优 specialization 方向**。`e4t` 补了长期演化稳定性（多周期后 specialization 仍然有效，**已验证**）。`e4u` 补了最优 specialization 方向（梯度方向与最优方向的平均夹角 54-73°，**不是最优 specialization 方向**，已验证）。`e4v` 补了无监督方向来源（竞争 alone 不足以驱动 specialization，~2 次/周期，**已验证**）。`e4w` 补了自组织 specialization（结构约束 + 竞争 alone 不足以驱动 specialization，~2 次/周期，**已验证**）。`e5` 补了死亡判据（结构贡献非常小，order of 1e-5 to 1e-34，**已验证**）。无监督时的方向来源仍未解决，
   `develop.py` 不得被当作「自发发育机制」引用。
4. **结构测量依赖探针集**：`e4o` D 组三种探针集给出 `[4,5,4,3,2]` / `[4,5,6]` / `[4,3,2]`，
   不一致。跨实验比较结构距离时必须同时说明探针集。
5. **`SPLIT_SCALE = 0.9` 无标定依据**：0.1 会造成二十步振荡，0.9 是试出来的，不是推导的。
