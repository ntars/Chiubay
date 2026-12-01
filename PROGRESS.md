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
| T-RES-03e | DONE | `src/child/develop.py` 215 行 + `tests/test_develop.py` 18 项 + `experiments/e4o_develop.py` |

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

## 断点

八张卡全部完成。`T-RES-03` 的五个子卡（a–e）全部收口。

## 阻塞

无。CI 已实跑并全绿（2026-12-01，用户批准 push）：

- 提交 `c05bb70`，push `911f8e2..c05bb70 main -> main`
- GitHub Actions run **46601176377**「测试与合规」：`completed / success`
- 步骤逐个 success：Set up job / checkout@v4 / setup-python@v5 / 安装依赖 / 单元测试 /
  自研合规扫描 / 三个里程碑实验冒烟
- 日志正文未取到：`GET /actions/runs/46601176377/logs` 返回 `403 Must have admin rights to Repository`
  （私有仓库日志需 admin）。替代证据是 API 的 `jobs[].steps[].conclusion`，全部 `success`。

## 证据

- `python -m unittest discover -s tests` → `Ran 121 tests in 7.662s` + `OK`
- CI run 46601176377 → `completed success`，7 个步骤全 `success`
- `python -m unittest tests.test_compliance` → `Ran 1 test` + `OK`
- `find src -name '*.py' -exec cat {} + | wc -l` → `1831`；`tests` → `1822`；`experiments` → `6066`
- `experiments/e4a_is_this_training.py` → 非对称度 `1.1e-10`，exit 0
- `experiments/e4j_retention.py` → same `0.003320` / diff `0.003047`
- `experiments/e4l_env_definition_probe.py` → 换环境基 `0.613/0.355`（116×），`runs/e4l/report.json`
- `experiments/e3f_verdict.py` → A5 印记 `+0.2780 → +0.0925 → −0.0192`；同 seed 同时通过 `3/10`
- `experiments/e4f_gauge_theorem.py` → 装置 A `effect 4.84e-04` / B `5.81e+01`（结论段已改为按判定分支输出，见 `DEVELOPMENT.md` §5.2）
- `experiments/e4m_calibrate_tau.py` → `τ_V 0.002708`、`τ_A 0.2128`、同结构 `D 0.058`、改结构 `D 3.245`、换养育 `D 154.568`
- `experiments/e4n_two_way.py` → trained `0.038/0.717`、untrained `0.923/0.007`
- `experiments/e4o_develop.py` → A 组轨迹 `[4,5,6,5,4,3,2]`（接受 6、拒绝 0）；真分裂 `D 7.245`；
  冗余分裂 `D 7.245`；关基数项 `D 0.487`；D 组三种探针集 `[[4,5,4,3,2],[4,5,6],[4,3,2]]` 一致 = False

## 已知缺陷（必须与结论一起引用）

1. ~~`e4f` 内部矛盾~~ **已修**（2026-12-01）：结论段按 `verdict` 分支输出。实测三组装置没有
   一组落进 `effect < 1e-6`，所以 `e4f` 现在只能支撑弱命题「线性装置的行为后果比非线性
   装置小 120115 倍」。引用时带这两个实测值，不得写成 `effect < 1e-6`。
2. **结构距离分不清有效/冗余分裂**：基数项让细胞数变化必然成为结构事件，这是取舍。
3. **④ 发育没有方向**：`step()` 只判「改动是否可见」，不判「改动是否更好」。`e4o` 实测
   轨迹 `[4,5,6,5,4,3,2]` —— 先长胖到 6 个细胞再连锁剪回 2，冗余分裂与有效分裂同样通过。
   接功能后果之前，`develop.py` 不得被当作「发育机制」引用。
4. **结构测量依赖探针集**：`e4o` D 组三种探针集给出 `[4,5,4,3,2]` / `[4,5,6]` / `[4,3,2]`，
   不一致。跨实验比较结构距离时必须同时说明探针集。
5. **`SPLIT_SCALE = 0.9` 无标定依据**：0.1 会造成二十步振荡，0.9 是试出来的，不是推导的。
