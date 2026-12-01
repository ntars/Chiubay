[简体中文](README.md) | [English](README_EN.md)

# Chiubay (玖白)

**A long-term individual AGI research effort: no off-the-shelf models, no pretraining — everything from the lowest-level math up to the training loop is written in-house, growing on its own the way a child does.**

> **Description**
>
> `玖白 Chiubay：由个人长期推进的 AGI 通用智能研究——不使用现成模型、不依赖预训练，从最底层数学运算到训练循环全部自行编写，每轮实验全套留存。 | Chiubay: individual AGI research — no pretrained models; every layer from raw math to the training loop is in-house.`
>
> **Topics** (20, English only)
>
> `agi`、`agi-research`、`artificial-life`、`autograd`、`backpropagation`、`cognitive-architecture`、`cognitive-science`、`developmental-ai`、`from-scratch`、`intrinsic-motivation`、`local-first`、`machine-learning`、`neural-network`、`no-pretraining`、`numpy`、`open-research`、`python`、`reproducible-research`、`research`、`single-developer`

![Status](https://img.shields.io/badge/status-research%20prototype-yellow?style=flat-square)
[![License](https://img.shields.io/badge/license-Apache--2.0%20%2F%20MIT-blue?style=flat-square)](./LICENSING.md)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-2.5-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)

> **Current state (must read)**: `0.0.1`. **Only the tooling layer is complete; only one of the six loops has code, and that one has been self-proven not to be novel.**
>
> | Layer | Status | Location |
> |---|---|---|
> | M0 in-house tensor stack | ✅ Complete, covered by regression tests | `src/runtime/` (519 lines) |
> | M1 LSE / M2 sandbox | 🔁 Marked `DELETE` (MDP framework legacy) | `src/child/` (1387 lines) |
> | ③ Identity loop (E3) | ❌ `CONVENTIONAL`: mathematically just training | `experiments/e3e_redesign.py`, `e3f_verdict.py` |
> | Loops ①②④⑤⑥ | ⬜ Still on paper | Only in `docs/09` |
> | Other half of the two-cycle thesis (E5) | ⬜ Not started | — |
> | Human-level AGI | ❌ Not a current delivery commitment | — |

> ## ⚠️ The single most important self-assessment (v4.3, 2026-11-27)
>
> **The only mechanism that currently has code (loop ③, the identity loop) is mathematically just training — not something new.**
>
> - Asymmetry of the update field's Jacobian = **1.1e-10** → it is the exact negative gradient of `L = mean(‖y−Wx‖²)`
> - Relative difference between analytic and numerical gradients = **5.5e-10**
> - "Plasticity layering" (a different η per cell) is merely a per-coordinate positive rescaling; asymmetry stays at 1e-10
> - "Locking" (η→0) is a degenerate gradient field
>
> In other words: **one layer of linear regression + SGD + learning-rate annealing + a frozen table. Widrow–Hoff, 1960.**
> Layering, annealing and locking are all scheduling policies; none of them takes it off the "going downhill" path.
>
> Four attempts to create a property that is "not training" (adding an antisymmetric term, adding η decay, adding amplitude limits) **all failed**, and the failure is structural: gradients and rotation share the same parameters, so they inevitably destroy each other.
>
> The verdict method, the complete record of the four failures, and "what must be done for this to be different" are in
> [**docs/11-与训练的边界.md**](docs/11-与训练的边界.md).
>
> On the claim that "the mechanism is new", this project currently **scores zero**. Only two things are of value:
> turning the criteria into something a machine can check (32 invariants), and pinning down "what does not count as innovation".

A note on the name: the Chinese name 「玖白」 is a complete given name. The English name Chiubay is a Wade–Giles-style transliteration variant, pronounced "chew-bay". 「玖」 means nine, 「白」 means blank: starting from a blank sheet, growing year by year.

---

## 1. Project Name and Positioning

**What it is**: a single-machine, single-person, zero-framework research repository on the development of intelligence. Not a product, not a framework, not a callable model.

| Dimension | Positioning |
|---|---|
| **Subject** | How intelligence grows its own structure from a blank sheet |
| **Method** | Six-loop architecture (body / coupling / identity / development / education / metabolism), one numbered experiment per loop |
| **Hard floor** | Entirely on one Apple M5 Max; no torch / JAX / TF / transformers / sklearn / gymnasium / any pretrained weights |
| **Deliverable** | Only the "cycle-one infant" is a deliverable; human-level AGI is not a promise |
| **Attitude** | When it does not work, write down why; withdrawn conclusions stay in the repository as counter-examples |

**One-line positioning**: a research repository that hand-builds developmental mechanisms out of the plainest mathematics and hands over its own failures along with its results.

**Current version**: `0.0.1` (no tags) ｜ **Maintenance**: single-person long-term research, irregular cadence ｜ **Default branch**: `main`

**Naming**: 「玖」 is nine, 「白」 is blank — starting from a blank sheet, growing year by year. The Chinese name 「玖白」 is a complete given name; Chiubay is a Wade–Giles-style variant pronounced "chew-bay".

---

## 2. Introduction

### 2.1 Background

The prevailing AI route is "bigger model + more data + stronger pretraining". That route produces powerful tools, but it does not answer one question: **how does the structure of intelligence grow by itself?**

If "growing by itself" is the object of study, pretraining has to go: pretraining has already poured the structure in, so whatever you observe afterwards is an echo of what was poured in. This project therefore starts from zero — tensors, backpropagation, optimizers, the training loop all hand-written, with NumPy serving only as a math engine.

### 2.2 Problems addressed

| Problem | Common approach | This project |
|---|---|---|
| Where structure comes from | Hand-designed topology + pretrained weights | Local prediction error triggers split / prune / migrate (④, not implemented) |
| How experience becomes irreversible | Freeze parameters after sufficient training | "Identity": some cells lock, early experience written into structure (③, disproven as training) |
| Where goals come from | External reward / loss | Self-maintenance has a cost, goals arise internally (⑥, not implemented) |
| How education avoids transmitting behaviour | Demonstrate directly / give rewards | Parents shape only the environment, not behaviour (⑤, not implemented) |
| How different nurture yields different forms | — | Two-cycle thesis: same initial structure + different nurture → different adult forms (E5, not done) |

### 2.3 State in one sentence

**The only mechanism with code (loop ③) is mathematically just training, so on "the mechanism is new" this project scores zero.** What remains valuable is exactly two things: the criteria system that pins down "what does not count as innovation" (`docs/11`), and 32 machine-checkable invariants (`tests/test_e3_invariants.py`).

---

## 3. Core Features

### 3.1 Implemented

| Feature | Description | Location |
|---|---|---|
| In-house tensor stack | `Tensor` + handwritten backprop, covering add/sub/mul/div/pow/matmul, broadcasting, relu/sigmoid/tanh/exp/log/softmax, sum/mean/reshape/transpose | `src/runtime/tensor.py` (308 lines) |
| Layers and containers | `Linear`, `ReLU`, `Sigmoid`, `Tanh`, `LayerNorm`, `Sequential`, `Module` parameter traversal | `src/runtime/nn.py` (86 lines) |
| Optimizers | `SGD` (with momentum), `Adam` (configurable β₁/β₂/ε) | `src/runtime/optim.py` (49 lines) |
| Losses | `cross_entropy`, `mse`, `log_softmax` | `src/runtime/losses.py` (44 lines) |
| Checkpoints | `save_checkpoint` / `load_checkpoint` (with `meta`) | `src/runtime/serialization.py` (32 lines) |
| E3 verdict apparatus | Predictive LMS + local η decay + anchor pinning + gate + identity-layer hard lock, five `mode` ablations | `experiments/e3v3_core.py` |
| Training-detection tool | Helmholtz decomposition: central-difference Jacobian → asymmetry → is it a gradient field | `experiments/e4a_is_this_training.py` |
| Gauge-freedom test | Effect measurement on three devices (linear gating / tanh nonlinearity / soft permutation) | `experiments/e4f_gauge_theorem.py` |
| Non-conservative verdict | B-grad / B-heur / B-flip variants, differing only in `dc` | `experiments/e4g_gauge_escape.py` |
| Erasure and retention tests | Whether identical late environment erases early differences (retention ratio) | `experiments/e4h_retention.py`, `e4j_retention.py`, `e4k_sensitivity.py` |
| Compliance static scan | AST scan of `src/`, forbidding off-the-shelf ML imports | `tests/test_compliance.py` |
| Invariant tests | 32 E3 invariants: learning must not collapse to zero, gate must not be a no-op, criteria must not pass trivially, signal must exceed the noise floor, etc. | `tests/test_e3_invariants.py` |

### 3.2 Not implemented

- Loop ④ development (split / prune / migrate on local error) — **prerequisite for ③, highest priority**
- Loop ① body (finite activity budget), ② coupling (dual channel, no obs/action/reward), ⑤ education (environment shaping only), ⑥ metabolism (intrinsic cost)
- Formal definition of structural distance (`docs/10` §6-2)
- Death criterion (`docs/10` §6-1)
- E5 multi-environment matrix (the other half of the two-cycle thesis)

---

## 4. Core Characteristics

### 4.1 Fully in-house, machine-checkably compliant

**Value**: proves "no off-the-shelf framework" is a constraint enforced on every commit, not a slogan.

**Implementation**: `tests/test_compliance.py` parses every `.py` under `src/` with Python's `ast`, intersects the top-level module names of `Import` / `ImportFrom` with the blacklist `{torch, tensorflow, jax, transformers, sklearn, gymnasium, autograd, keras}`, and fails `assertEqual` with the offending file and line if the intersection is non-empty. **The scan target is the source AST, not `pip freeze`** — bypassing it requires editing source code, not setting an environment variable.

**Differentiation**: the common practice is to declare "no frameworks used" in the README, or grep the dependency list in CI; both can be bypassed by transitive dependencies (`sklearn` pulls `scipy`; `gymnasium` pulls optional `torch` deps). This project scans **the import statement itself**, and additionally bans `autograd` — because an autodiff library would replace the hand-written backprop that is the point of the project.

**Evidence**: `.venv/bin/python -m unittest tests.test_compliance -v` → `Ran 1 test ... OK`.

### 4.2 Hand-written backpropagation, per-operator gradients

**Value**: gradients are not "given" by a framework — every operator's partial derivative is written in the code, so any non-gradient rule can be substituted later.

**Implementation**: in `src/runtime/tensor.py`, each operator captures what it needs in a closure during the forward pass; `backward()` traverses in topological order from the scalar root and calls the stored closures; `_accumulate` handles accumulation and broadcast reduction (`_unbroadcast` sums dimension by dimension back to the original shape). `Tensor.__init__`'s `requires_grad` decides graph membership; `detach()` cuts the graph.

**Differentiation**: Micrograd-style scalar autodiff builds a node per element, so a 64×64 matmul creates 4096 nodes. This project builds the graph at **tensor granularity**, so the node count equals the operator count, not the element count — which is why it reaches 15k+ steps/s on plain NumPy (see §12).

**Evidence**: `tests/test_tensor.py`, 6 cases, covering broadcasting, chain rule, `detach`, and `zero_grad`.

### 4.3 A mathematical criterion for "is this training" (Helmholtz decomposition)

**Value**: turns "isn't this just training?" from rhetoric into one reproducible number.

**Implementation**: `experiments/e4a_is_this_training.py`. Let the update field be `F(W) = E[ΔW | W]`; flatten `W` into a vector at `W₀` and take the central-difference Jacobian `J[a,b] = ∂F_a/∂W_b`. The criterion:

```text
J symmetric    ⟺  F is a gradient field ⟺  ∃L with F = −∂L/∂W  ⟺  this is training
J asymmetric   ⟹  curl F ≠ 0           ⟹  no L exists          ⟹  this is not training
```

**Differentiation**: the usual way to judge "is this RL" is to look for a `reward` variable, and "is this supervised" to look for `labels` — both can be bypassed by renaming. Jacobian symmetry is a **geometric property of the field**; renaming, layering, and freezing do not change it.

**Evidence**: measured over a 72-dimensional parameter space:

| Rule | Asymmetry | Verdict |
|---|---|---|
| LMS (uniform η=0.30) | 1.1e-10 | training |
| LMS (η=0.05) | 1.1e-10 | training |
| Per-cell η layering (0.3 / 0.003 mixed) | 1.2e-10 | training |
| Per-cell η all zero (= frozen) | 0.0 | training (degenerate) |
| LMS + antisymmetric rotation (artificial counter-example) | 2.0 | not training |

Analytic cross-check: the relative difference between the exact gradient of `L = (1/(S·n))·Σ err²` and the per-cell rule = **5.5e-10**, i.e. machine precision.

### 4.4 32 invariants: preventing self-deception

**Value**: the most common research failure is not miscalculation — it is **reading numbers off a broken apparatus**. Six such incidents are encoded here as assertions.

**Implementation**: `tests/test_e3_invariants.py`, 32 `def test_` functions, each corresponding to a real incident. The core ones:

| Invariant | Incident prevented |
|---|---|
| Learning must not collapse to zero (`‖w‖ > 1e-6`) | v1/v2's fixed point was `w=0`; the measured "irreversibility" was collapse residue |
| Gate must not be a no-op | A `use_layer` bug containing `frozen_eta` made "gate alone suffices" an illusion |
| Criteria must not pass trivially | "late/early < 0.20" also passes when neither side has learned |
| Signal must exceed the noise floor (S/N > 1) | With d=24 the signal was 0.13 < misadjustment 0.26, so nurture was unmeasurable |
| Constant η must not converge | LMS with constant η=0.30 stops at the misadjustment floor of 0.39–0.45 |
| η decay must converge within 2000 steps | The "steady-state misadjustment floor" was once misread as "needs 30k steps" |
| `imprint`'s zero point must be unbiased | The zero is at `w=0` (−0.0245), not at `w=A` (−1.0) |
| A3/A5 must be measured on different cells | A negative imprint on locked cells is evidence *for* A3; averaging them together lets the sign eat the positive |

**Differentiation**: most research repositories test "does the function work" (shapes, gradient values). These invariants test **"does the measurement apparatus still have resolving power"** — they do not guarantee correctness, only that a conclusion is not apparatus noise.

**Evidence**: `.venv/bin/python -m unittest tests.test_e3_invariants` → `Ran 32 tests ... OK`.

### 4.5 Conclusions get retracted, retractions stay on file

**Value**: a research repository's credibility comes from whether it catches its own past errors.

**Implementation**: `docs/10-地基缺口与E3复查.md` §2 / §10 and the `retracted` field of `experiments/e3f_verdict.py` record every overturned number with its reason. Retracted scripts are renamed `*_v1_retracted.py` or gated by an environment variable:

```python
ALLOW_RUN = os.environ.get("CHIUBAY_ALLOW_RETRACTED") == "1"   # e3_identity_v3.py
ALLOW_RUN = os.environ.get("CHIUBAY_ALLOW_E4E") == "1"          # e4e_structure_vs_param.py
```

A default run refuses to execute and prints the retraction reason. The code stays, but cannot pollute new conclusions.

**Differentiation**: the common approach is to delete the failed branch (`git revert` or `rm`). Deleting is permission to repeat the mistake. This project's treatment: **keep the code, refuse to run it by default, write the reason into the docs**.

**Evidence**: commits such as `docs: 按实测修正测试数与项目现状` in `git log --oneline`; `docs/10` §10.0 lists why all three versions were voided.

### 4.6 Single-machine reproducible, no external randomness

**Value**: anyone who clones it gets the same number from the same seed — no GPU, no weight downloads.

**Implementation**: all randomness goes through explicitly passed `np.random.default_rng(seed)`. `runs/` artifacts are excluded by `.gitignore`, but every `report.json` has a fixed schema and is directly diffable. `make_shift` in `experiments/e3v3_core.py` **raises rather than silently returning zero** when the rank-1 nurture is infeasible — a lesson from v2, where silent zeroing let experiments "finish" while measuring nothing.

**Differentiation**: in most research code randomness is scattered across global state, so a NumPy patch bump can change the numbers. Here the seed is the first argument of every generator: `make_env(seed)` / `make_shift(seed)` / `develop(seed, ...)`.

**Evidence**: `tests/test_checkpoint.py` verifies save/load round-trip; `runs/*/report.json` holds the raw measured artifacts.

---

## 5. Design Details and Engineering Trade-offs

### 5.1 Why write a tensor stack from scratch instead of using one

**Scenario**: M0 had to verify that a training loop can close without a framework.

**Approach**: 519 hand-written lines in `src/runtime/`, with NumPy used only for memory blocks, indexing, element-wise ops and the underlying BLAS.

**Reason**: what needs replacing later is precisely the core — the backprop rule. With PyTorch you would either subclass `autograd.Function` (constrained by framework scheduling) or bypass it and hand-write anyway (in which case you should have started there). 519 lines buys a degree of freedom worth more than the time saved.

### 5.2 Why M1/M2 code is marked `DELETE` but not deleted

**Scenario**: M1 (LSE layer) and M2 (GridWorld + REINFORCE) rest on the `(obs, action, reward)` triple, which fundamentally conflicts with the "three cancellations" of v3.0 (cancel the triple, cancel training, cancel teaching).

**Approach**: `src/child/` keeps 1387 lines with `DELETE` in the file headers; `docs/03` / `docs/04` keep the acceptance records; neither enters the mainline.

**Reason**: this code is the physical evidence for *why* the MDP framework was abandoned. Delete it and any future discussion of "should we introduce reward" loses its counter-material. The cost of keeping is a slightly larger repo; the cost of deleting is walking into the same pit twice.

### 5.3 Why the blacklist includes `autograd`, not just DL frameworks

**Scenario**: `autograd` is an autodiff library on NumPy, technically not a deep-learning framework.

**Approach**: added to `FORBIDDEN` in `tests/test_compliance.py`.

**Reason**: the core asset here is the gradient-replaceability that hand-written backprop provides. Importing `autograd` makes that statement false immediately — even for numerical cross-checks, it leaves a second gradient implementation in the code, and afterwards no "non-gradient rule" experiment can say whose contribution it is.

### 5.4 Why Jacobian symmetry, not behavioural observation

**Scenario**: needing to show oneself and others whether ③ is actually new.

**Approach**: `experiments/e4a_is_this_training.py` computes the central-difference Jacobian and checks symmetry; followed by an analytic gradient cross-check.

**Reason**: behavioural observation ("it looks like it oscillates", "it looks path-dependent") cannot separate "genuinely non-conservative" from "conservative field with too large a step". Measured: an antisymmetric term with κ=1e-3 made "still moving" look true, but the κ=0 control was moving too — that's not a limit cycle, it's steady-state misadjustment jitter at constant η. **Only the field's geometric property separates the two.**

### 5.5 Why equal dose + equal consolidation for irreversibility

**Scenario**: the original A3 design compared the effect of an early window against a late window.

**Approach**: `experiments/e3e_redesign.py` fixes dose at 4000 steps and consolidation at 6000 steps, changing only the window's age.

**Reason**: in the old design the early window was followed by 25,700 recoverable steps while the late window had 800. The measured "irreversibility" was actually "insufficient recovery time". After the redesign: late/early = 0.022 at `D_lock=0.25` and 0.034 at `0.40`, against a criterion of 0.20 — **an order of magnitude apart, so A3 finally holds**.

### 5.6 Why "A3 and A5 coexist" requires the same seed to pass both

**Scenario**: at `D_lock=0.075`, A3=0.055 (criterion 0.20) and A5=0.155 (criterion 0.15) — both "just pass".

**Approach**: `joint_test` in `experiments/e3f_verdict.py` evaluates `A3_pass and A5_pass` per seed over 10 seeds.

**Reason**: pass rates of 60% and 70% with a joint pass of 3/10 is the joint probability of two independent boundary jitters (upper bound 0.6×0.7=0.42, measured lower) — not a mechanism. **"Each criterion can pass under some parameter setting" is not "the two criteria can pass together". This was the most expensive lesson in the project.**

### 5.7 Why `d=12` rather than `d=24`

**Scenario**: a rank-1 nurture perturbation at d=24 dilutes the signal to `‖S_i‖ ≈ 0.13`, while LMS steady-state misadjustment is 0.24–0.26, giving S/N = 0.50.

**Approach**: `CFG["d"] = 12` with `amp=2.5` and `gamma=2.0` in `experiments/e3v3_core.py`, raising S/N to 1.70.

**Reason**: below S/N = 1, every "imprint" number is misadjustment, not signal. This is not "tuning parameters to make results look good" but **first giving the measurement apparatus resolving power** — otherwise every later conclusion is meaningless.

### 5.8 Why `gamma` is explicitly annotated as a calibration result

**Scenario**: `CFG["gamma"] = 2.0` affects the η decay curve.

**Approach**: the code comment states S/N = 1.18 at `gamma=1` and 1.70 at `gamma=2`, plus the note "not tuning parameters to make metrics look good".

**Reason**: tuning is not a sin; **not labelling tuning is**. Anyone reading that line can judge whether the number exists to "give the apparatus resolving power" or to "make the conclusion look good" — the two have entirely different legitimacy.

### 5.9 Why `make_shift` raises when infeasible

**Scenario**: rank-1 nurture can push the composite dynamics' spectral radius past 0.88 for some seeds, making the environment diverge.

**Approach**: `make_shift` bisects on a scaling factor and does `raise ValueError` if the factor collapses toward zero (`lo <= 1e-9`).

**Reason**: v2 returned a zero matrix. The experiment "finished" while the nurture perturbation was effectively absent, and the measured "no difference" was misread as "nurture has no effect". **Silent degradation is far more dangerous than a crash.**

### 5.10 Why experiment scripts put conclusions in their docstrings

**Scenario**: 21 scripts in `experiments/`, spanning months.

**Approach**: every script's header docstring states "why this must be done", "what the apparatus is" and "what the conclusion is", including failure reasons.

**Reason**: `git log` records what changed, not what was being thought. Six months later, that prose is the only thing preventing a repeat of the same mistake. The docstring in `e3f_verdict.py` runs to 100 lines, 60 of which enumerate "which three numbers this round overturned".

### 5.11 Why `runs/` keeps a fixed structure but is not committed

**Scenario**: artifacts are the key evidence for whether a conclusion is reproducible.

**Approach**: `.gitignore` excludes `runs/`; each experiment writes `runs/<id>/report.json` with a fixed field schema.

**Reason**: artifacts run to tens of MB and would slow clones; a fixed schema means anyone can re-run and `diff` against the historical record. **Evidence need not be committed, but the format must be stable.**

### 5.12 Why there is no `pyproject.toml`

**Scenario**: modern Python projects are packaged by default.

**Approach**: only `requirements.txt` (one line: `numpy>=2.0,<3`).

**Reason**: this repo is not a library to `pip install`, it is a research record. Packaging would invite the misunderstanding that it is a usable tool, when its actual state is "an exploration of a mechanism that has not yet succeeded". One line of `requirements.txt` says everything: install NumPy.

---

## 6. Tech Stack and Dependencies

### 6.1 Runtime environment (measured)

| Item | Value |
|---|---|
| Machine | Apple M5 Max |
| Unified memory | 128 GiB |
| Accelerator | No CUDA, no external cluster (Metal unused in this repo) |
| Python | 3.13.12 |
| NumPy | 2.5.5 |

### 6.2 Dependencies

| Dependency | Constraint | Purpose | Licence |
|---|---|---|---|
| NumPy | `>=2.0,<3` | memory blocks, indexing, element-wise ops, underlying BLAS | BSD-3-Clause |

**NumPy is the only third-party runtime dependency.**

### 6.3 Explicitly banned

| Category | Banned | Reason |
|---|---|---|
| DL frameworks | torch, tensorflow, jax, keras | would replace hand-written backprop |
| Autodiff | autograd | ditto, and leaves a second gradient implementation |
| Model libraries | transformers | includes a pretrained-weight pathway |
| Classic ML | sklearn | turns "hand-built mechanism" into "library call" |
| Environment libs | gymnasium | hard-binds the `(obs, action, reward)` triple |
| Weights | any pretrained checkpoint | the structure has already been poured in |

### 6.4 Development tools

| Tool | Purpose |
|---|---|
| `unittest` | test framework (stdlib, no third-party test deps) |
| `ast` | compliance static scan (stdlib) |
| git | version control; experiments committed one by one |

---

## 7. Installation and Deployment

### 7.1 Prerequisites

- Python **3.13+** (the code uses `from __future__ import annotations` and `X | None`; 3.10+ would also work, but the measured environment is 3.13.12)
- No GPU, no compilation, no model downloads

### 7.2 Installation

```bash
git clone https://github.com/ntars/Chiubay.git
cd Chiubay
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 7.3 Verify the installation

```bash
.venv/bin/python -m unittest discover -s tests      # expect OK (139 tests)
.venv/bin/python tests/test_compliance.py           # expect OK (compliance scan)
```

### 7.4 Deployment

**This repository has no deployment form.** It is not a service, not a library, and produces no executable artifact. The only way to use it is to enter the directory and run experiment scripts (see §8).

For offline use: `pip download numpy` and install it offline; there are no other dependencies.

---

## 8. Quick Start

### 8.1 Run the full regression

```bash
cd /Users/ntars/Documents/Github/Chiubay
.venv/bin/python -m unittest discover -s tests -v
```

Expect: `Ran 139 tests ... OK`. Breakdown in §12.1.

### 8.2 Minimal tensor-stack example

```bash
.venv/bin/python experiments/m0_xor.py
```

XOR on the in-house stack, verifying the "forward + hand-written backprop + optimizer" loop. This is the M0 acceptance item.

### 8.3 The current mainline verdict experiment

```bash
.venv/bin/python experiments/e3f_verdict.py
```

Three blocks of output:

1. Locking's isolated effect on A5: `D_lock=0.00` → A5 imprint **+0.278**; `0.10` → **+0.0925**; `0.15` → **−0.0192**
2. Per-seed A3/A5 joint judgement over 10 seeds → **3/10**
3. Verdict: **"not coexisting (boundary jitter, not a mechanism)"**

Results are written to `runs/e3f/report.json`.

### 8.4 Run "is this training?"

```bash
.venv/bin/python experiments/e4a_is_this_training.py
```

Expect asymmetry **1.1e-10** for ③ (training) and **2.0** for the antisymmetric counter-example (not training).

### 8.5 Run the compliance scan

```bash
.venv/bin/python -m unittest tests.test_compliance -v
```

If any banned library is imported under `src/`, the test fails and prints `file: import module`.

### 8.6 Historical experiments (gated by default)

```bash
# Retracted experiments require an explicit gate
CHIUBAY_ALLOW_RETRACTED=1 .venv/bin/python experiments/e3_identity_v3.py
CHIUBAY_ALLOW_E4E=1 .venv/bin/python experiments/e4e_structure_vs_param.py
```

**Not recommended**: these conclusions are void (fixed point at `w=0`, or the device is a gauge degree of freedom). Kept on file only.

---

## 9. Configuration

### 9.1 No configuration files

This repository has **no `config.json` / `*.toml` / `*.yaml`**. Every adjustable value is stated explicitly in an experiment script's `CFG` dict, or edited directly on the command line. Reason: config files make "which parameter set was this run with" untraceable; in code, every change must go through git.

### 9.2 E3 core parameters (`CFG` in `experiments/e3v3_core.py`)

| Key | Default | Meaning | Note |
|---|---|---|---|
| `d` | `12` | environment dimension | derived from S/N calibration, see §5.7 |
| `n_cells` | `6` | number of cells (each predicts one coordinate) | — |
| `t_total` | `14000` | total steps | — |
| `eta0` | `0.30` | initial learning rate | constant 0.30 never converges (misadjustment floor 0.39–0.45) |
| `eta_min` | `2e-3` | learning-rate floor | — |
| `gamma` | `2.0` | η decay steepness | `gamma=1`→S/N 1.18; `2`→1.70. **calibration, not cosmetic tuning** |
| `D_lock` | `0.35` | lock threshold (relative to reference error) | verdict experiment sweeps 0.00–0.40 |
| `ema` | `0.003` | per-cell relative-error EMA coefficient | — |
| `ref_steps` | `300` | reference error = mean of first N steps | single steps are too noisy |
| `lock_delay` | `400` | minimum steps after birth before locking | avoids the initialisation transient |
| `spread` | `0.25` | threshold heterogeneity across cells | spreads out lock times |
| `beta` | `8.0` | impedance steepness | — |
| `kappa` | `1e-3` | impedance softening | — |
| `noise` | `0.05` | environment noise | — |
| `identity_frac` | `0.67` | fraction of cells in the identity layer (the early lockers) | η is strictly 0 after locking |

### 9.3 Verdict experiment parameters (`experiments/e3f_verdict.py`)

| Constant | Value | Meaning |
|---|---|---|
| `DOSE` | `4000` | nurture-window dose (identical for all windows) |
| `DELTA` | `6000` | consolidation time (identical for all windows) |
| `T1` / `T2` | `300` / `20000` | early / late window start |
| `A3_THR` | `0.20` | A3 criterion: late/early < 0.20 |
| `A5_THR` | `0.15` | A5 criterion: imprint > 0.15 |
| `TT_A5` / `B_START` | `30000` / `6000` | total A5 steps / second-nurture start |

### 9.4 The `mode` argument of `develop()` (ablation switches)

| `mode` | gate | η decay | anchor pinning | identity hard lock | Purpose |
|---|---|---|---|---|---|
| `full` | ✅ | ✅ | ✅ | ✅ | complete apparatus (current design) |
| `no_gate` | ❌ | ✅ | ✅ | ✅ | isolate the gate's contribution |
| `eta_only` | ✅ | ✅ | ✅ | ❌ | **proves A3 genuinely needs locking** (yields no A3, 0.644) |
| `soft` | ✅ | ❌ | ✅ | ❌ | isolate the η decay's contribution |
| `none` | ❌ | ❌ | ❌ | ❌ | pure predictive LMS control |

### 9.5 Environment variables

| Variable | Value | Effect |
|---|---|---|
| `CHIUBAY_ALLOW_RETRACTED` | `1` | allow running retracted E3 scripts (refused by default) |
| `CHIUBAY_ALLOW_E4E` | `1` | allow running the disproven e4e device (refused by default) |

**These two only.** No implicit `PATH` / `HOME` dependencies, no network configuration.

---

## 10. Modules and API

### 10.1 `src.runtime.tensor`

In-house tensor core, 308 lines.

| Symbol | Signature | Description |
|---|---|---|
| `Tensor` | `Tensor(data, requires_grad=False, dtype=np.float32)` | tensor node; enters the graph only when `requires_grad=True` |
| `as_tensor` | `as_tensor(value) -> Tensor` | unify scalar / ndarray / Tensor |
| `.backward()` | `() -> None` | reverse traversal from the scalar root, calling stored gradient closures |
| `.zero_grad()` | `() -> None` | clear gradients |
| `.detach()` | `() -> Tensor` | cut the graph (leaf sharing the data) |
| `.shape` / `.ndim` / `.size` / `.numpy()` / `.item()` | — | metadata and conversion |

**Operator coverage**: `+ - * / ** @` (with reflected `__radd__` / `__rsub__` / `__rmul__`), `relu` `sigmoid` `tanh` `exp` `log` `reciprocal` `softmax(axis)` `sum(axis, keepdims)` `mean(axis, keepdims)` `reshape(*shape)` `transpose(*axes)`.

**Broadcasting**: forward uses NumPy broadcasting; backward reduces via `_unbroadcast(grad, shape)` summing dimension by dimension back to the original shape.

### 10.2 `src.runtime.nn`

| Symbol | Description |
|---|---|
| `Module` | base class; `named_parameters(prefix)` / `parameters()` / `zero_grad()` |
| `Linear(in, out, bias=True, seed=None)` | fully connected; explicit `seed` guarantees reproducibility |
| `ReLU` / `Sigmoid` / `Tanh` | element-wise activations |
| `LayerNorm(dim, eps=1e-5)` | layer normalisation |
| `Sequential(*layers)` | sequential container |

### 10.3 `src.runtime.optim`

| Symbol | Signature |
|---|---|
| `SGD` | `SGD(params, lr=0.1, momentum=0.0)`; `.step()` / `.zero_grad()` |
| `Adam` | `Adam(params, lr=1e-3, betas=(0.9,0.999), eps=1e-8)`; `.step()` / `.zero_grad()` |

### 10.4 `src.runtime.losses`

| Symbol | Description |
|---|---|
| `cross_entropy(logits, labels)` | uses `log_softmax` internally, numerically stable form |
| `mse(pred, target)` | mean squared error |
| `log_softmax(logits, axis=-1)` | log-sum-exp stabilisation |

### 10.5 `src.runtime.serialization`

| Symbol | Description |
|---|---|
| `save_checkpoint(model, path, meta=None)` | store parameter dict + `meta` |
| `load_checkpoint(model, path) -> dict` | load and return `meta` |

### 10.6 `src.child` (legacy, marked `DELETE`)

`agent.py`(249) / `drives.py`(145) / `gridworld.py`(236) / `lse.py`(186) / `metrics.py`(143) / `planner.py`(79) / `stats.py`(54) / `trainer.py`(187) / `world_model.py`(108). **Not on the mainline**; kept on file as evidence for *why* the MDP framework was abandoned.

### 10.7 Experiment scripts (`experiments/`, 21 files, 5221 lines)

| ID | Script | Purpose | Status |
|---|---|---|---|
| M0 | `m0_xor.py` | XOR on the in-house stack | ✅ valid |
| M1 | `m1_lse.py` | LSE layer | 🔁 historical |
| M2 | `m2_s0.py` | GridWorld + REINFORCE baseline | 🔁 off-mainline |
| E3 | `e3v3_core.py` | apparatus core (`make_env` / `make_shift` / `develop` / `CFG`) | ✅ current |
| E3 | `e3e_redesign.py` | A3 re-measurement with equal dose + equal consolidation | ✅ current |
| E3 | `e3f_verdict.py` | **verdict**: do A3/A5 coexist (3/10) | ✅ current mainline |
| E3 | `e3_identity.py` / `e3_identity_v3.py` / `e3c_ratchet_necessity.py` / `e3d_emergence.py` / `e3_identity_v1_retracted.py` | old apparatus | ❌ retracted (gated) |
| E4a | `e4a_is_this_training.py` | Jacobian-symmetry criterion | ✅ valid |
| E4b–d | `e4b_nonconservative.py` / `e4c_fix_confounds.py` / `e4d_bounded_rotation.py` | three attempts at "add a non-conservative term" | ❌ all failed (on file) |
| E4e | `e4e_structure_vs_param.py` | linear + multiplicative gating | ❌ gauge freedom (gated) |
| E4f | `e4f_gauge_theorem.py` | numerical proof of the gauge-freedom theorem | ✅ valid |
| E4g | `e4g_gauge_escape.py` | Jacobian verdict on the tanh device | ✅ valid |
| E4h | `e4h_retention.py` | retention control (grad / integ / rot) | ✅ valid |
| E4i | `e4i_escape_gauge.py` | escaping the gauge orbit (b as a structural variable) | ✅ valid |
| E4j | `e4j_retention.py` | erasure test (same_env / diff_env) | ✅ valid |
| E4k | `e4k_sensitivity.py` | step / shift-amplitude / clip-bound sensitivity | ✅ valid |

---

## 11. Directory Structure

```text
Chiubay/
├── src/
│   ├── runtime/                 # M0 in-house tensor stack (519 lines, mainline tooling)
│   │   ├── tensor.py            #   308  tensor + hand-written backprop + 26 operators
│   │   ├── nn.py                #    86  Linear / ReLU / Sigmoid / Tanh / LayerNorm / Sequential
│   │   ├── optim.py             #    49  SGD (momentum) / Adam
│   │   ├── losses.py            #    44  cross_entropy / mse / log_softmax
│   │   └── serialization.py     #    32  checkpoint save/load
│   └── child/                   # 1543 lines
│       ├── structure.py         #  286  structure distance (docs/12)
│       ├── develop.py           #  446  ④ two-layer criteria: structure distance + marginal gain
│       ├── lse.py               #  186  ③ identification loop (judged CONVENTIONAL)
│       ├── trainer.py           #  192  REINFORCE control baseline
│       └── gridworld.py metrics.py stats.py
│
├── tests/                       # 2011 lines, 139 tests
│   ├── test_tensor.py           #   6   operators and backprop
│   ├── test_mlp_xor.py          #   1   XOR loop
│   ├── test_checkpoint.py       #   1   save/load round-trip
│   ├── test_throughput.py       #   1   throughput ≥ 200 steps/s
│   ├── test_compliance.py       #   1   AST compliance scan
│   ├── test_e3_invariants.py    #  32   E3 apparatus invariants
│   ├── test_trainer.py          #   8   trainer
│   ├── test_lse.py              #  21   LSE layer
│   ├── test_structure.py        #  21   structure distance (docs/12)
│   ├── test_develop.py          #  18   ④ developmental loop skeleton
│   ├── test_functional.py       #  17   functional criterion (docs/13)
│   └── test_gridworld.py        #  11   GridWorld
│
├── experiments/                 # 6341 lines, 27 scripts
│   ├── e3v3_core.py             #   apparatus core + CFG
│   ├── e3e_redesign.py          #   equal dose + equal consolidation
│   ├── e3f_verdict.py           #   verdict (current mainline)
│   ├── e4a...e4p                #   16 detection / sensitivity experiments
│   └── m0/m1/m2                 #   historical milestones
│
├── docs/                        # 4939 lines, 14 documents + 2 ADRs
│   ├── 00-边界说明书.md          #   290
│   ├── 01-养育大纲.md            #   431
│   ├── 02-M0验收记录.md          #    86
│   ├── 03-M1验收记录.md          #   164
│   ├── 04-M2验收记录.md          #   174
│   ├── 05-完整方案.md            #   398  (architecture section void)
│   ├── 06-底层创新方案.md        #   418  (A demoted)
│   ├── 07-全周期创新标准与重构.md #   305
│   ├── 08-创新点四栏重审.md      #   169
│   ├── 09-两周期架构.md          #   967  ← current authority
│   ├── 10-地基缺口与E3复查.md    #   642
│   ├── 11-与训练的边界.md        #   204  ← read first
│   ├── 12-结构距离定义.md          #   371  ← loop ④, structural criterion
│   ├── 13-功能判据.md              #   162  ← loop ④, functional criterion
│   └── adr/
│       ├── ADR-001-blas-exception.md          #  41
│       └── ADR-002-self-designed-training.md  # 117
│
├── runs/                        # experiment artifacts (gitignored), one report.json per experiment
├── DEVELOPMENT.md               # v4.3 code manual, 9 sections
├── requirements.txt             # numpy>=2.0,<3
├── LICENSE  LICENSE-MIT  LICENSING.md  NOTICE
└── README.md  README_EN.md
```

**Total code: 10414 lines** (`src` 2062 + `tests` 2011 + `experiments` 6341), plus 4939 lines of documentation.

---

## 12. Performance

### 12.1 Test suite size (measured)

```text
.venv/bin/python -m unittest discover -s tests
Ran 139 tests ... OK
```

| File | Tests | Category |
|---|---|---|
| `test_e3_invariants.py` | 33 | apparatus invariants |
| `test_lse.py` | 21 | upper layer (built on the runtime) |
| `test_structure.py` | 21 | structure distance: permutation/scale/readout invariance + cardinality term |
| `test_develop.py` | 18 | ④ developmental loop: split/prune + criterion rollback + nurture invariance |
| `test_functional.py` | 17 | functional criterion: copy split gains exactly 0 + orthogonal/gradient ordering + prune + parent isolation |
| `test_gridworld.py` | 11 | upper layer |
| `test_trainer.py` | 8 | upper layer (built on the runtime) |
| `test_tensor.py` | 6 | **direct runtime coverage** |
| `test_checkpoint.py` | 1 | **direct runtime coverage** |
| `test_mlp_xor.py` | 1 | **direct runtime coverage** |
| `test_throughput.py` | 1 | **direct runtime coverage** |
| `test_compliance.py` | 1 | compliance scan |
| **Total** | **139** | |

**9 tests directly cover the runtime stack** (tensor 6 / checkpoint 1 / mlp_xor 1 / throughput 1); another **29** (trainer 8 + lse 21) exercise upper layers built on it.

### 12.2 Tensor-stack throughput (measured)

The threshold in `tests/test_throughput.py` is **≥ 200 steps/s** (a conservative floor, so performance regressions cannot go unnoticed). Measured on Apple M5 Max:

| Workload | Measured | Threshold |
|---|---|---|
| 64×64 MLP (2 layers, fwd + bwd + SGD step) | **15.5k – 16.2k steps/s** | ≥ 200 |
| M2 sandbox training (environment interaction + backward) | **≈ 4.3k steps/s** | recorded only |

Three repeated measurements: 16178 / 16038 / 15508 steps/s, about 4% jitter, normal noise.

### 12.3 Verdict-experiment cost

| Experiment | Scale | Order of magnitude |
|---|---|---|
| `e3f_verdict.py` | 3×3 isolation + 10 seeds × (2 A3 runs + 1 A5 run) | tens of seconds |
| `e4a_is_this_training.py` | central differences over a 72-dim parameter space (144 forwards) | seconds |
| `e4k_sensitivity.py` | 20k/40k/80k steps × 3 groups | minutes |

### 12.4 Order-of-magnitude boundary (not a performance problem)

| Item | Value |
|---|---|
| Local compute | about **10¹⁴ FLOPS** |
| Human-level foundation model | 10²⁴ – 10²⁶ FLOPs |
| Gap | **4 – 6 orders of magnitude** |

This is a **physical boundary, not an optimisation problem**. The project is positioned as long-term mechanism research, not AGI delivery. Any claim that "a bit of optimisation will get us there" is false.

---

## 13. Security and Privacy

### 13.1 Data

| Item | Status |
|---|---|
| User data collection | **None.** The repo reads no path outside itself and collects no personal information |
| Telemetry / reporting | **None.** No network calls anywhere (`grep -rn "requests\|urllib\|socket\|http" --include=*.py src experiments tests` is empty) |
| Model weights | **None.** No pretrained weights downloaded or loaded |
| Training data | **Synthetic.** `make_env(seed)` / `make_shift(seed)` generate via `np.random.default_rng`; no real corpus |
| Artifacts | written to local `runs/`, not committed, not transmitted |

### 13.2 Execution safety

| Risk | Mitigation |
|---|---|
| Retracted scripts polluting conclusions | environment-variable gates (`CHIUBAY_ALLOW_RETRACTED` / `CHIUBAY_ALLOW_E4E`), refused by default |
| Silent degradation (zero nurture perturbation yet "finished") | `make_shift` raises `ValueError` when infeasible, never returns a zero matrix |
| Dependency supply chain | NumPy is the only runtime dependency; no transitive risk |
| Compliance drift | `tests/test_compliance.py` scans the AST on every test run |

### 13.3 Licence and trademarks

Code is Apache-2.0, documentation is MIT, per-directory routing in `LICENSING.md`. Project names, icons and trademarks **are not licensed with the code**.

---

## 14. Compatibility

### 14.1 Platforms

| Platform | Status | Note |
|---|---|---|
| macOS arm64 (Apple Silicon) | ✅ measured environment | M5 Max / 128 GiB / Python 3.13.12 |
| Linux x86_64 | 🟡 should work, untested | pure NumPy + stdlib, no platform-specific code |
| Windows | 🟡 should work, untested | paths via `pathlib`, no hard-coded separators |
| GPU / CUDA | ❌ unsupported and unnecessary | no CUDA path; BLAS is whatever the NumPy backend provides |

### 14.2 Python versions

| Version | Status |
|---|---|
| 3.13 | ✅ measured |
| 3.11 / 3.12 | 🟡 should work (`X \| None` plus `from __future__ import annotations`) |
| ≤ 3.10 | ❌ not accepted (`X \| None` is invalid before 3.10) |

### 14.3 NumPy versions

`requirements.txt` constrains `>=2.0,<3`. NumPy 1.x is untested; `default_rng` behaviour matches 1.x, but no compatibility verification was performed.

### 14.4 Reproducibility

- Same seed + same NumPy major version → same numbers (`default_rng`'s PCG64 guarantees it)
- Across NumPy minor versions (e.g. 2.5.5 → 2.6) → possible floating-point-level differences from BLAS changes; conclusion direction unaffected
- Across architectures (arm64 → x86_64) → summation order may change; last-digit differences possible

---

## 15. Known Issues and Limitations

### 15.1 Blocking issues (by priority)

| # | Issue | Impact | Status |
|---|---|---|---|
| 1 | **Loop ③ is mathematically just training** (asymmetry 1.1e-10) | the project scores zero on "the mechanism is new" | judged; mechanism must be replaced. See `docs/11` |
| 2 | **Loop ④ has only a skeleton** | ③ cannot become novel (missing "another degree of freedom") | the criterion guarantees only that "a change is visible", not that "the change is right" (`e4o` trajectory `[4,5,6,5,4,3,2]`). Functional-consequence criterion still missing |
| 3 | **A3 and A5 do not reliably coexist** (same-seed pass 3/10) | the first leg of the two-cycle thesis does not stand | failure cause isolated: locking directly weakens A5 |
| 4 | ~~Structural distance undefined~~ | I3 / A4 / E5 all depend on it | **v0.2 defined** (`docs/12`, `structure.py` 21 tests, τ calibrated in `e4m`, η² verified in `e4n`). E5 itself still not run |
| 5 | **Death criterion missing** | loop ⑥ cannot be accepted | not done |

### 15.2 Four failed modification paths (do not retry)

| Attempt | Approach | Failure reason |
|---|---|---|
| 1 | add an antisymmetric term `Δw += κ·(Ωw)` | `Ωw` depends only on `w`, not on `x` or the error → carries no information. Phase memory = 0.000, same as control |
| 2 | add η decay so κ=0 actually stops | `Ωw` is a neutral term; as the gradient term decays it becomes relatively stronger → κ=1e-3 already fails to learn, κ=0.1 gives MSE ≈ 1e57 |
| 3 | add an amplitude limit `κ·(Ωw)·(1−|w|²/R²)` | divergence fixed, but only κ=0.002 both learns and keeps moving; κ≥0.005 never learns. Usable window too narrow, in-window signal too weak |
| 4 | (conclusion) the three above share one error | gradients and rotation **share the same parameters** and therefore destroy each other. To both "learn" and "keep moving", they must act on different quantities |

**Structural conclusion**: `F` must contain a non-integrable component (curl ≠ 0). The most natural such structure is antisymmetric coupling → limit cycle. In a limit cycle's final state, parameters keep moving, plasticity never vanishes, and early experience is written into the **phase** rather than the position. Hence "parameters learn, structure moves" is the only direction not yet disproven.

### 15.3 Retracted numbers (not citable)

| Number | Source | Retraction reason |
|---|---|---|
| "late/early 0.0033" | E3 v2 | apparatus fixed point at `w=0`; measured collapse residue |
| "non-overridability passed" | E3 v1 | ditto; `lock_frac` was always 0, gate mean 0.91–0.98 |
| "retention 1.013" | E3 v2 | ditto |
| "gate alone suffices" | E3 v2 ablation | `use_layer` bug containing `frozen_eta` |
| "3.94×" | E3c | five of six environment classes separated on a broken apparatus |
| "A3 = 0.0057" | v4.2 round 4 | conflated dose with consolidation time (early window had 24,900 extra recoverable steps) |
| "online LMS needs 30k–100k steps" | v4.2 round 4 | that is the **steady-state misadjustment floor** (0.386–0.453); more steps do not reduce it |
| "locking vs learning differ by 20–100×" | v4.2 round 4 | based on the previous line, void |
| "without locking, 30k steps reach 0.056" | v4.2 round 4 | not reproducible; same condition measures 0.2224, flat in step count |
| "E3 passed" | v4.0 | broken apparatus |

### 15.4 Other limitations

| Item | Note |
|---|---|
| **Human-level AGI** | not a current delivery commitment; the gap is 4–6 orders of magnitude, a physical boundary |
| **Six-loop completeness** | only ③ has a code-level implementation; ①②④⑤⑥ are all on paper |
| **Two-cycle thesis** | unproven. E5 not done |
| **Single-machine ceiling** | no CUDA; Metal not wired into this repo |
| ~~`DEVELOPMENT.md` still v1.0~~ | **resolved** (2026-12-01): rewritten as v4.3, 300 lines, 9 sections, four measured items in the header |
| **`docs/05` / `docs/06`** | architecture section void (05) / A demoted (06); kept as history |
| ~~E4j's grad variant also "erases" under diff_env~~ | **settled** (2026-12-01, `e4l`): not device drift — the operational definition of "different environment" was invalid; the two "different" environments were rank-1 shifts on the same basis. Re-basing the environments raises db from 0.003047 to 0.354924 (116×) and the erasure vanishes |

### 15.5 The real blocker is not a failed criterion

In one sentence: **the blocker is that loop ③'s mechanism itself is not new.** This is not "one more parameter and it passes" — every number swept is just a linear regression + SGD under a different schedule. To get past it, ④ must first supply "another degree of freedom" (structure); until then, any ③ experiment is only training a linear regression.

---

## 16. Changelog

### `0.0.1` — 2026-11-29 (current)

**Documentation**

- README rewritten to the 20-section specification, with Chinese and English corresponding section by section
- Added §3 Core Features, §5 engineering trade-offs (12 items), §9 Configuration, §10 Module API, §12 measured performance
- §15 collects 10 retracted numbers and 4 failed paths in one place, so they are not retried

**Code and experiments** (`git log`)

| Commit | Content |
|---|---|
| `d760932` | docs: correct test counts and project state per measurements |
| `30fc66e` | add English README and the e4k sensitivity experiment |
| `394b931` | add E3/E4 experiments, sub-agent modules and test framework |
| `68a239c` | add design docs and ADR to the research document index |
| `c83c4f0` | create the research repository placeholder: research plan, boundaries, Apache-2.0 + MIT layered licence |

**Research conclusions (v4.3, the most important round)**

- `e4a` verdict: ③'s update-field asymmetry **1.1e-10**, analytic cross-check **5.5e-10** → **it is training**
- `e4f` proof: under linear prediction, structural variables are a **gauge degree of freedom** (effect 0.00048) → structure must leave the linear prediction class to matter
- `e4g` verdict: on the tanh device, `B-heur` asymmetry **1.41** (non-conservative), but that is the trivial non-conservativeness of "the integrator hitting its bound"
- `e4h` control: `retention` — grad **1.79** / integ **0.00** / rot κ=1 **0.503** / κ=3 **0.435**
- `e4j` erasure: grad `db` **0.00332** (erased) / heur `db` **0.0214** (partially erased)
- `e4k` sensitivity: retention ratio at 20k→40k→80k steps = **3.34 → 6.43 → 9.85** (not converged)
- `e3f` verdict: A3 pass 60%, A5 70%, **same-seed joint pass 3/10** → boundary jitter, not a mechanism

### Historical versions

| Version | Key conclusion | Status |
|---|---|---|
| v4.2 round 5 | A3 achievable; A5 weakened by the same mechanism; the two do not reliably coexist | ⚠️ superseded by v4.3 (conclusion retained) |
| v4.2 round 4 | "locking vs learning differ by 20–100×" | ❌ wrong numbers, retracted |
| v4.2 initial | "apparatus fixed, but the metric has no SNR" | ✅ resolved (S/N 0.50→1.70) |
| v4.1 | "non-overridability passed, ratchet not" | ❌ neither holds |
| v4.0 | "E3 passed" | ❌ broken apparatus (fixed point `w=0`) |

---

## 17. Roadmap

**Order cannot be skipped.** Until the first two items are done, every later experiment is just "training a linear regression under a different schedule".

| # | Item | Prerequisite | Criterion |
|---|---|---|---|
| **0** | **Build something that is not training** | — | update-field Jacobian asymmetry ≫ 1e-8, and not the trivial "integrator hits its bound" kind |
| **1** | **Loop ④ gets code** | design from 0 | local prediction error triggers split / prune / migrate; split events > 0 in a purely random environment → **two-layer criteria landed** (`develop.py` + `docs/13`, `e4o` 6 structural events, `e4p` functional layer `1→6` then self-stops) |
| 2 | ~~Define structural distance~~ | 1 | must answer "what is the zero point of the distance" → **v0.2 done** (`docs/12`, τ and η² calibrated) |
| 3 | Death criterion | 1 | observable, reproducible; only then can ⑥ be accepted |
| 4 | E5 multi-environment matrix (two-cycle thesis) | 0 + 1 + 2 | same initial structure + different nurture → structural distance > 3× the noise floor |
| 5 | E6 metabolism loop | 3 | preferences exist without external goals, and vary with budget |
| 6 | E7 six-loop ablation | all | removing any loop collapses a **different** downstream metric |

### What will not be done (hard-coded)

- **No more learning-rate sweeps**, no more `beta` / `kappa` / `D_lock` tuning to make metrics look good
- **No more declaring "coexistence" from "each criterion passes under some parameter setting"** — the same seed and the same run must satisfy both
- **No more using "late/early < 0.20" as the sole A3 criterion** — it passes falsely when neither side has learned; and dose and consolidation must be equal
- **No more reading "still off by X after N steps" as "N is insufficient"** — first determine whether it is a convergence process or a steady-state floor
- **No more citing any v1–v3 number**, nor round 4's 30k–100k and 0.056
- **No more adding non-conservative terms to the same `w`** (four failures, structural cause)

---

## 18. Contributing

### 18.1 What contributions are welcome

| Welcome | Not welcome |
|---|---|
| Pointing out errors in the verdict logic (does `docs/11`'s criterion hold) | tuning parameters to make metrics look better |
| Concrete candidate structures for a "non-gradient update field" | "adding attention would be better" style suggestions |
| Reproducing the measured numbers (same seed / different seed) | PRs that only reword the README |
| Pointing out retracted numbers still being cited | introducing any banned dependency |

### 18.2 Process

1. **Read `docs/11` first.** Propose "how to make this more AGI-like" without reading it and you will be handed the same `docs/11`.
2. Open an issue stating what you want to change, why, and what the expected criterion is.
3. For anything experimental you **must** provide: apparatus description, criterion, `seed` range, measured numbers, and an explanation for failure.
4. Before submitting, run the full suite:

```bash
.venv/bin/python -m unittest discover -s tests -v   # all 139 must pass
.venv/bin/python tests/test_compliance.py
```

5. New conclusions must be reflected in `docs/10` or `docs/11`; **retracting an old conclusion must not delete the original text** — annotate the reason and date instead.

### 18.3 Commit message conventions

| Prefix | Purpose |
|---|---|
| `feat:` | new experiment / new apparatus |
| `docs:` | documentation |
| `fix:` | correct a measured number or a bug |
| `retract:` | retract a conclusion (reason required) |

### 18.4 Research ethics

- Never claim "AGI achieved"; state only "what was verified"
- Do not hide failures; all four failed attempts are on file
- Never treat "a criterion passes after tuning" as "the mechanism holds"

---

## 19. Copyright and Licence

Copyright © 2026 星玖工作室 Ntarstudio. Licensed under Apache-2.0 / MIT.

**Layered licensing by directory**:

| Scope | Licence |
|---|---|
| Code (`src/`, `experiments/`, `tests/`, `tools/`) | **Apache-2.0** |
| Documentation and design notes (`README*`, `docs/`, `DEVELOPMENT.md`) | **MIT** |

Full texts in [LICENSE](./LICENSE) (Apache-2.0) and [LICENSE-MIT](./LICENSE-MIT); routing table in [LICENSING.md](./LICENSING.md).

**Project names, icons and trademarks are not licensed with the code.**

---

## 20. NOTICE Compliance

### 20.1 Third-party components

| Component | Constraint | Licence | Purpose | Distributed |
|---|---|---|---|---|
| **NumPy** | `>=2.0,<3` | **BSD-3-Clause** | tensor memory blocks, indexing, element-wise ops, underlying BLAS | No (installed in the user's environment) |

**This is the only third-party runtime dependency.** Full statement in [NOTICE](./NOTICE).

### 20.2 No-pretrained-weights statement

This repository **does not distribute, load or reference any pretrained model weights**. All network parameters are randomly initialised at runtime by `Linear(..., seed=N)` in `src/runtime/nn.py`.

### 20.3 No patent or trademark claims

- No algorithm patents are claimed
- "玖白" and "Chiubay" are project names, not licensed with the code
- No third-party trademark is used as a project identifier

### 20.4 Redistribution requirements

Redistributing this repository or a derivative work requires:

1. Retaining `LICENSE` (Apache-2.0), `LICENSE-MIT` and `NOTICE`
2. Retaining the layered routing description in `LICENSING.md`
3. Noting modifications in changed files (Apache-2.0 §4(b))
4. Not implying the original author endorses the derivative
5. Registering any new third-party dependency in `NOTICE` (component, version, licence, purpose)

### 20.5 Compliance self-check

```bash
.venv/bin/python -m unittest tests.test_compliance -v
```

AST-scans every `.py` under `src/` against the banned set: `torch`, `tensorflow`, `jax`, `transformers`, `sklearn`, `gymnasium`, `autograd`, `keras`.

---

## Appendix: Document index

**Required reading order**

| Order | Document | Why read this first |
|---|---|---|
| 1 | [**The boundary with training, v4.3**](docs/11-与训练的边界.md) | Know where you stand: ③ is just training, and four modifications all failed |
| 2 | [**Two-cycle architecture, v4.3**](docs/09-两周期架构.md) | Current authority: six interlocking loops, cycle one / cycle two, measurements in §10 |
| 3 | [Foundation gaps and E3 review](docs/10-地基缺口与E3复查.md) | Full correction record over five rounds; §10 is the source of three retracted numbers |

**Other documents**

| Document | Content | Status |
|---|---|---|
| [Whole-cycle innovation standard v3.0](docs/07-全周期创新标准与重构.md) | four-column difference audit, three cancellations | ✅ valid |
| [Innovation point four-column review](docs/08-创新点四栏重审.md) | A (dendritic compartment) demoted | 🟡 historical |
| [Underlying innovation plan v2.0](docs/06-底层创新方案.md) | original statement of four innovation points | 🟡 A demoted |
| [Complete plan v1.0](docs/05-完整方案.md) | goals and evaluation system | 🟡 architecture void |
| [Boundary specification](docs/00-边界说明书.md) | goals, constraints, infeasibilities, decision records | ✅ valid |
| [Nurture outline](docs/01-养育大纲.md) | stages S0–S5: rooms, curriculum, exit, adolescence | ✅ valid |
| [M0 acceptance](docs/02-M0验收记录.md) | in-house stack loop closure | ✅ valid |
| [M1 acceptance](docs/03-M1验收记录.md) | LSE layer results and three key corrections | 🔁 off-mainline |
| [M2 acceptance](docs/04-M2验收记录.md) | GridWorld + REINFORCE control baseline | 🔁 off-mainline |
| [ADR-001](docs/adr/ADR-001-blas-exception.md) | BLAS exception (NumPy's underlying BLAS is not "using a framework") | ✅ valid |
| [ADR-002](docs/adr/ADR-002-self-designed-training.md) | self-designed training: no policy gradients, discounted returns, value-function-driven updates | ✅ valid |
| [DEVELOPMENT.md](DEVELOPMENT.md) | development handbook v4.3, 9 sections | ✅ current (2026-12-01) |

---

## Related Files

- Licence layering and per-path routing: [`LICENSING.md`](./LICENSING.md)
- Licence full text: [`LICENSE`](./LICENSE)
- Third-party dependencies and copyright boundaries: [`NOTICE`](./NOTICE)
- How to contribute: [`CONTRIBUTING.md`](./CONTRIBUTING.md)
- Vulnerability reporting: [`SECURITY.md`](./SECURITY.md)
- Community code of conduct: [`CODE_OF_CONDUCT.md`](./CODE_OF_CONDUCT.md)
- Development handbook (v4.3, 9 sections): [`DEVELOPMENT.md`](./DEVELOPMENT.md)
- Chinese version: [`README.md`](./README.md)
