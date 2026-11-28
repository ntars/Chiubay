[简体中文](README.md) | [English](README_EN.md)

# Chiubay (玖白)

**A long-term individual AGI research effort: no off-the-shelf models, no pretraining — everything from the lowest-level math up to the training loop is written in-house, growing on its own the way a child does.**

The research runs on a single personal machine, with no existing framework and no pretrained weights loaded. The goal is not "a bigger model" but intelligence that starts from a blank sheet and grows its own structure through prolonged interaction; when something does not work, the reason is written down, and withdrawn conclusions stay in the repository.

**Description**: `玖白：由个人长期推进的 AGI 通用智能研究——不使用现成模型、不依赖预训练，从最底层数学运算到训练循环全部自行编写，如孩童般逐步自行生长。 | Chiubay: a long-term individual AGI research effort — no off-the-shelf models, no pretraining, everything from the lowest-level math to the training loop written in-house.`

**Topics**: `agi` `agi-research` `artificial-life` `autograd` `backpropagation` `cognitive-architecture` `cognitive-science` `developmental-ai` `from-scratch` `intrinsic-motivation` `local-first` `machine-learning` `neural-network` `no-pretraining` `numpy` `open-research` `python` `reproducible-research` `research` `single-developer`

![Status](https://img.shields.io/badge/status-research%20prototype-yellow?style=flat-square)
[![License](https://img.shields.io/badge/license-Apache--2.0%20%2F%20MIT-blue?style=flat-square)](./LICENSING.md)

> Only the M0 tensor stack (`src/runtime/`) is complete and covered by regression tests; of the six-loop architecture only the ③ identity loop has code, and ①②④⑤⑥ remain at the document stage. Experiment scripts are committed run by run, and retracted experiments are kept as counter-examples.

> ## ⚠️ The single most important self-assessment (v4.3, 2026-11-27)
>
> **The only mechanism that currently has code (loop ③, the identity loop) is mathematically just training — not something new.**
>
> - Asymmetry of the update field's Jacobian = **1.1e-10** → it is the exact negative gradient of `L = mean(‖y−Wx‖²)`
> - Relative difference between analytic and numerical gradients = **5.5e-10**
> - "Plasticity layering" (a different η per cell) is merely a per-coordinate positive rescaling; asymmetry stays at 1e-10
> - "Locking" (η→0) is a degenerate gradient field
>
> In other words: **one layer of linear regression + SGD + learning-rate annealing + a frozen table. Widrow–Hoff, 1960.** Layering, annealing and locking are all scheduling policies; none of them takes it off the "going downhill" path.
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

## Status

| Item | Status |
|---|---|
| M0 in-house tensor stack | ✅ Kept as tooling: tensors, handwritten backprop, SGD/Adam, checkpoints; 16 of the repository's 82 regression tests cover this stack |
| M1 LSE / M2 sandbox / Inner Screen | 🔁 All `DELETE`d (MDP-framework leftovers; only the GridWorld connectivity fix and the IQM correction are retained) |
| **v4.2 two-cycle architecture** | 🟡 **Currently authoritative**: six interlocking loops; cycle one delivers "the infant", cycle two is "the product of being raised" |
| ③ identity loop (E3) | ❌ **`CONVENTIONAL`**: mathematically just training (asymmetry 1e-10); A3 is achievable (0.022–0.034) but A5 is weakened by the same mechanism (both hold on only 3/10 seeds) |
| Loops ①②④⑤⑥ | ⬜ Still on paper |
| Second half of the two-cycle thesis (E5: different upbringing → different form) | ⬜ Not started |
| Human-level AGI | ❌ Not a current delivery commitment; only "the infant" is delivered |

Currently runnable: `experiments/m0_xor.py`, `experiments/m1_lse.py` (historical),
`experiments/e3e_redesign.py` and `experiments/e3f_verdict.py` (**current main line**).
The conclusions of `experiments/e3_identity.py`, `e3c_ratchet_necessity.py`, `e3_identity_v3.py`
and `e3d_emergence.py` have been **withdrawn** (the old rule's fixed point was `w=0`, or the
measurement design conflated dose with consolidation time); they are kept as counter-examples.

---

## Hard constraints

- **Local only**: an Apple M5 Max with 128 GiB unified memory, no CUDA, no external cluster.
- **Full stack in-house**: architecture, learning rule, training loop and evaluation protocol are all written here; Python/NumPy serve only as a math engine.
  torch, TensorFlow, JAX, transformers, sklearn, gymnasium and pretrained weights are banned.
- **Self-designed training** (see [ADR-002](docs/adr/ADR-002-self-designed-training.md)):
  policy gradients, discounted returns and value-function-driven updates are forbidden. Rewards **never enter any parameter update**.
- **Honest labelling**: reports state only "what was verified", never "AGI achieved".

Magnitude gap: this machine does about 10¹⁴ FLOPS; a human-level base model needs 10²⁴–10²⁶ FLOPs, a difference of 4–6 orders of magnitude.
That is a physical boundary, not an optimization problem. The project is long-term mechanism research, not AGI delivery.

---

## Quick start

```bash
cd "/Users/ntars/Documents/Github/Chiubay"
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt          # NumPy only, for now
.venv/bin/python -m unittest discover -s tests -v  # 82 tests
.venv/bin/python experiments/m0_xor.py
.venv/bin/python experiments/m1_lse.py             # historical experiment
.venv/bin/python experiments/e3f_verdict.py        # current main line: the E3 verdict
```

---

## Layout

```
Chiubay/
├── docs/                    boundary notes, upbringing outline, milestone acceptance records, ADRs
├── src/runtime/             in-house tensors, operators, gradients, optimizers, serialization, losses
├── src/child/               historical modules such as LSE (marked DELETE); the new mechanism is not in place yet
├── tests/                   gradient, throughput, compliance and differentiation tests
├── experiments/             M0/M1 historical experiments and E3/E4 verdict scripts; e3f_verdict.py (current main line)
└── runs/                    experimental artifacts (gitignored)
```

---

## Documentation

| Document | Contents |
|---|---|
| [**Two-cycle architecture v4.2**](docs/09-两周期架构.md) | **Currently authoritative**: cycle one the infant / cycle two the complete form; the six loops and their dependency table; measured E3 results (§10.8 is the latest) |
| [Foundational gaps and the E3 review v2.1](docs/10-地基缺口与E3复查.md) | The complete correction record of five rounds of E3 experiments; §10 documents the three withdrawn numbers |
| [**The boundary with training v1.0**](docs/11-与训练的边界.md) | **Read this first**: why the current scheme is training (mathematical criterion + analytic verification); the record of four failures to produce a "non-training" property; where innovation could actually enter |
| [Full-cycle innovation standard v3.0](docs/07-全周期创新标准与重构.md) | Standard in force: four-column difference audit, three cancellations |
| [Innovation points re-reviewed in four columns](docs/08-创新点四栏重审.md) | Historical review record: the A dendritic-compartment item was demoted |
| [Low-level innovation proposal v2.0](docs/06-底层创新方案.md) | The original statement of the four innovation points (A already demoted) |
| [Complete proposal v1.0](docs/05-完整方案.md) | Previous version: goals and evaluation framework still valid, architecture section obsolete |
| [Boundary notes](docs/00-边界说明书.md) | Goals, constraints, infeasible items, decision records |
| [Upbringing outline](docs/01-养育大纲.md) | Organized by developmental stage S0–S5: rooms, curriculum, withdrawal, adolescence |
| [M0 acceptance record](docs/02-M0验收记录.md) | Results of closing the loop on the in-house stack |
| [M1 acceptance record](docs/03-M1验收记录.md) | LSE-layer results and three key corrections |
| [M2 acceptance record](docs/04-M2验收记录.md) | GridWorld + REINFORCE control baseline (**not the main line**) |
| [ADR-002](docs/adr/ADR-002-self-designed-training.md) | The self-designed-training clause: decision criteria and rejection records |
| [Development handbook](DEVELOPMENT.md) | v1.0 (M0/M1/M2 era), to be rewritten for v4.0 |

---

## Three current conclusions

1. **This is training, not innovation**: the update field of ③ is the exact negative gradient of `L = mean(‖y−Wx‖²)` (asymmetry 1e-10). Layering, annealing and locking are only scheduling. All four attempts to "add a non-conservative term" failed, because gradients and rotation share parameters and necessarily destroy each other. See `docs/11`.
2. **A3 is achievable; A5 cannot be relied on to coexist**: under equal dose and equal consolidation, irreversibility holds (late/early = 0.022–0.034 against a criterion of 0.20); but locking the identity layer monotonically weakens the plasticity of the peripheral layer (A5 imprint +0.278 at `D_lock=0`, −0.019 at 7/12 locked). Both hold on the same seed only **3/10** of the time — boundary jitter rather than mechanism.
3. **The boundary being claimed**: of the six loops only ③ has code; ①②④⑤⑥ are entirely on paper. The old E3 numbers ("3.94×", "late/early 0.0033", "30k–100k steps") have all been withdrawn. The real blocker is that **the mechanism of ③ itself is not new**, not that "some criterion did not pass" — which requires ④ to first supply "another degree of freedom" (structure); otherwise every ③ experiment is just training a linear regression.

---

## License

Copyright © 2026 星玖工作室 Ntarstudio. Licensed under Apache-2.0 / MIT.

Layered by directory: code (including future `src/`, `experiments/` and `tools/`) is Apache-2.0; this document and the design notes and experimental records under `docs/` are MIT. Full texts in [LICENSE](./LICENSE) and [LICENSE-MIT](./LICENSE-MIT); the routing table is in [LICENSING.md](./LICENSING.md).

## NOTICE

NumPy is the only third-party runtime dependency; dependency and trademark notices are registered in [NOTICE](./NOTICE).
