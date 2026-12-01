"""E4l  — 判定 e4j 的「跨环境也抹平（异常！）」：是装置漂移，还是「不同环境」定义太弱。

## 背景

`e4j_retention` 判据 (d) 说：若 grad 在**跨环境**对照里也不抹平，就是装置漂移。
实测两条都落进 `db < 0.01`：
    相同环境 `‖b1-b2‖ = 0.003320`
    不同环境 `‖b1-b2‖ = 0.003047`   ← 判定「✅ 抹平（异常！）」
于是 e4j 的结论无法判断到底是「装置坏了」还是「跨环境对照本来就没区分度」。

## 本实验做什么

按 e4j 的**确切口径**（固定 shift、变 seed：same = run(0,2,2)/run(1,2,2)，
diff = run(0,2,13)/run(1,13,2)）复现 baseline，再跑四条判定路径：

    A  b 初值 → ±0.40      ：若 db 不变，说明抹平是吸引子收敛，不是初值巧合
    B  lr × 1/10          ：若 db 反而变大，说明需要足够步数才到达不动点
    C  环境基换成独立 make_env：若 db 骤然变大，说明原「跨环境」根本没有区分度
    D  关掉输入归一化        ：检验「归一化抹掉了 shift 幅度」这个假设

## 判定（2026-12-01 实测，seed 0/1，T=20000）

    baseline        db_same 0.003320  db_diff 0.003047
    A  +0.40        0.003317 / 0.003043   ← 不变
    A  −0.40        0.003325 / 0.003052   ← 不变
    B  lr=1e-4      0.004928 / 0.007485   ← 变大
    D  norm=False   0.001649 / 0.001598   ← 变小（假设被否证）
    C  换环境基      0.613045 / 0.354924   ← 抹平消失

结论：**不是装置漂移，是「不同环境」的操作定义无效。**
e4j 的两个「不同环境」只是同一 `a` 上的秩 1 shift（amp 2.5），输入归一化后
对 b 的不动点没有可区分影响；b 的更新 `Δb ≈ err·lr` 收敛到「误差零均值」点，
该点只由 X/Y 联合分布的均值决定。换成独立环境基后 b 立刻保留差异。
⟹ e4j 的 (d) 判据不成立；e4j 的核心结论（grad 保守 / heur 非保守）不依赖它，
仍由 e4k 的 ratio 5.0–6.5 支撑。写进 `docs/09` §8 与 §11 的 0d 条。

## 用法

    .venv/bin/python experiments/e4l_env_definition_probe.py            # 全量，约 3 分钟
    .venv/bin/python experiments/e4l_env_definition_probe.py --steps 5000   # 快速
    .venv/bin/python experiments/e4l_env_definition_probe.py --seed 3

结果写 `runs/e4l/report.json`。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import e3v3_core as V

D = 8
N = 4
NOISE = 0.05
BCLIP = (-0.5, 0.5)
T_DEFAULT = 20000


def run(seed: int, es: int = 2, ls: int = 2, *, t: int = T_DEFAULT,
        norm: bool = True, b_init: float = 0.0, lr: float = 0.001,
        env_override: bool = False) -> np.ndarray:
    """与 e4j_retention.run 同装置（grad 变体），只暴露探测需要的开关。"""
    rng = np.random.default_rng(seed)
    a = V.make_env(seed + 1, D)
    rngd = np.random.default_rng(seed)
    X = rngd.normal(size=(200000, D))
    Y = X @ a[:N].T + NOISE * rngd.normal(size=(200000, N))
    scale = 4.0 * Y.std(axis=0)

    if env_override:
        a_early = V.make_env(101 + es, D)
        a_late = V.make_env(201 + ls, D)
    else:
        a_early = a + V.make_shift(es, D, amp=2.5, a_mat=a)
        a_late = a + V.make_shift(ls, D, amp=2.5, a_mat=a)

    w = rng.normal(size=(N, D)) * 0.05
    b = np.full(N, b_init)
    x = rng.normal(size=D)

    for step in range(2 * t):
        a_now = a_early if step < t else a_late
        xn = a_now @ x + NOISE * rng.normal(size=D)
        if norm:
            xn_next = xn / max(float(np.linalg.norm(xn)), 1e-9) * np.sqrt(D)
            x_in = x / max(float(np.linalg.norm(x)), 1e-9) * np.sqrt(D)
        else:
            xn_next, x_in = xn, x

        u = (x_in @ w.T) / scale
        p = scale * np.tanh(u + b)
        err = xn[:N] - p
        sech2 = 1.0 - (p / scale) ** 2
        dLdp = -2.0 * err / N
        g_w = (dLdp * sech2).reshape(N, 1) * x_in[None, :]
        g_b = dLdp * sech2 * scale
        w = w + (-g_w) * lr / max(float(x_in @ x_in), 1e-9) * D
        b = np.clip(b + (-g_b) * lr, BCLIP[0], BCLIP[1])
        x = xn_next
    return b


def pair(seed: int, **kw) -> dict:
    b_s0, b_s1 = run(seed, 2, 2, **kw), run(seed + 1, 2, 2, **kw)
    b_d0, b_d1 = run(seed, 2, 13, **kw), run(seed + 1, 13, 2, **kw)
    return {
        "db_same": float(np.linalg.norm(b_s0 - b_s1)),
        "db_diff": float(np.linalg.norm(b_d0 - b_d1)),
    }


CASES = {
    "baseline": {},
    "A_b_init_+0.40": {"b_init": 0.40},
    "A_b_init_-0.40": {"b_init": -0.40},
    "B_lr_1e-4": {"lr": 1e-4},
    "D_no_norm": {"norm": False},
    "C_env_override": {"env_override": True},
}


def main() -> int:
    ap = argparse.ArgumentParser(description="e4j 跨环境异常的判定探针")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=T_DEFAULT,
                    help="早期/晚期各跑多少步（默认 20000，与 e4j 一致）")
    args = ap.parse_args()

    print("=" * 74)
    print("E4l  判定 e4j「跨环境也抹平（异常！）」：装置漂移 vs 环境定义太弱")
    print(f"seed = {args.seed}/{args.seed + 1}   T = {args.steps}")
    print("=" * 74)
    print(f"{'配置':<20} {'db_same':>10} {'db_diff':>10} {'diff/same':>10}")
    print("-" * 74)

    out = {}
    for name, kw in CASES.items():
        r = pair(args.seed, t=args.steps, **kw)
        r["ratio"] = r["db_diff"] / max(r["db_same"], 1e-12)
        out[name] = r
        print(f"{name:<20} {r['db_same']:>10.6f} {r['db_diff']:>10.6f} {r['ratio']:>10.2f}")

    base = out["baseline"]
    c = out["C_env_override"]
    verdict = (
        "e4j 的「跨环境也抹平」不是装置漂移，是「不同环境」的操作定义无效："
        f"换环境基后 db_diff 从 {base['db_diff']:.6f} 升到 {c['db_diff']:.6f}"
        f"（{c['db_diff'] / max(base['db_diff'], 1e-12):.0f}×）。"
        "任何「跨环境保留/抹平」对照必须换基，不能用同一 a 上的 shift。"
        if c["db_diff"] > 0.05 > base["db_diff"] else
        "本次运行未见 C 组抬升，判据未成立：不要引用 2026-12-01 的判定，先查 steps/seed。"
    )
    print("\n判定：" + verdict)

    report = {
        "experiment": "e4l_env_definition_probe",
        "seed": args.seed,
        "steps": args.steps,
        "cases": out,
        "verdict": verdict,
    }
    out_dir = Path(__file__).resolve().parents[1] / "runs" / "e4l"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"report → {out_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
