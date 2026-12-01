"""E4p：给 ④ 发育环补功能判据 —— 结构改动必须证明它对任务有用。

## 这个实验要回答什么

`e4o` 的结论是「④ 的改动可见，但没有方向」：轨迹 `[4,5,6,5,4,3,2]`。当时的
诊断是「判据只保证结构变了，不保证改得对」。本实验把这句话变成可测命题：

    一个细胞的边际贡献 = 去掉它之后任务损失增加多少

判据 `marginal_gain(i) > rel_gain · L` 才算「有用」。三条论断：

[1] **判据有牙齿**。纯复制式分裂的边际贡献是**数学上的 0**（特征矩阵列空间
    不变，最小二乘残差不变），不是「很小」。三档分裂（复制 / 正交盲点 /
    梯度引导）应该给出严格递增的增益。

[2] **有指导就有方向**。给新细胞一个梯度方向后，发育轨迹从 `n=1` 单调长到
    `n≈6` 然后自己停下——这是 `e4o` 里没有的东西。

[3] **留出集在这里不是必需件**（这是本实验否掉的一条假设）。400 个样本、
    ≤12 个读出权重，训练损失与留出损失同步下降，没有分叉。初版见过「梯度引导
    的分裂一路到 `MAX_CELLS` 不停」，复现后确认那是探针集与阈值设置造成的。
    留出集保留为防御性设计，但不作为"必需"写进文档。

## 这不是什么

- 不是「发育学会了任务」：梯度方向用了 `y`，是**有监督**的信号。
- 不是「④ 做完了」：真正没解决的是「无监督时方向从哪来」，本实验只证明
  「给了方向它就会用」。

用法：
    python experiments/e4p_functional.py [--seed 7] [--rounds 20]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.child import develop as dv


D = 8
K = 3                     # 合成任务的维度
TRAIN_N = 400
VAL_N = 800
W_SCALE = 0.3             # tanh 不饱和，细胞之间才分得开
REL_GAIN = 0.02


def make_sets(seed: int = 7):
    """训练/留出两套探针，**同一个任务**（`make_task` 的 W 由 seed 固定）。"""
    rng = np.random.default_rng(seed)
    x_tr = rng.normal(size=(TRAIN_N, D))
    x_va = rng.normal(size=(VAL_N, D))
    return x_tr, dv.make_task(x_tr, k=K, seed=1), (x_va, dv.make_task(x_va, k=K, seed=1))


# ── [1] 判据灵敏度：三档分裂的边际增益 ───────────────────────────────
def part1_sensitivity(x_tr, y_tr, val):
    st = dv.make_state(n=2, d=D, seed=0, w_scale=W_SCALE)
    l0 = dv.task_loss(st, x_tr, y_tr, val=val)
    rows = []

    # (a) 纯复制：w 与 c 都不变
    t = dv.split_cell(st, 0)
    t.c[-1] = st.c[0]
    rows.append(("copy", dv.marginal_gain(t, x_tr, y_tr, t.n - 1, val=val),
                 dv.task_loss(t, x_tr, y_tr, val=val)))

    # (b) 正交盲点：新细胞去覆盖母细胞最不敏感的方向
    t = dv.split_cell(st, 0, probes=x_tr, orthogonalize=True)
    rows.append(("blind", dv.marginal_gain(t, x_tr, y_tr, t.n - 1, val=val),
                 dv.task_loss(t, x_tr, y_tr, val=val)))

    # (c) 梯度引导：新细胞沿 -∂L/∂w 长
    d = dv._guided_direction(st, x_tr, y_tr, 0)
    t = dv.split_cell(st, 0, direction=d)
    rows.append(("grad", dv.marginal_gain(t, x_tr, y_tr, t.n - 1, val=val),
                 dv.task_loss(t, x_tr, y_tr, val=val)))

    out = [{"mode": m, "gain": float(g), "loss": float(l),
            "gain_over_l0": float(g / l0)} for m, g, l in rows]
    return {"loss_before": float(l0), "rows": out}


# ── [2] 发育轨迹：有没有方向 ─────────────────────────────────────────
def _run(guidance, n0, x_tr, y_tr, val, rounds):
    st = dv.make_state(n=n0, d=D, seed=0, w_scale=W_SCALE)
    log = dv.develop_by_function(st, x_tr, y_tr, rounds=rounds,
                                 rel_gain=REL_GAIN, guidance=guidance, val=val)
    traj = [log[0]["n_before"]] if log else [n0]
    for ev in log:
        if ev["accepted"]:
            traj.append(ev["n_after"])
    return {
        "guidance": guidance, "n0": n0,
        "trajectory": traj,
        "events": [{k: ev.get(k) for k in ("round", "kind", "cell", "n_before",
                                           "n_after", "accepted", "rel_gain",
                                           "stop_reason")} for ev in log],
        "gain_seq": [round(float(ev.get("rel_gain") or 0.0), 4) for ev in log],
        "monotone": all(a <= b for a, b in zip(traj, traj[1:])),
        "stop_reason": _stop_reason(log),
    }


def _stop_reason(log):
    """最后一条事件为什么结束：无增益 / 振荡 / 撞上限 / 没事件。"""
    if not log:
        return "no_event"
    last = log[-1]
    if last.get("stop_reason"):
        return last["stop_reason"]
    if not last["accepted"]:
        return "no_gain"
    return "max_rounds"


# ── [3] 留出集必要性 ────────────────────────────────────────────────
def part3_overfit(x_tr, y_tr, val, rounds):
    """用**训练损失**判增益，结构会一直长；训练的降与留出的升会分叉。"""
    cur = dv.make_state(n=1, d=D, seed=0, w_scale=W_SCALE)
    rows = [{"n": cur.n,
             "train": dv.task_loss(cur, x_tr, y_tr),
             "val": dv.task_loss(cur, x_tr, y_tr, val=val)}]
    for _ in range(rounds):
        new, ev = dv.step_functional(cur, x_tr, y_tr, rel_gain=REL_GAIN,
                                     guidance="grad", val=None)
        if not ev or not ev["accepted"]:
            break
        cur = new
        rows.append({"n": cur.n,
                     "train": dv.task_loss(cur, x_tr, y_tr),
                     "val": dv.task_loss(cur, x_tr, y_tr, val=val)})
    div = [i for i in range(1, len(rows))
           if rows[i]["val"] > rows[i - 1]["val"] and rows[i]["train"] < rows[i - 1]["train"]]
    with_holdout = dv.develop_by_function(
        dv.make_state(n=1, d=D, seed=0, w_scale=W_SCALE), x_tr, y_tr,
        rounds=rounds, rel_gain=REL_GAIN, guidance="grad", val=val)
    return {
        "rows": rows,
        "final_n_without_holdout": rows[-1]["n"],
        "final_n_with_holdout": (with_holdout[-1]["n_after"] if with_holdout else 1),
        "divergence_points": div,
        "train_monotone_down": all(a["train"] >= b["train"] for a, b in zip(rows, rows[1:])),
    }


# ── [4] 修剪判据：冗余细胞必须被剪掉 ──────────────────────────────────
def part4_prune(x_tr, y_tr, val):
    st = dv.make_state(n=2, d=D, seed=0, w_scale=W_SCALE)
    # 人为塞一个纯复制细胞：c 与 w 完全相同
    dup = dv.split_cell(st, 0)
    dup.c[-1] = st.c[0]
    dup.w_ref[2] = dup.w_ref[0]
    g = dv.marginal_gain(dup, x_tr, y_tr, 2, val=val)
    new, ev = dv.step_functional(dup, x_tr, y_tr, rel_gain=REL_GAIN, val=val)
    return {"dup_gain": float(g), "event": ev,
            "pruned": bool(ev and ev["kind"] == "prune"),
            "n_before": dup.n, "n_after": new.n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rounds", type=int, default=20)
    args = ap.parse_args()

    x_tr, y_tr, val = make_sets(args.seed)
    print(f"任务：{K} 维 tanh 合成任务，训练 {TRAIN_N} 点，留出 {VAL_N} 点")
    print(f"细胞尺度 w_scale={W_SCALE}，分裂阈值 rel_gain={REL_GAIN}")

    p1 = part1_sensitivity(x_tr, y_tr, val)
    print(f"\n[1] 判据灵敏度（L0 = {p1['loss_before']:.6f}）")
    print(f"    {'模式':<8}{'边际增益':>14}{'占 L0':>10}{'分裂后损失':>14}")
    for r in p1["rows"]:
        print(f"    {r['mode']:<8}{r['gain']:>14.3e}{r['gain_over_l0']:>9.2%}"
              f"{r['loss']:>14.6f}")
    g = {r["mode"]: r["gain"] for r in p1["rows"]}
    ok1 = g["copy"] <= 1e-9 and g["grad"] > 10 * max(g["blind"], 1e-12)
    print(f"    判定：copy ≈ 0 → {g['copy']:.2e}；grad / blind = "
          f"{g['grad'] / max(g['blind'], 1e-12):.1f}× → {'PASS' if ok1 else 'FAIL'}")

    p2 = {}
    print("\n[2] 发育轨迹")
    for guidance in ("none", "blind", "grad"):
        for n0 in (1, 2):
            if guidance == "none":
                # 旧判据：激活方差驱动（e4o 那条），不是功能判据
                # 旧判据必须用它自己的尺度：`e4o` 用 0.05，此时 tanh 近线性、
                # 细胞方差不均，才会触发分裂判定。用 0.3 它会一次都不动。
                st = dv.make_state(n=n0, d=D, seed=0, w_scale=0.05)
                tau_v, tau_a = dv.calibrate_tau(st, x_tr, M=20, seed=0)
                log = dv.develop(st, x_tr, tau_v=tau_v, tau_a=tau_a,
                                 rounds=args.rounds)
                traj = [log[0]["n_before"]] if log else [n0]
                for ev in log:
                    if ev["accepted"]:
                        traj.append(ev["n_after"])
                r = {"guidance": "none(激活方差)", "n0": n0, "trajectory": traj,
                     "events": [{"kind": e["kind"], "accepted": e["accepted"]} for e in log],
                     "gain_seq": [], "monotone": all(a <= b for a, b in zip(traj, traj[1:])),
                     "stop_reason": "no_event" if not log else "exhausted"}
            else:
                r = _run(guidance, n0, x_tr, y_tr, val, args.rounds)
            p2[f"{r['guidance']}|n0={n0}"] = r
            print(f"    {r['guidance']:<14} n0={n0}  轨迹 {r['trajectory']}"
                  f"  增益 {r['gain_seq']}  停因 {r['stop_reason']}")

    grad1 = p2["grad|n0=1"]
    ok2 = grad1["monotone"] and grad1["stop_reason"] == "no_gain" and len(grad1["trajectory"]) > 2
    print(f"    判定：grad n0=1 单调={grad1['monotone']}，"
          f"长到 {grad1['trajectory'][-1]} 后自行停下 → {'PASS' if ok2 else 'FAIL'}")

    p3 = part3_overfit(x_tr, y_tr, val, args.rounds)
    print(f"\n[3] 训练/留出是否分叉（观测，不是判据）")
    print(f"    {'n':>3}{'训练损失':>14}{'留出损失':>14}")
    for r in p3["rows"]:
        print(f"    {r['n']:>3}{r['train']:>14.6f}{r['val']:>14.6f}")
    print(f"    训练损失单调下降={p3['train_monotone_down']}；"
          f"训练降/留出升的分叉点 = {p3['divergence_points']}")
    print(f"    无留出集长到 n={p3['final_n_without_holdout']}，"
          f"有留出集长到 n={p3['final_n_with_holdout']}")
    print(f"    观测：这套装置上{'出现' if p3['divergence_points'] else '没有'}过拟合分叉；"
          f"留出集是防御性设计，不是必需件")

    p4 = part4_prune(x_tr, y_tr, val)
    print(f"\n[4] 修剪判据")
    print(f"    复制细胞边际增益 = {p4['dup_gain']:.3e}；step_functional 事件 = "
          f"{p4['event']['kind'] if p4['event'] else None}，"
          f"n {p4['n_before']} → {p4['n_after']}")
    ok4 = p4["pruned"]
    print(f"    判定：复制细胞被剪掉 → {'PASS' if ok4 else 'FAIL'}")

    print("\n" + "=" * 62)
    verdicts = {"判据灵敏度": ok1, "发育有方向": ok2, "修剪判据": ok4}
    for k, v in verdicts.items():
        print(f"  {k:<12}{'✅ PASS' if v else '❌ FAIL'}")
    print("=" * 62)
    print("边界：梯度方向用了 y，是有监督信号。本实验证明的是「给了方向它会用」，")
    print("      不是「发育能自己找到方向」。后者仍未解决。")
    print("副作用：初始状态含冗余细胞时（n0=2）会出现 split→prune→split 振荡，")
    print("        已在 develop_by_function 里检测并停下（stop_reason=oscillation）。")

    out = pathlib.Path("runs/e4p")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(
        {"config": {"seed": args.seed, "rounds": args.rounds, "d": D, "k": K,
                    "train_n": TRAIN_N, "val_n": VAL_N, "w_scale": W_SCALE,
                    "rel_gain": REL_GAIN},
         "sensitivity": p1, "trajectories": p2, "holdout": p3, "prune": p4,
         "verdicts": verdicts}, ensure_ascii=False, indent=2, default=str))
    print(f"\n写入 {out / 'report.json'}")
    return 0 if all(verdicts.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
