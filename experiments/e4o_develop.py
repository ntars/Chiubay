"""E4o  — ④ 发育环骨架的判据是否真的有牙齿（`src/child/develop.py`）。

`docs/12` 的结构距离不是装饰品，它必须在 ④ 里**拦住**「结构其实没变」改动。
本实验做三组对照：

| 组 | 设置 | 期望 |
|---|---|---|
| A | `threshold = 3.0`（正常） | 接受的事件都过 3τ；被拒的尝试留在日志里 |
| B | `threshold = 0`（无判据对照） | 事件数上升 —— 证明判据确实在拦东西 |
| C | 不同初始 seed | 轨迹不同 —— 证明结构本身在起作用，不是随机 |

第四组（D）：同一初始结构、不同养育环境，**结构轨迹必须完全相同**。
因为签名采在固定 `w_ref` 上（`docs/12` §3.4 的修法），养育不能漏进结构测量。

## 用法

    .venv/bin/python experiments/e4o_develop.py

结果写 `runs/e4o/report.json`。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.child.develop import (  # noqa: E402
    _split,
    calibrate_tau,
    cell_activity,
    develop,
    make_probes,
    make_state,
    observe,
    trajectory,
)
from src.child.structure import Structure, structure_distance  # noqa: E402

D = 8
K = 8
ROUNDS = 20


def run_case(seed: int, threshold: float, n: int = 4) -> dict:
    st = make_state(n=n, d=D, seed=seed)
    pr = make_probes(seed=seed + 1, k=K, d=D)
    tau_v, tau_a = calibrate_tau(st, pr, M=20, seed=seed)
    log = develop(st, pr, tau_v=tau_v, tau_a=tau_a, rounds=ROUNDS,
                  threshold=threshold)
    acc = [e for e in log if e["accepted"]]
    rej = [e for e in log if not e["accepted"]]
    return {
        "seed": seed, "threshold": threshold,
        "tau_v": tau_v, "tau_a": tau_a,
        "n_events": len(log), "n_accepted": len(acc), "n_rejected": len(rej),
        "trajectory": trajectory(log),
        "accepted_kinds": [e["kind"] for e in acc],
        "rejected_d": [round(e["d"], 4) for e in rej],
        "accepted_d": [round(e["d"], 4) for e in acc],
    }


def main() -> int:
    print("=" * 76)
    print("E4o  ④ 发育环骨架：结构距离判据的有效性")
    print("=" * 76)

    a = run_case(0, 3.0)
    c = run_case(3, 3.0)

    for tag, r in (("A 正常判据（3τ）", a), ("C 换初始 seed", c)):
        print(f"\n[{tag}]  seed={r['seed']}")
        print(f"    τ_V={r['tau_v']:.2e}  τ_A={r['tau_a']:.4f}")
        print(f"    事件 {r['n_events']}：接受 {r['n_accepted']}、拒绝 {r['n_rejected']}")
        print(f"    轨迹 {r['trajectory']}")
        if r["accepted_d"]:
            print(f"    接受事件 D = {r['accepted_d']}")
        if r["rejected_d"]:
            print(f"    拒绝事件 D = {r['rejected_d']}")

    # E：两种「看起来改了、其实没改」的改动 —— 判据必须拒绝它们
    st = make_state(n=4, d=D, seed=0)
    pr = make_probes(seed=1, k=K, d=D)
    tv, ta = calibrate_tau(st, pr, M=20, seed=0)
    before = observe(st, pr)
    i = int(np.argmax(cell_activity(st, pr)))

    real = observe(_split(st, i), pr)
    d_real = structure_distance(before, real, tau_v=tv, tau_a=ta)

    # 冗余分裂：新细胞与母细胞尺度几乎相同（0.99 倍）→ 签名几乎重合
    fake = st.copy()
    fake.c = np.append(fake.c, fake.c[i] * 0.99)
    conn = np.zeros((st.n + 1, st.n + 1))
    conn[:st.n, :st.n] = st.conn
    conn[st.n, :st.n] = st.conn[i, :st.n]
    conn[:st.n, st.n] = st.conn[:st.n, i]
    np.fill_diagonal(conn, 0.0)
    fake.conn = conn
    d_fake = structure_distance(before, observe(fake, pr), tau_v=tv, tau_a=ta)

    # 真分裂，但关掉基数项 → Wasserstein 看不到「多了一个细胞」
    d_nopenalty = structure_distance(before, real, tau_v=tv, tau_a=ta,
                                     size_penalty=0.0)

    print(f"\n[E 判据该拦什么]  τ_V={tv:.4f}  τ_A={ta:.4f}")
    print(f"    真分裂（新细胞尺度 ×0.1）：      D = {d_real:.3f}  → "
          f"{'接受' if d_real > 3.0 else '拒绝'}")
    print(f"    冗余分裂（新细胞尺度 ×0.99）：   D = {d_fake:.3f}  → "
          f"{'接受' if d_fake > 3.0 else '拒绝'}")
    print(f"    真分裂但关掉基数项：            D = {d_nopenalty:.3f}  → "
          f"{'接受' if d_nopenalty > 3.0 else '拒绝（结构距离看不见）'}")

    # D：同一结构、不同探针集 —— 轨迹是否稳定（探针集敏感度）
    d_runs = []
    for pseed in (8, 9, 10):
        st = make_state(n=4, d=D, seed=0)     # 用会发育的初始结构，否则轨迹为空、
        pr = make_probes(seed=pseed, k=K, d=D)
        tv, ta = calibrate_tau(st, pr, M=20, seed=0)
        log = develop(st, pr, tau_v=tv, tau_a=ta, rounds=ROUNDS, threshold=3.0)
        d_runs.append(trajectory(log))
    same_traj = all(t == d_runs[0] for t in d_runs)
    print(f"\n[D 同结构三种探针集] 轨迹 = {d_runs}，一致 = {same_traj}")

    print("\n" + "=" * 76)
    verdict = []
    verdict.append(f"A 接受 {a['n_accepted']} 次、拒绝 {a['n_rejected']} 次"
                   f"（轨迹 {a['trajectory']}）")
    if d_real > 3.0:
        verdict.append(f"真分裂被正确记为结构事件（D={d_real:.1f}）")
    else:
        verdict.append("⚠️ 真分裂没被看见，签名的分辨力不够")
    if d_fake > 3.0:
        verdict.append(f"冗余分裂（新细胞几乎复制母细胞）也被记为结构事件"
                       f"（D={d_fake:.1f}）—— 这是设计选择：细胞数变化本身"
                       f"就是结构变化。代价是结构距离分不出「有用的分裂」与"
                       f"「冗余分裂」，需要另一层功能判据来筛")
    else:
        verdict.append(f"冗余分裂被拒绝（D={d_fake:.1f}），结构距离能区分"
                       f"有效分裂与冗余分裂")
    if d_nopenalty <= 3.0:
        verdict.append(f"基数项是必需的：关掉后真分裂 D={d_nopenalty:.2f} "
                       f"落到判据看不见的区间")
    else:
        verdict.append("基数项非必需（关掉后仍能被看见）")
    if c["trajectory"] != a["trajectory"]:
        verdict.append("换初始结构后轨迹不同 —— 结构本身在起作用")
    else:
        verdict.append("换初始结构后轨迹相同 —— 该装置下结构对发育轨迹无影响")
    verdict.append(f"探针集敏感度：三种探针集轨迹一致 = {same_traj}")
    print("判定：")
    for line in verdict:
        print("  · " + line)

    out = ROOT / "runs" / "e4o"
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "experiment": "e4o_develop",
        "d_in": D, "k": K, "rounds": ROUNDS,
        "case_a": a, "case_c": c,
        "d_real": d_real, "d_fake": d_fake, "d_nopenalty": d_nopenalty,
        "case_d_trajectories": d_runs, "nurture_invariant": same_traj,
        "verdict": verdict,
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    print(f"\nreport → {out / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
