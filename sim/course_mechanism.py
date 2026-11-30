"""Trace the tolerance of the fourth placement after changing just the third-layer action."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from sim.course_ablation import load_actor
from sim.learn_baselines import write_json
from sim.placement_study import read_json
from sim.residual_task import MAX_OFFSET_M, MAX_SHIFT_S, ResidualEnv
from sim.tolerance_learning import ZERO, fourth_action, noise_radius


def connected(grid):
    middle = len(grid) // 2
    todo = deque([(middle, middle)])
    successful = set()
    while todo:
        i, j = todo.popleft()
        if (i, j) in successful or not (0 <= i < len(grid) and 0 <= j < len(grid)):
            continue
        if grid[i][j]:
            successful.add((i, j))
            todo.extend(((i-1, j), (i+1, j), (i, j-1), (i, j+1)))
    return len(successful)


def install(weight):
    import torch
    global POLICY
    torch.set_num_threads(1)
    POLICY = load_actor("jitter", weight)


def scan(state, *, radius):
    axis = np.linspace(-1, 1, 5)
    env = ResidualEnv([state])
    branches = {}
    for branch in ("zero", "actor"):
        grid = []
        for x in axis:
            row = []
            for y in axis:
                o3, _ = env.reset(options={"case_index": 0})
                a3 = POLICY(o3, 0) if branch == "actor" else ZERO
                o4, _, done, _, _ = env.step(a3)
                if done:
                    raise ValueError("Premature end at third placement")
                a4 = POLICY(o4, 1)
                command = fourth_action(a4, radius * [x, y], radius)
                positions = env.run.data.xpos[env.run.blocks[:3], 1].copy()
                _, _, done, _, out = env.step(command)
                if not done or abs(out["metrics"]["task_finished_s"] - 20.92) > 1.e-8:
                    raise ValueError("Invalid fourth placement or cycle duration")
                row.append(out["success"])
            grid.append(row)
        branches[branch] = {"grid": grid, "successes": int(np.sum(grid)), "connected_to_center": connected(grid),
                            "command3_mm_ms": (a3 * [1000 * MAX_OFFSET_M, 1000 * MAX_SHIFT_S]).tolist(),
                            "command4_mm_ms": (a4 * (1 - radius) * [1000 * MAX_OFFSET_M, 1000 * MAX_SHIFT_S]).tolist(),
                            "support_offsets_at_fourth_decision_mm": (1000 * np.diff(positions)).tolist()}
    return {"case": state["case"], "branches": branches}


def draw(rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, panels = plt.subplots(1, 3, figsize=(11.0, 3.8), layout="constrained")
    averages = [100 * np.mean([r["branches"][key]["grid"] for r in rows], axis=0) for key in ("zero", "actor")]
    for ax, data, title, scale in zip(panels, [*averages, averages[1] - averages[0]],
            ["Third layer: neutral", "Third layer: learned", "Paired change (pp)"], [False, False, True], strict=True):
        ax.imshow(data, origin="lower", cmap="RdBu" if scale else "Blues", vmin=-100 if scale else 0, vmax=100)
        for i, j in np.ndindex(data.shape):
            color = "white" if data[i,j] > 58 or data[i,j] < -58 else "#202020"
            ax.text(j, i, f"{data[i,j]:.0f}", ha="center", va="center", color=color, fontsize=9)
        ax.set(xticks=range(5), xticklabels=[-20,-10,0,10,20], xlabel="Fourth-layer timing error (ms)",
               yticks=range(5), yticklabels=[-1,-.5,0,.5,1], title=title)
    panels[0].set_ylabel("Fourth-layer lateral error (mm)")
    fig.suptitle(f"Stack success across all {len(rows)} low-friction validation cases (%)")
    fig.savefig("mechanism.png", dpi=180)
    plt.close(fig)


def main():
    cfg = read_json("config.json")
    p = read_json(cfg["protocol"])
    states = [s for s in read_json(cfg["bank"])["validation"] if s["case"]["condition"] == "low_friction"]
    if len(states) != 24:
        raise ValueError("Use all low-friction validation conditions")
    with ProcessPoolExecutor(max_workers=cfg["workers"], initializer=install, initargs=(cfg["weight"],)) as pool:
        rows = list(pool.map(partial(scan, radius=noise_radius(p["execution_error"])), states))
    changes = [r["branches"]["actor"]["successes"] - r["branches"]["zero"]["successes"] for r in rows]
    n = len(rows)
    data = {"seed": 41, "split": "validation", "command4_is_recomputed_for_each_third_action": True,
            "offset_mm": [-1, -.5, 0, .5, 1], "timing_ms": [-20, -10, 0, 10, 20], "cases": rows}
    write_json(Path("mechanism.json"), data)
    draw(rows)
    lines = ["# 第三层动作如何改变第四层的松爪余量", "",
             "固定种子 41 的扰动 SAC，在全部 24 个低摩擦验证工况中分别使用策略第三层动作和零修正。"
             "第四层读取各自的真实后继状态，再围绕策略自身指令扫描 5×5 网格。"
             "横向误差为 ±1 mm，时序误差为 ±20 ms，合计 1200 次四层回放。", "",
             "| 第三层动作 | 成塔回放 | 中心指令可连通的成功格数中位数（共 25 格） |",
             "| --- | ---: | ---: |"]
    for name, title in (("zero", "零修正"), ("actor", "SAC 决策")):
        b = [r["branches"][name] for r in rows]
        lines.append(f'| {title} | {sum(v["successes"] for v in b)}/{25*n} | '
                     f'{np.median([v["connected_to_center"] for v in b]):g} |')
    lines.extend(["", f"使用第三层动作后，成功格数在 {sum(v>0 for v in changes)} 个工况增加，"
                  f"{sum(v<0 for v in changes)} 个减少，{sum(v==0 for v in changes)} 个持平。"
                  "每个格子代表一次物理仿真，同一工况内的格子共享前缀。", "",
                  "![第三层动作和第四层容差](mechanism.png)", "", "[完整网格、落点与时序指令](mechanism.json)"])
    Path("MECHANISM.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
