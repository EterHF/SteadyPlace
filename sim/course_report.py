"""Validation-only model selection and case-paired final tables for the course report."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from sim.course_ablation import CORNERS
from sim.learn_baselines import write_json
from sim.placement_study import read_json, test_cases


LABEL = {"ff": "强前馈", "sac": "历史 SAC", "td3": "历史 TD3", "q": "两阶段拟合 Q",
         "native": "匹配 SAC 原幅度", "bounded": "收窄指令", "jitter": "收窄＋扰动训练",
         "focused": "收窄＋快周期加权", "combined": "收窄＋扰动训练＋快周期加权",
         "full": "完整策略", "no_third": "屏蔽第三层", "no_fourth": "屏蔽第四层",
         "only_lateral": "仅横向修正", "only_timing": "仅时序修正"}


def label(name):
    cell, _, release = name.partition(".")
    return LABEL[cell] + ("＋渐进卸载" if release == "ramp" else "")


def collect(files, split):
    batches = [read_json(path) for path in files]
    if not batches or any(b["split"] != split for b in batches):
        raise ValueError("Wrong split in experiment report")
    keys = [[(r["case"], r["error_mm_ms"]) for r in b["cases"]] for b in batches]
    if any(group != keys[0] for group in keys):
        raise ValueError("Unpaired cases or error vectors")
    return batches


def count_groups(batch, arm):
    counts = {name: [0, 0] for name in ("nominal", "clean", "corners", "all_four", "interior", "fast")}
    fastest_period = min(r["case"]["period_s"] for r in batch["cases"])
    def add(name, outcome):
        counts[name][0] += int(outcome)
        counts[name][1] += 1
    for row in batch["cases"]:
        trial = row["trials"][arm]
        if row["case"]["condition"] == "periodic":
            add("nominal", trial["clean"]["success"])
            continue
        add("clean", trial["clean"]["success"])
        corners = [trial[name]["success"] for name in CORNERS]
        add("all_four", all(corners))
        for value in corners:
            add("corners", value)
            if row["case"]["period_s"] == fastest_period:
                add("fast", value)
        if "interior" in trial:
            add("interior", trial["interior"]["success"])
    return counts


def selection(config):
    protocol = read_json(config["protocol"])
    batches = collect(config["inputs"], "validation")
    if [b["seed"] for b in batches] != protocol["seeds"] or any(len(b["cases"]) != 48 for b in batches):
        raise ValueError("Incomplete validation matrix")
    reference = protocol["reference"]
    candidates = [arm for arm in batches[0]["arms"] if arm != "native.step"]
    counts = {arm: [count_groups(b, arm) for b in batches] for arm in candidates}
    ref = counts[reference]
    threshold = protocol["promotion"]
    scores = {}
    for arm in candidates:
        data = counts[arm]
        gains = {g: [a[g][0] - b[g][0] for a, b in zip(data, ref, strict=True)]
                 for g in ("nominal", "clean", "corners")}
        eligible = (all(sum(gains[g]) >= -len(batches) * threshold["max_mean_extra_clean_losses_per_seed"]
                        for g in ("nominal", "clean"))
                    and sum(x >= 0 for x in gains["corners"]) >= threshold["min_nondecreasing_stress_seeds"])
        shear = [row["trials"][arm][point]["shear_ns"] for b in batches for row in b["cases"]
                 if row["case"]["condition"] == "low_friction" for point in CORNERS]
        cell, release = arm.split(".")
        complexity = sum(protocol["cells"][cell].values()) + int(release == "ramp")
        scores[arm] = {"eligible": eligible, "counts": data, "paired_gains": gains,
                       "rank_key": [sum(t["corners"][0] for t in data), sum(t["clean"][0] for t in data),
                                    -median(shear), -complexity]}
    selected = max((a for a in candidates if scores[a]["eligible"]), key=lambda a: scores[a]["rank_key"])
    write_json(Path("selection.json"), {"split": "validation", "reference": reference, "selected": selected,
                                        "scores": scores, "seeds": protocol["seeds"]})
    print("Validation selected", selected, flush=True)


def paired(rows, arm, ref):
    rescued = lost = joint = 0
    values = defaultdict(list)
    shear_all = []
    saturated = 0
    for row in rows:
        if row["case"]["condition"] != "low_friction":
            continue
        t, c = row["trials"][arm], row["trials"][ref]
        for k in CORNERS:
            a, b = t[k], c[k]
            rescued += a["success"] and not b["success"]
            lost += b["success"] and not a["success"]
            shear_all.append(a["shear_ns"] - b["shear_ns"])
            saturated += a["clipped"]
            if a["success"] and b["success"]:
                joint += 1
                for field in ("slip_mm", "peak_n", "finish_s"):
                    if a[field] is not None and b[field] is not None:
                        values[field].append(a[field] - b[field])
    return {"rescued": int(rescued), "lost": int(lost), "joint": joint, "saturated": saturated,
            "n": len(shear_all), "all_shear_delta_ns": median(shear_all),
            "paired_delta": {key: median(v) for key, v in values.items()}}


def absolute(batch, arm):
    corners = [row["trials"][arm][k] for row in batch["cases"]
               if row["case"]["condition"] == "low_friction" for k in CORNERS]
    values = {}
    for field in ("slip_mm", "peak_n", "shear_ns", "finish_s"):
        available = [r[field] for r in corners if r[field] is not None]
        values[field] = {"n": len(available), "median": median(available) if available else None,
                         "p90": float(np.quantile(available, .9)) if available else None}
    return values


def clustered_contrast(batches, terms, protocol):
    values = defaultdict(list)
    for i, row in enumerate(batches[0]["cases"]):
        if row["case"]["condition"] != "low_friction":
            continue
        effect = np.mean([sum(coef * b["cases"][i]["trials"][arm][point]["success"]
                              for arm, coef in terms.items()) for b in batches for point in CORNERS])
        values[row["case"]["period_s"]].append(float(effect))
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    samples = [rng.choice(x, (protocol["bootstrap_samples"], len(x)), replace=True) for x in values.values()]
    estimates = np.concatenate(samples, axis=1).mean(axis=1)
    return {"delta_pp": 100 * float(np.mean(sum(values.values(), []))),
            "ci95_pp": (100 * np.quantile(estimates, [0.025, 0.975])).tolist(),
            "clusters": sum(map(len, values.values())), "terms": terms}


def short(value, digits=2):
    return "—" if value is None else f"{value:+.{digits}f}"


def counts_text(scores, measure):
    numbers = [s[measure] for s in scores]
    if len({x[1] for x in numbers}) != 1:
        raise ValueError("Unequal denominators")
    return "、".join(str(x[0]) for x in numbers) + f" / {numbers[0][1]}"


def draw(table, reference, selected):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib import font_manager
    chinese = any(f.name == "Noto Sans SC" for f in font_manager.fontManager.ttflist)
    if chinese:
        plt.rcParams["font.family"] = "Noto Sans SC"
    colors = ["#126080", "#d17d24", "#46895b"]
    arms = list(table)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 5.1), layout="constrained")
    for seed_index, (seed, color) in enumerate(zip((41, 42, 43), colors, strict=True)):
        y = np.arange(len(arms)) + (seed_index - 1) * .14
        rate = [100 * table[a]["counts"][seed_index]["corners"][0] /
                table[a]["counts"][seed_index]["corners"][1] for a in arms]
        delta = [1000 * table[a]["pairs"][seed_index]["all_shear_delta_ns"] for a in arms]
        left.scatter(rate, y, c=color, s=26, label=f'{"种子" if chinese else "seed"} {seed}')
        right.scatter(delta, y, c=color, s=26)
    for ax in (left, right):
        ax.set_yticks(np.arange(len(arms)))
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    left.set_yticklabels([(label(name) if chinese else name.replace(".", " / ")) +
                          (" *" if name == selected else "") for name in arms],
                         fontsize=9)
    right.tick_params(axis="y", labelleft=False)
    left.set_xlabel("四角点扰动下的成塔率（%）" if chinese else "Four-corner stacking success (%)")
    right.set_xlabel("卸载切向冲量的配对变化（mN·s）" if chinese else "Paired change in release shear impulse (mN·s)")
    right.axvline(0, ls="--", lw=.8, c="#777777")
    left.legend(loc="best", fontsize=8)
    fig.suptitle("低摩擦独立测试　｜　参照为扰动训练 SAC　｜　* 表示验证集入选方法" if chinese else
                 f"Low-friction holdout   |   reference: {reference}   |   * validation selection")
    fig.savefig("ablation.png", dpi=180)
    plt.close(fig)


def report(config):
    protocol = read_json(config["protocol"])
    selection_data = read_json(config["selection"])
    selected = selection_data["selected"]
    baseline = protocol["reference"]
    batches = collect(config["factorials"], "test")
    refs = collect([config["references"]], "test")[0]
    masked = collect(config["masks"], "test")
    all_batches = [*batches, refs, *masked]
    expected = test_cases(protocol)
    for batch in all_batches:
        if [r["case"] for r in batch["cases"]] != expected:
            raise ValueError("Incomplete or unpaired final test suite")
        for source, r in zip(refs["cases"], batch["cases"], strict=True):
            if source["error_mm_ms"] != r["error_mm_ms"]:
                raise ValueError("Final evaluation errors do not match")
            trials = r["trials"]
            if set(trials) != set(batch["arms"]) or any(set(t) != set(r["error_mm_ms"]) for t in trials.values()):
                raise ValueError("Missing final test arm or intervention")
    for group in (batches, masked):
        if [b["seed"] for b in group] != protocol["seeds"]:
            raise ValueError("Missing final evaluation seed")
    for b, m in zip(batches, masked, strict=True):
        for case, check in zip(b["cases"], m["cases"], strict=True):
            if case["trials"][selected] != check["trials"]["full"]:
                raise ValueError("Unmasked replay does not reproduce selected policy exactly")
    table = {a: {"counts": [count_groups(b, a) for b in batches], "absolute": [absolute(b, a) for b in batches],
                 "pairs": [paired(b["cases"], a, baseline) for b in batches]} for a in batches[0]["arms"]}
    control = {a: {"counts": [count_groups(refs, a)], "absolute": [absolute(refs, a)],
                   "pairs": [paired(refs["cases"], a, "ff.step")]}
               for a in refs["arms"]}
    masks = {a: {"counts": [count_groups(b, a) for b in masked],
                 "pairs": [paired(b["cases"], a, "full") for b in masked]} for a in masked[0]["arms"]}
    contrasts = {
        "末层指令收窄": {"bounded.step": 1, "native.step": -1},
        "均匀采样时的扰动训练": {"jitter.step": 1, "bounded.step": -1},
        "无扰动训练时的快周期加权": {"focused.step": 1, "bounded.step": -1},
        "有扰动训练时的快周期加权": {"combined.step": 1, "jitter.step": -1},
        "快周期加权与扰动训练的交互": {"combined.step": 1, "jitter.step": -1, "focused.step": -1, "bounded.step": 1},
        "扰动 SAC 的渐进卸载": {"jitter.ramp": 1, "jitter.step": -1},
        "加权扰动 SAC 的渐进卸载": {"combined.ramp": 1, "combined.step": -1},
        "验证入选方法相对强学习参照": ({selected: 1, baseline: -1} if selected != baseline else {baseline: 0})}
    effects = {k: clustered_contrast(batches, terms, protocol) for k, terms in contrasts.items()}
    prebuilt = [(r["prebuilt_stable"], r) for r in refs["cases"] if r["case"]["condition"] == "low_friction"]
    feasible = {"stable": sum(x for x, _ in prebuilt), "cases": len(prebuilt),
                "ff_clean_failures_despite_stable_prebuilt": sum(x and not r["trials"]["ff.step"]["clean"]["success"]
                                                                 for x, r in prebuilt)}
    versus_ff = []
    for b in batches:
        joined = [{**r, "trials": {"actor": r["trials"][selected], "ff": f["trials"]["ff.step"]}}
                  for r, f in zip(b["cases"], refs["cases"], strict=True)]
        versus_ff.append(paired(joined, "actor", "ff"))
    result = {"selected_on_validation": selected, "seeds": protocol["seeds"], "archive_references": control,
              "factorial": table, "action_masks": masks, "contrasts": effects, "prebuilt": feasible,
              "selected_vs_feedforward": versus_ff, "physical_cadence_s": 20.92}
    write_json(Path("comparison.json"), result)
    line = ["# 变速输送托盘在线叠放：最终消融", "",
            f"验证阶段选定 **{label(selected)}**。各方法在同一批 144 个新工况完成物理回放，"
            "低摩擦与标称摩擦各 72 个。机械臂节拍均为 20.92 s。", "",
            "三种子按 41、42、43 顺序列出。四角点有 288 次回放，对应 72 个低摩擦工况。"
            "四角全过要求同一工况在四种误差组合下全部站稳。", ""]
    for heading, entries in (("冻结参照", control), ("匹配训练与卸载消融", table), ("入选策略的动作屏蔽", masks)):
        line.extend([f"## {heading}", "", "| 方法 | 标称干净 | 低摩擦干净 | 四角点 | 四角全过 | 随机内部点 | 最快周期四角点 |",
                     "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for a, entry in entries.items():
            counts = entry["counts"]
            line.append(f"| {label(a)} | " + " | ".join(counts_text(counts, k) for k in
                        ("nominal", "clean", "corners", "all_four", "interior", "fast")) + " |")
        line.append("")
    line.extend(["## 低摩擦四角点的配对差", "",
                 "参照为均匀采样的扰动 SAC＋原开爪。滑移和首触峰值统计共同成塔组，开爪剪切冲量统计全体回放。"
                 "时间差在各组均为 0 s。", "",
                 "| 方法 | 救回／新增失败 | 共同成塔 | 滑移差 mm | 首触峰值差 N | 卸载剪切冲量差 mN·s |",
                 "| --- | --- | --- | --- | --- | --- |"])
    for a, entry in table.items():
        pairs = entry["pairs"]
        row = ["、".join(f'{p["rescued"]}/{p["lost"]}' for p in pairs), "、".join(str(p["joint"]) for p in pairs)]
        row.extend("、".join(short(p["paired_delta"].get(field), 3) for p in pairs) for field in ("slip_mm", "peak_n"))
        row.append("、".join(short(1000 * p["all_shear_delta_ns"]) for p in pairs))
        line.append(f"| {label(a)} | " + " | ".join(row) + " |")
    line.extend(["", "低摩擦受扰全体试次的滑移、峰值力、剪切冲量和用时分别给出中位数、P90 和有效计数。"
                 "失败试次也进入全体滑移统计。", "",
                 "| 方法 | 撤手滑移中位数 mm | 首触峰值中位数 N | 首触峰值 P90 N | 卸载冲量中位数 mN·s |",
                 "| --- | --- | --- | --- | --- |"])
    for a, e in {**control, **table}.items():
        fields = (("slip_mm", "median", 1), ("peak_n", "median", 1), ("peak_n", "p90", 1), ("shear_ns", "median", 1000))
        stats = ["、".join("—" if v[f][stat] is None else f'{v[f][stat]*scale:.2f}' for v in e["absolute"])
                 for f, stat, scale in fields]
        line.append(f"| {label(a)} | " + " | ".join(stats) + " |")
    line.extend(["", "## 各改动的成塔率效应", "", "单位为百分点。95% 区间按周期分层重采样工况，保留同一工况的四个误差和三个种子。",
                 "", "| 比较 | 配对差 | 95% 区间 |", "| --- | ---: | ---: |"])
    for name, effect in effects.items():
        lo, hi = effect["ci95_pp"]
        line.append(f'| {name} | {short(effect["delta_pp"])} | [{short(lo)}, {short(hi)}] |')
    final_effect = effects["验证入选方法相对强学习参照"]
    lo, hi = final_effect["ci95_pp"]
    interpretation = ("验证保留了原有扰动 SAC。" if selected == baseline else
                      "独立测试支持成塔率有所提高。" if lo > 0 else
                      "独立测试显示成塔率下降。" if hi < 0 else "独立测试的区间覆盖零，尚无稳定的净成塔增益。")
    line.extend(["", "## 课堂汇报结论", "", interpretation +
                 f' 入选方法相对强学习参照的四角点成塔率差为 {short(final_effect["delta_pp"])} 个百分点。'
                 f' 它相对强前馈的救回／新增失败依次为 ' + "、".join(f'{p["rescued"]}/{p["lost"]}' for p in versus_ff) + "。",
                 "", f'居中预堆塔在低摩擦组有 {feasible["stable"]}/{feasible["cases"]} 个工况能独立站稳两周期。'
                 f' 其中强前馈干净指令仍失败 {feasible["ff_clean_failures_despite_stable_prebuilt"]} 组。', "",
                 "动作屏蔽检验冻结策略的使用方式，卸载剪切冲量与首触峰值对应不同的物理阶段。"
                 "测试覆盖已知往复轨迹中的新相位，位姿与速度来自仿真，三种子区间未计入更广泛训练随机性的影响。", "",
                 "![消融汇总](ablation.png)", "", "[逐项统计与区间](comparison.json) · "
                 "[第三层与末层容差的开发集网格](MECHANISM.md) · [基线与评测协议](PROTOCOL.md)"])
    draw(table, baseline, selected)
    Path("RESULTS.md").write_text("\n".join(line) + "\n", encoding="utf-8")


def main():
    config = read_json("config.json")
    {"select": selection, "report": report}[config["stage"]](config)
