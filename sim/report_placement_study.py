"""Summarize verified paired outcomes after completion of the four experiments."""

from pathlib import Path
from statistics import median

from sim.learn_baselines import write_json
from sim.placement_study import read_json
from sim.release_experiments import summarize


def comparison(rows, reference, *, condition=None, scenario=None):
    filtered = []
    for row in rows:
        if condition is not None and row["case"]["condition"] != condition:
            continue
        methods = row["methods"] if scenario is None else row["results"].get(scenario)
        if methods:
            filtered.append({"methods": {name: {"plan": None, **r} for name, r in methods.items()}})
    return summarize(filtered, reference)


def tally(metric):
    return f"{metric[0]}/{metric[1]}"


def success(scores, name):
    return scores["methods"][name]["successes"], scores["n"]


def deltas(data, key, digits):
    record = data["paired_measurements"].get(key)
    return "—" if record is None else f"{record['paired_delta_median']:+.{digits}f}"


def physical_table(rows, reference, names, *, intermediate=False):
    nominal = comparison(rows, reference, condition="periodic")
    low = comparison(rows, reference, condition="low_friction")
    other = comparison(rows, reference, condition="intermediate_friction") if intermediate else None
    prefix = "| 方法 | 标称摩擦 | 低摩擦 | " + ("中间摩擦 | " if intermediate else "")
    result = [prefix + "救回 / 新增失败 | 滑移差 (mm) | 首触峰值差 (N) | 用时 (s) |",
              "| --- |" + " ---: |" * (7 if intermediate else 6)]
    for name, label in names.items():
        row = low["methods"][name]
        cells = [label, tally(success(nominal, name)), tally(success(low, name))]
        if other:
            cells.append(tally(success(other, name)))
        cells += [f"{row['rescued_vs_reference']} / {row['lost_vs_reference']}",
                  deltas(row, "post_release_slip_mm", 3), deltas(row, "touch_peak_n", 3), "20.92"]
        result.append("| " + " | ".join(cells) + " |")
    return result, {"nominal": nominal, "low": low, "intermediate": other}


def compare_reference(expected, rows, reference):
    matched = 0
    for row in rows:
        case = row["case"]
        key = (case["period_s"], case["start_phase_deg"], case["condition"])
        if key in expected:
            record = row["methods"][reference]
            original = expected[key]
            if any(record[field] != original[field] for field in ("metrics", "actions", "post_release_slip_mm")):
                raise RuntimeError(f"The neutral replay diverged for {reference}, {case}")
            matched += 1
    if matched != len(expected):
        raise RuntimeError(f"Only {matched}/{len(expected)} shared cases matched for {reference}")


def report(config):
    seeds = config["seeds"]
    tolerance = [read_json(path) for path in config["tolerance"]]
    if [r["seed"] for r in tolerance] != seeds or any(r["decisions"] != config["budget"] for r in tolerance):
        raise RuntimeError("Missing comparable tolerance experiment seeds or budgets")
    initial = tolerance[0]["cases"]
    expected = {(r["case"]["period_s"], r["case"]["start_phase_deg"], r["case"]["condition"]):
                r["results"]["clean"]["feedforward"] for r in initial}
    for seed in tolerance[1:]:
        for a, b in zip(initial, seed["cases"], strict=True):
            if a["case"] != b["case"] or any(a["results"][s]["feedforward"] != b["results"][s]["feedforward"]
                                            for s in a["results"]):
                raise RuntimeError("Tolerance seed evaluations do not share the same reference and cases")

    load = read_json(config["transfer"])["cases"]
    history = read_json(config["history"])
    tray = read_json(config["tray"])["cases"]
    for rows, reference in ((load, "step_open"), (history["cases"], "feedforward"), (tray, "original")):
        compare_reference(expected, rows, reference)

    lines = ["# 变速托盘四项控制实验", "",
             "所有方法在新的密封相位上做配对仿真。节拍为 20.92 s，撤手后按完整原输送周期判定成塔。"
             "表中滑移和冲击为低摩擦共同成塔工况的逐组差值中位数。", "",
             "## 1. 第三层预留末层执行容差", "",
             f"随机种子 {', '.join(map(str, seeds))}。每个 SAC 与拟合值对照使用 {config['budget']} 次物理决策。"
             "拟合值的三个策略共用训练分支，随机种子间的数据相同。两组执行误差结合 ±1 mm 和 ±20 ms，"
             "每个相位只试两个相反方向。", "",
             "| 种子 | 方法 | 标称 | 低摩擦原指令 | 低摩擦受扰 | 扰动后救回 / 新增失败 | 滑移差 (mm) | 首触峰值差 (N) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    scores = {"tolerance": []}
    for trial in tolerance:
        rows = trial["cases"]
        nominal = comparison(rows, "feedforward", condition="periodic", scenario="clean")
        clean = comparison(rows, "feedforward", condition="low_friction", scenario="clean")
        perturbed = [{"case": r["case"], "methods": m} for r in rows for name, m in r["results"].items() if name != "clean"]
        stress = comparison(perturbed, "feedforward", condition="low_friction")
        anticipatory = comparison(perturbed, "fourth_robust_q", condition="low_friction")
        scores["tolerance"].append({"seed": trial["seed"], "nominal": nominal, "clean": clean,
                                    "stress": stress, "stress_vs_fourth_robust": anticipatory})
        for key, label in (("feedforward", "强前馈"), ("nominal_q", "名义目标"),
                           ("fourth_robust_q", "仅末层容差"), ("anticipatory_q", "第三层学习容差"),
                           ("sac", "扰动训练 SAC")):
            row = stress["methods"][key]
            cells = [str(trial["seed"]), label, tally(success(nominal, key)), tally(success(clean, key)),
                     tally(success(stress, key)), f"{row['rescued_vs_reference']} / {row['lost_vs_reference']}",
                     deltas(clean["methods"][key], "post_release_slip_mm", 3),
                     deltas(clean["methods"][key], "touch_peak_n", 3)]
            lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## 2. 渐进卸载", ""]
    table, scores["transfer"] = physical_table(load, "step_open", {"step_open": "原开爪", "fixed_ramp": "固定斜坡",
                                                                    "feedback": "腕力反馈卸载"})
    lines += table
    lines += ["", "低摩擦所有试次的第四层开爪切向冲量中位数如下。", ""]
    low = [r["methods"] for r in load if r["case"]["condition"] == "low_friction"]
    shear = {k: median(r[k]["releases"][-1]["shear_impulse_ns"] for r in low) for k in low[0]}
    scores["transfer"]["last_release_shear_median_ns"] = shear
    for method, impulse in shear.items():
        lines.append(f"- {method} 为 {impulse:.4f} N·s。")

    lines += ["", "## 3. 早期接触响应估计", ""]
    table, scores["history"] = physical_table(history["cases"], "instant", {"feedforward": "强前馈",
        "instant": "瞬时观测 SAC", "history": "历史 SAC", "forecast": "历史＋响应估计 SAC",
        "forecast_shuffled": "同运动下打乱历史"}, intermediate=True)
    lines += table
    mae = history["forecast_mae_mm"]
    control_mae = history["constant_mae_mm"]
    lines += ["", f"首轮训练种子为 {history['training'][0]['seed']}。早期两层响应预测的 MAE 为 "
              f"{mae[0]:.3f}、{mae[1]:.3f} mm，常数对照为 {control_mae[0]:.3f}、{control_mae[1]:.3f} mm。"]
    scores["history"]["forecast_mae_mm"] = mae
    scores["history"]["constant_mae_mm"] = control_mae

    lines += ["", "## 4. 机械臂和托盘协同调度", ""]
    table, scores["tray"] = physical_table(tray, "original", {"original": "原驱动", "aligned": "接触窗对齐",
                                                               "reversed": "等代价错峰"})
    lines += table
    lines += ["", "实际轨迹的末次撤手误差按 1 mm 和 20 mm/s 检查。峰值测量覆盖第三、第四层动作区间。", ""]
    motion = {}
    for key in ("original", "aligned", "reversed"):
        selected = [r["methods"][key] for r in tray]
        motion[key] = {
            "scheduled_cases": sum(bool(r["schedule"]) for r in selected),
            "rejoined_cases": sum(r["within_rejoin_tolerance"] for r in selected),
            "contact_accel_rms_median": median(r["contact_window_accel_rms_m_s2"] for r in selected),
            "realized_speed_within_limit": sum(r["realized_speed_within_limit"] for r in selected),
            "realized_accel_within_limit": sum(r["realized_accel_within_limit"] for r in selected),
        }
        result = motion[key]
        lines.append(f"- {key} 的接触窗参考加速度 RMS 中位数为 {result['contact_accel_rms_median']:.3f} m/s²，"
                     f"实测撤手状态进入误差范围 {result['rejoined_cases']}/{len(tray)}。")
    scores["tray"]["motion"] = motion

    write_json(Path("comparison.json"), scores)
    Path("RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Verified shared clocks, references and all four comparisons.", flush=True)


if __name__ == "__main__":
    report(read_json("config.json"))
