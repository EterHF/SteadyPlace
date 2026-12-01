"""Summarize paired phase/period/corner experiments without treating replays as independent."""

from collections import defaultdict
import numpy as np

from sim.course_ablation import CORNERS
from sim.learn_baselines import write_json


def by_method(data):
    methods = defaultdict(dict)
    for row in data["rows"]:
        case = row["case"]
        key = (case["period_s"], case["start_phase_deg"], case["condition"])
        rows = methods[row["variant"]]
        if key in rows:
            raise ValueError("Repeated physical condition")
        rows[key] = row["trials"]
    return methods


def rate(values):
    return sum(values) / len(values)


def summarize(rows, spec, split):
    bins = spec[f"{split}_phase_bins"]
    periods = spec["periods_s"] if split == "confirmation" else spec["validation_periods_s"]
    if len(rows) != 2 * len(periods) * bins:
        raise ValueError("Incomplete test matrix")
    names = sorted(next(iter(rows.values())))
    counts = {}
    case_rates = defaultdict(list)
    stress = []
    for period in periods:
        low = sorted(k for k in rows if k[0] == period and k[2] == "low_friction")
        nominal = sorted(k for k in rows if k[0] == period and k[2] == "periodic")
        if len(low) != bins or [k[1] for k in low] != [k[1] for k in nominal]:
            raise ValueError("Unpaired friction conditions")
        for k in low:
            successes = [rows[k][a][p]["success"] for a in names for p in CORNERS]
            case_rates[period].append(rate(successes))
    all_times = []
    for name in names:
        clean, nominal, interior, robust = [], [], [], []
        period_counts = defaultdict(list)
        for (period, _, condition), arms in sorted(rows.items()):
            if sorted(arms) != names:
                raise ValueError("Incomplete actor set")
            points = arms[name]
            for record in points.values():
                all_times.append(record["finish_s"])
                if record["success"] and (not record["four_grasps_and_lifts"] or record["arm_contact_steps_after_retreat"]):
                    raise ValueError("Invalid physical completion")
            if condition == "periodic":
                nominal.append(points["clean"]["success"])
                continue
            clean.append(points["clean"]["success"])
            if "interior" in points:
                interior.append(points["interior"]["success"])
            trials = [points[p] for p in CORNERS]
            stress.extend(trials)
            happy = [trial["success"] for trial in trials]
            period_counts[period].extend(happy)
            robust.append(all(happy))
        corner_flags = sum(period_counts.values(), [])
        counts[name] = {"corners": [sum(corner_flags), len(corner_flags)], "all_four": [sum(robust), len(robust)],
                        "clean": [sum(clean), len(clean)], "nominal": [sum(nominal), len(nominal)],
                        "interior": [sum(interior), len(interior)],
                        "periods": {p: [sum(v), len(v)] for p, v in period_counts.items()}}
    if not np.allclose(all_times, spec["cadence_s"], rtol=0., atol=1.e-8):
        raise ValueError("Arm cadence changed")
    def distribution(field, records):
        values = [r[field] for r in records if r[field] is not None]
        return {"n": len(values), "total": len(records),
                "median": float(np.median(values)) if values else None,
                "p90": float(np.quantile(values, .9)) if values else None}
    return {"counts": counts, "case_rates": dict(case_rates),
            "rate": float(np.mean(list(case_rates.values()))),
            "fast_rate": rate(case_rates[min(periods)]),
            "nominal_rate": float(np.mean([v["nominal"][0]/v["nominal"][1] for v in counts.values()])),
            "metrics": {field: distribution(field, stress) for field in ("slip_mm", "peak_n", "shear_ns", "finish_s")},
            "clipped": sum(r["clipped"] for r in stress), "touch_before_open": sum(r["touch_before_open"] for r in stress),
            "total": len(stress)}


def interval(values, protocol):
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    samples = [rng.choice(values[p], size=(protocol["bootstrap_samples"], len(values[p])), replace=True)
               for p in sorted(values)]
    return np.quantile(np.concatenate(samples, axis=1).mean(axis=1), [.025, .975]).tolist()


def pair_comparison(a_rows, b_rows):
    saved = lost = joint = 0
    slip, peak = [], []
    for k, a in sorted(a_rows.items()):
        if k[2] != "low_friction":
            continue
        b = b_rows[k]
        names = sorted(a if len(a) >= len(b) else b)
        for name in names:
            aa = a[name] if name in a else next(iter(a.values()))
            bb = b[name] if name in b else next(iter(b.values()))
            for point in CORNERS:
                x, y = aa[point], bb[point]
                saved += x["success"] and not y["success"]
                lost += y["success"] and not x["success"]
                if x["success"] and y["success"]:
                    joint += 1
                    slip.append(x["slip_mm"] - y["slip_mm"])
                    if x["peak_n"] is not None and y["peak_n"] is not None:
                        peak.append(x["peak_n"] - y["peak_n"])
    return {"saved": saved, "lost": lost, "joint": joint,
            "median_joint_slip_delta_mm": float(np.median(slip)) if slip else None,
            "median_joint_impact_delta_n": float(np.median(peak)) if peak else None}


def generate_report(data, selection, config, spec, destination):
    rows = by_method(data)
    models = {name: summarize(group, spec, "confirmation") for name, group in rows.items()}
    primary = models["primary"]
    contrasts = {}
    for k, other in models.items():
        if set(rows["primary"]) != set(rows[k]):
            raise ValueError("Comparison methods used different cases")
        values = {p: np.array(vals) - other["case_rates"][p] for p, vals in primary["case_rates"].items()}
        contrasts[k] = {"delta": primary["rate"] - other["rate"], "ci95": interval(values, spec),
                        **pair_comparison(rows["primary"], rows[k])}
    for model in models.values():
        model["ci95"] = interval(model["case_rates"], spec)
        if all(all(v == 1. for v in values) for values in model["case_rates"].values()):
            n_phases = sum(len(values) for values in model["case_rates"].values())
            model["all_pass_lower95"] = .05 ** (1. / n_phases)
    write_json(destination / "comparison.json", {"selection": selection["id"], "split": "confirmation",
               "methods": models, "paired": contrasts, "configs": config["variants"], "frozen": selection["hashes"]})
    def frac(values):
        return f"{sum(v[0] for v in values)}/{sum(v[1] for v in values)}"
    def pct(x):
        return f"{100*x:.1f}%"
    labels = config["labels"]
    lines = ["# 变速输送托盘四层叠放的独立测试", "",
             f"冻结方案为 {selection['id']}。验证集低摩擦成塔率 {pct(selection['scores'][selection['id']]['rate'])}，"
             f"独立测试为 **{pct(primary['rate'])}**，按输送周期分层、以相位为单位重采样的 95% 区间为 "
             f"{pct(primary['ci95'][0])}–{pct(primary['ci95'][1])}。", "",
             "每个周期使用 24 个新起始相位。低摩擦和标称摩擦各 72 个工况。"
             "低摩擦主指标包含第四块横向 ±1 mm 和时序 ±20 ms 的四种执行误差。"
             "从四个散块抓起，机械臂在 20.92 s 撤离，随后再观察一个完整输送周期。", "",
             "| 方法 | 成塔率 | 1.39 s | 1.42 s | 1.45 s | 四角全过 | 标称无误差 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key in labels:
        m = models[key]
        v = list(m["counts"].values())
        cells = [frac([c["periods"][p] for c in v]) for p in spec["periods_s"]]
        lines.append("| " + " | ".join([labels[key], pct(m["rate"]), *cells, frac([c["all_four"] for c in v]),
                                        frac([c["nominal"] for c in v])]) + " |")
    lines.extend(["", "## 主方案的逐种子结果", "", "| 策略 | 低摩擦四角点 | 四角全过 | 低摩擦无误差 | 随机内部误差 | 标称无误差 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for a, c in primary["counts"].items():
        lines.append("| " + " | ".join([a, *(frac([c[f]]) for f in ("corners", "all_four", "clean", "interior", "nominal"))]) + " |")
    lines.extend(["", "## 滑移、冲击与节拍", "", "统计覆盖全部低摩擦四角点回放。冲击统计第四块首触后 100 ms 的峰值，"
                  "无首触的回放单独计数。滑移取撤手观察周期内相邻层沿输送方向的最大相对位移变化。", "",
                  "| 方法 | 滑移中位 / P90（mm） | 冲击中位 / P90（N） | 有首触 / 总数 | 节拍（s） |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    def two(metric):
        return f"{metric['median']:.2f} / {metric['p90']:.2f}" if metric["n"] else "—"
    for key in labels:
        m = models[key]["metrics"]
        lines.append(f"| {labels[key]} | {two(m['slip_mm'])} | {two(m['peak_n'])} | {m['peak_n']['n']}/{m['peak_n']['total']} | {m['finish_s']['median']:.2f} |")
    d = contrasts["native"]
    lines.extend(["", f"相对原 SAC 的配对成塔率变化为 {100*d['delta']:+.1f} 个百分点，95% 区间为 "
                  f"{100*d['ci95'][0]:+.1f} 至 {100*d['ci95'][1]:+.1f}。在种子配对的回放中救回 {d['saved']} 次，"
                  f"新增失败 {d['lost']} 次。共同成塔的 {d['joint']} 次中，滑移差中位数 {d['median_joint_slip_delta_mm']:+.2f} mm，"
                  f"冲击差中位数 {d['median_joint_impact_delta_n']:+.2f} N。", "",
                  selection["description"], "",
                  "固定方法每个物理工况只计一次。三种子方法按相位配对，置信区间以固定训练种子为条件。"
                  "新增的控制自由度是对运输和撤离时间的重新分配。托盘指令、致动器限幅、摩擦、撤手判据和总节拍相同。"
                  "评测使用已知托盘轨迹和 MuJoCo 提供的积木位姿真值。后续单目 RGB 配对试验见[视觉实验](../vision_pilot/RESULTS.md)。非周期输送和更广的接触参数变化仍待验证。", "",
                  "[评测协议](PROTOCOL.md) · [冻结记录与验证排名](selection.json) · [完整统计](comparison.json) · [回放核对](witness.json)", ""])
    if "all_pass_lower95" in primary:
        n = sum(len(v) for v in primary["case_rates"].values())
        lines[3:3] = ["", f"{n} 个独立抽取的相位在四种误差下均成功，经验重采样区间退化到 100%–100%。"
                       f"按独立相位计算，四角全过概率的单侧 95% 下界为 {pct(primary['all_pass_lower95'])}。"]
    (destination / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
