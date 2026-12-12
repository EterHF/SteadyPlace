# `results/` 实验结果资产与 CSV 数据字典

本目录存放 **SteadyPlace** 经过多进程完整评测核验的静态实验结果资产（共 **6 份 CSV 数据表、6 张高清实验图、6 段原速仿真对比视频**）。无需安装 MuJoCo 或配置 GPU/EGL 环境，即可直接用于数据分析、论文制表与课程汇报 PPT 制作。

> **相关文档**：[返回项目主页](../README.md) · [七阶段实验演进与结论解读](../EXPERIMENTS.md) · [核心算法原理](../docs/METHODS.md) · [PPT 制作与下一步改进指南](../docs/HANDOFF_AND_PPT.md)

---

## 1. 目录资产清单

```text
results/
├── README.md                 # 本数据字典与图表/视频索引
├── benchmark.csv             # 主汇总表（120 行）：覆盖全部 split × condition × method 的成塔率与过程指标中位数
├── paired.csv                # 配对统计表（154 行）：按 16 个包装组合聚类重采样 10,000 次的差值 (pp) 与 95% CI
├── orders.csv                # 顺序效应表（16 行）：主方案 m2_both 在 16 组留出包装上的原序 vs 逆序成败对照
├── transport_summary.csv     # 运输分叉表（12 行）：3 种方法在 4 条归位后托盘速度轨迹下的存活与加速度统计
├── causes.csv                # 失败归因表（83 行）：fresh/disturbed 下 15 种方法（共 4,320 单）的结局原因分布
├── instability.csv           # 失稳明细表（80 行）：主方案 m2_both 通过撤手检查后运输失败的 80 单逐例诊断
├── figures/                  # 6 张高清中文实验图（PNG）
│   ├── factorial.png         # 单次与闭环 SAC × 4 种落点几何修正的八组因子消融柱状图
│   ├── vision.png            # 8 档视觉延迟/丢帧/偏移下常规观察 vs 主动复查对比图
│   ├── withdrawal.png        # 撤手时刻至第 1~6 运输周期的存活率衰减曲线
│   ├── orders.png            # P00~P15 十六组留出包装的原序与逆序成功次数对比图
│   ├── height.png            # 2~6 件连续叠放层数的成塔率退化曲线
│   └── timing.png            # 4 个接触动作窗口 × 3 档腕部推力幅值的成塔率热力图
└── videos/                   # 6 段同种子（seed=793）、同扰动（正向 2.4N 持续推力）正反序仿真对比视频（MP4）
    ├── P15_drawn_fail.mp4    # P15 原序（酸奶杯>纸盒>茶叶罐>茶叶罐）：运输期倾覆失败（整组 0/9）
    ├── P15_reverse_pass.mp4  # P15 逆序（茶叶罐>茶叶罐>纸盒>酸奶杯）：稳健经受六周期成功（整组 9/9）
    ├── P04_drawn_pass.mp4    # P04 原序（茶叶罐>调料罐>纸盒>调料罐）：六周期成功（整组 7/9）
    ├── P04_reverse_fail.mp4  # P04 逆序（调料罐>纸盒>调料罐>茶叶罐）：窄顶调料罐在底层失稳（整组 0/9）
    ├── P07_drawn_fail.mp4    # P07 原序（纸盒>纸盒>调料罐>调料罐）：头重脚轻倾覆（整组 0/9）
    └── P07_reverse_fail.mp4  # P07 逆序（调料罐>调料罐>纸盒>纸盒）：该种子失败个例（整组救回 3/9）
```

---

## 2. 六份 CSV 数据表逐列字段字典

### 2.1 `benchmark.csv`（以及 `runs/.../summary.csv`）

按 `(split, condition, method)` 聚合每个实验条件下各方法的整体表现（共 120 行数据）：

| 字段名 | 类型 | 单位 / 取值示例 | 精确定义与阅读注意 |
|---|---|---|---|
| `split` | string | `fresh`, `test`, `vision`, `height`, `timing` | 实验划分名称。**`fresh` 与 `test` 工位参数不同，严禁跨划分直接相减** |
| `condition` | string | `disturbed`, `quiet`, `shift`, `delay_200`, `height_6`, `open_2.4_pos` | 具体评测工况；其中 `disturbed` 是 `positive`、`negative`、`multiple` 三种腕部推力的合集 |
| `method` | string | `m2_both`, `m2_active`, `matched_both`, ... | 策略代号（全部 24 种代号释义见 [`EXPERIMENTS.md` 方法速查](../EXPERIMENTS.md#全方法代号与代码映射总表)） |
| `success` | int | `165` | 通过撤手前检查且稳定撑过归位后 **连续 6 个托盘周期** 的成功作业数 |
| `jobs` | int | `288`, `96`, `32` | 提交评测的总作业数（分母，包含提前视觉盲停的作业） |
| `pct` | float | `57.29` | 六周期成塔率百分比 `round(100 * success / jobs, 2)` |
| `off_mm` | float | `4.222` | **脱指偏差中位数（mm）**：先取单次作业内各件脱指时刻底面相对下层承托面沿轨偏差的最大绝对值，再跨有效作业取中位数 |
| `off_mm_jobs` | int | `288`, `81` | 至少有 1 件成功完成抓取并测得 `off_mm` 的有效作业数 |
| `slip_mm` | float | `1.459` | **短时滑移中位数（mm）**：脱指确认后 `0.20 s` 内相对位置最大漂移量的单内最大值之跨单中位数 |
| `slip_mm_jobs` | int | `288` | 测得有效 `slip_mm` 的作业数 |
| `peak_n` | float | `7.018` | **首触峰值冲击力中位数（N）**：首触 `> 0.05 N` 后 `0.10 s` 内法向接触力峰值的单内最大值之跨单中位数 |
| `peak_n_jobs` | int | `288` | 测得有效 `peak_n` 的作业数 |
| `work_s` | float | `27.5`, `28.32`, `11.1` | **作业工时中位数（s）**：含主动复查等待，不含归位后的六周期验证。注意若数值异常偏小（如 `11.1 s`），代表中途失测提前停机而非提速 |
| `work_s_jobs` | int | `288` | 记录工时的总作业数（恒等于 `jobs`） |
| `attempts` | int | `1138` | 该组全部作业累计发起的抓取尝试总件数（4 件满额完单时理想上限为 `4 × jobs`） |
| `off_count` / `slip_count` / `peak_count` | int | `1129` | 该组累计有效测得脱指偏差 / 滑移 / 首触峰值力的总件数 |

### 2.2 `paired.csv`（配对差值与 95% 置信区间，共 154 行）

所有配对均先按完全相同的 `(pair, case, profile, seed)` 逐单相减，再以 16 个独立包装组合 `pair`（`P00`~`P15`）为聚类抽样单元做 `10,000` 次有放回 Bootstrap 重采样（见 [`supplementary/effects.py`](../supplementary/effects.py)）：

| 字段名 | 含义与两种行模式说明 |
|---|---|
| `split`, `condition`, `method`, `baseline` | **模式 A（同工况比不同方法）**：`condition` 为工况名（如 `disturbed`, `delay_200`），比较 `method` 减 `baseline`（如 `m2_active` 减 `m2_both`）。<br/>**模式 B（同方法比不同工况）**：在 `vision`、`height`、`timing`、`transport` 中，若 `condition` 列写的是方法名（如 `m2_both`），则 `method` 列为测试工况（如 `fast` 或 `height_6`），`baseline` 列为基准工况（`nominal`、`height_4` 或 `quiet`）。 |
| `bags` | 参与聚类重采样的独立包装组合数（完整测试集恒为 `16`） |
| `pairs` | 精确配对的作业对数（主实验 `288`，单视觉/高度/时机工况 `96`［规则组 `32`］，运输组为撤手合格单数如 `245`） |
| `pp` | **`method - baseline` 的成塔率百分点差值**。**注意**：若想汇报 `baseline` 相对 `method` 的差值，请取 `-pp`！ |
| `lower95`, `upper95` | `pp` 的双侧 95% Bootstrap 置信区间下限（`2.5%` 分位）与上限（`97.5%` 分位）；反向引用时区间变为 `[-upper95, -lower95]` |

### 2.3 `orders.csv`（16 组留出包装的正反序成塔对比，共 16 行）

针对主方案 `m2_both` 在 `fresh / disturbed` 下的 16 组留出包装（每组正序 9 单 = 3 种推力 × 3 种子，逆序 9 单）：

- `pair`：包装组合编号 `P00` ~ `P15`。
- `bottom_to_top`：原序（`drawn`）**从底层（托盘顶面）到最顶层（第 4 层）** 的物品序列（逆序 `reverse` 则完全倒置）。
- `kinds`：4 件中包含几种不同类别的包装（2~4 种）。
- `order_changed`：反转后序列是否真的改变（仅回文组合 `P10` 为 `False`，其余 15 组均为 `True`）。
- `jobs_per_order`：每种顺序的评测作业数（恒为 `9`）。
- `drawn_success` / `reverse_success`：原序 / 逆序各自的成功单数（满分 `9`）。
- `drawn_only` / `reverse_only`：在同一推力与同一种子下，**仅原序成功而逆序失败** / **仅逆序成功而原序失败**的配对次数。

### 2.4 `transport_summary.csv`（运输轨迹分叉汇总，共 12 行）

- `method`：对比的 3 种方法（`m2_both`, `single_both`, `m2_balance`）。
- `mode`：归位后分叉的 4 条运输轨迹（`slow` 0.8 倍速、`nominal` 原速、`fast` 1.2 倍速、`variable` 双频非周期变速）。
- `jobs`：总作业数（`288`）。
- `eligible`：**撤手前完单合格 (`valid = True`)** 的作业数（如 `m2_both` 为 `245` 单）——运输分叉的配对置信区间以此为分母。
- `success`：在该运输轨迹下最终通过 6 周期验证的单数。
- `recovered` / `lost`：在撤手合格子集中，相对原速 `nominal` **新增挽回成功** / **额外倒塔损失**的作业单数。
- `median_peak_acc_m_s2` / `median_rms_acc_m_s2`：6 个验证周期内托盘实际峰值水平加速度与均方根加速度的中位数（`m/s²`）。

### 2.5 `causes.csv` 与 `instability.csv`（失败阶段与失稳时间线诊断）

- **`causes.csv`**：统计 `fresh / disturbed` 下全部 15 种方法（`15 × 288 = 4,320` 单）按 `(method, cause)` 分组的作业数 `jobs`。常见 `cause` 取值：
  - `success`：六周期成塔成功；
  - `transport_instability`：撤手时有承托，但在归位或随后 6 个运输周期内倒塔/失序；
  - `unsupported_at_withdrawal`：某件回撤时未获得下层有效法向承托；
  - `support_observation_expired` / `support_unobservable` / `feeder_unobservable` / `tray_motion_unobservable`：相应传感器估计缺失或超 `0.40 s` 触发安全盲停。
- **`instability.csv`**：专门列出主方案 `m2_both` 中 `cause == "transport_instability"` 的全部 **80 单**明细：
  - `first_bad_cycle`（`1..6`）：正式进入 `verify` 后第一个未达标的周期编号；
  - `order_lost_s` / `verify_start_s` / `since_withdrawal_s`：首次违反层间高度差判据的仿真时刻、六周期验证起始时刻、以及距末件撤手的耗时（秒）；
  - `lost_stage`：首次层间失序发生在哪个阶段（`inspect` 归位途中 25 单、`observe` 观察驻留 3 单、`verify` 正式六周期内 51 单、`no_order_loss` 高度未塌但接触链掉帧 1 单）；
  - `interface`（`1..3`）：最先失序的层间界面编号。

---

## 3. 新跑实验产物（`runs/`）附加文件说明

执行 `./run.sh` 后，输出目录 `runs/<suite>/<timestamp>/` 除生成与上述同构的 `summary.csv`、`paired.csv`、`orders.csv`、`transport_summary.csv` 外，还会保存：

- `config.json`：完整运行参数快照（含 `seeds`、`smoke` 标志、渲染后端 `egl` 及 `--weights` 复用权重的 SHA-256 校验值）；
- `<method>-<seed>.npz`：训练导出的纯 NumPy 策略权重快照（可被后续 `--weights` 直接加载）；
- `trials.csv`：**逐单原始明细表**（每单一行，含 `case`, `pair`, `profile`, `seed`, `six`, `cause`, `off_mm`, `slip_mm`, `peak_n`, `work_s`, `attempts`, `frames_delivered`, `rechecks` 等完整字段）；
- `transport.csv`：运行 `--suite transport` 时生成的逐单×4 轨迹明细（含每周期的接触保持率列表 `support_fraction`）；
- `reversals.csv`：运行 `--suite review` 时导出的 `test` 集上 `single` 与 `m2` 一成一败的逐例几何诊断对照表。

---

## 4. 常用 Python 快速筛选示例

```python
import csv
from pathlib import Path

root = Path("results")

# 1. 查询 fresh/disturbed 下所有方法按成塔率从高到低排序
rows = [
    r for r in csv.DictReader((root / "benchmark.csv").open())
    if r["split"] == "fresh" and r["condition"] == "disturbed"
]
for r in sorted(rows, key=lambda x: float(x["pct"]), reverse=True):
    print(f"{r['method']:14s}  {r['pct']:>5s}% ({r['success']}/{r['jobs']})  "
          f"off={r['off_mm']}mm  slip={r['slip_mm']}mm")

# 2. 查询主动复查 m2_active 相对 m2_both 在各视觉退化工况下的增益与 95% CI
for r in csv.DictReader((root / "paired.csv").open()):
    if r["split"] == "vision" and r["method"] == "m2_active" and r["baseline"] == "m2_both":
        print(f"{r['condition']:10s}  Δ = {float(r['pp']):+6.2f} pp  "
              f"95% CI [{r['lower95']}, {r['upper95']}]")
```

---

## 5. 六张核心实验图表预览画廊

| 落点配准与对中因子消融 (`factorial.png`) | 视觉退化与主动复查 (`vision.png`) |
|---|---|
| ![factorial](figures/factorial.png) | ![vision](figures/vision.png) |
| **撤手至六周期存活衰减 (`withdrawal.png`)** | **16 组包装正反序对比 (`orders.png`)** |
| ![withdrawal](figures/withdrawal.png) | ![orders](figures/orders.png) |
| **2~6 件连续叠放高度退化 (`height.png`)** | **腕部推力时机×幅值热力图 (`timing.png`)** |
| ![height](figures/height.png) | ![timing](figures/timing.png) |
