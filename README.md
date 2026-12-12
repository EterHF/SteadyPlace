# SteadyPlace · 变速输送托盘上的在线叠放

在 MuJoCo 仿真中，Panda 机械臂从单件料口逐件取出 4 件异形包装，叠到往复变速的托盘上（位移 ±105 mm，标称周期 1.75 s）。
控制器用带延迟和偏移的 10 Hz 单目图像估计托盘和承托面的运动，结合 500 Hz 关节编码器控制手臂，不读取仿真真值。
放下时看似平稳的塔，可能在托盘下一次加减速时倾覆。**撤手后整塔须稳定经受 6 个往复周期，才算成功。**

**[实验指南与详细复盘](EXPERIMENTS.md)** · [方法速查](EXPERIMENTS.md#方法速查) · [结果总表](results/benchmark.csv) · [图表](results/figures/) · [视频](results/videos/) · [课堂汇报](EXPERIMENTS.md#课堂汇报)

[核心结论](#核心实验结论) · [快速上手与配置](#快速上手与配置) · [套件索引](#实验套件索引) · [目录与代码入口](#仓库结构与代码交接)

| 同组包装，从底往顶 | 原序回放 | 逆序回放 |
|---|---|---|
| P15　酸奶杯、纸盒、茶叶罐、茶叶罐 | [失败](results/videos/P15_drawn_fail.mp4) | [成功](results/videos/P15_reverse_pass.mp4) |
| P04　茶叶罐、调料罐、纸盒、调料罐 | [成功](results/videos/P04_drawn_pass.mp4) | [失败](results/videos/P04_reverse_fail.mp4) |
| P07　纸盒、纸盒、调料罐、调料罐 | [失败](results/videos/P07_drawn_fail.mp4) | [失败](results/videos/P07_reverse_fail.mp4) |

视频固定种子 793、正向持续推力，只展示单次作业。各顺序的完整结果见 [orders.csv](results/orders.csv) 和[倒塔复盘](EXPERIMENTS.md#c-撤手后为什么还会倒塔)。

## 核心实验结论

### 主线一 · 落点修正与接触控制

`fresh / disturbed` 在放置时施加持续或多次腕部推力，每种方法测 288 次。Δ 按原始次数计算，单位为百分点（pp）。四项物理指标取中位数，工时不含六周期验证。

| 方法 | 六周期成塔率 | Δ (pp) 与参照 | 脱指偏差 mm | 滑移 mm | 峰值冲击 N | 工时 s |
|---|---|---|---:|---:|---:|---:|
| 单次 SAC `single` | 44.4% (128/288) | 单次基线 | 4.656 | 1.079 | 6.574 | 27.50 |
| 单次加配准 `single_anchor` | 55.2% (159/288) | 较 `single` +10.8 | 2.989 | 1.240 | 6.681 | 27.50 |
| 闭环 SAC `m2` | 42.4% (122/288) | 闭环基线 | 5.030 | 1.348 | 7.125 | 27.50 |
| **主方案 · 闭环加两项修正 `m2_both`** | **57.3% (165/288)** | **较 `m2` +14.9** | 4.222 | 1.459 | 7.018 | 27.50 |
| 同预算单次加两项修正 **`matched_both`** | **58.3% (168/288)** | 较 `m2_both` +1.0 | 2.879 | 1.200 | 6.801 | 27.50 |

- **修正落点多成功 43 次。** 视觉配准抵消相机偏移，整塔对中把偏心落点向内拉。闭环成塔率提高 **14.9 pp**，脱指后滑移反而略增。
- **[对齐训练预算后](EXPERIMENTS.md#a-落点修正与决策频率)，单次与闭环只差 3 次，差值的置信区间跨零。** 物品顺序对稳定性影响很大。P15 的成塔率从原序的 0.0% (0/9) 升至逆序的 100.0% (9/9)。

### 主线二 · 视觉延迟与丢帧下的主动复查

`--suite vision` 每种方法每工况 96 次。`m2_active` 沿用 `m2_both` 的权重，观测过期或缺失时等待新帧，必要时侧移让出视野。Δ 为主动复查减常规观察。

| 工况 | 常规观察 `m2_both` | 主动复查 `m2_active` | Δ (pp) |
|---|---:|---:|---:|
| 基准 100 ms | 54.2% (52/96) | 54.2% (52/96) | 0.0 |
| 延迟 150 ms | 55.2% (53/96) | 57.3% (55/96) | +2.1 |
| **延迟 200 ms** | **0.0% (0/96)** | **59.4% (57/96)** | **+59.4** |
| 丢帧 1.5% | 37.5% (36/96) | 57.3% (55/96) | +19.8 |
| 丢帧 5% | 37.5% (36/96) | 54.2% (52/96) | +16.7 |
| 无相机偏移 | 57.3% (55/96) | 57.3% (55/96) | 0.0 |
| 固定偏移 ±12 mm | 26.0% (25/96) | 26.0% (25/96) | 0.0 |
| 多因素并发扰动 | 20.8% (20/96) | 45.8% (44/96) | +25.0 |
| **8 组总计** | **36.1% (277/768)** | **51.4% (395/768)** | **+15.4** |

**主动复查能缓解延迟和丢帧。** 固定标定偏移会在新帧中重复出现，多看一次没有改善。[复查机制与配对区间](EXPERIMENTS.md#b-视觉延迟与失测下的主动复查)

## 快速上手与配置

**只看结果**　[打开 results/](results/)，直接下载 CSV、PNG 和 MP4，无需安装环境。首次下载代码见[克隆与运行](EXPERIMENTS.md#1-分钟冒烟验活)。

**1 分钟冒烟检查**　在仓库根目录运行。需要 Linux x86-64、Python 3.11（含 `venv`）和支持 EGL 的驱动。`run.sh` 会创建 `.venv` 并安装[依赖](requirements.txt)，首次运行可能超过 1 分钟。

```bash
./run.sh --smoke
./run.sh --suite vision --smoke
.venv/bin/python -m unittest discover -s tests -q
```

**正式复现与权重复用**　模型随仓库提供。第一条命令从零训练，输出目录须为空或尚未创建。后两条复用同种子的基础权重，新策略仍需训练。

```bash
./run.sh --output runs/base
./run.sh --suite matched --weights runs/base
./run.sh --suite vision --weights runs/base
```

> **不要用 `--smoke` 权重汇报成绩。** 正式实验请核对输出目录的 `config.json`，确认 `smoke=false` 且种子齐全。

**[默认配置](config.json)与运行参数**　种子和并发数可用命令行覆盖，训练轮数在配置文件中改。SAC 在 CPU 更新，`--devices` 选择 EGL 渲染设备。

| 配置项 | 默认值 | 怎么改 |
|---|---|---|
| `seeds` | 419、793、1259 | `--seeds 419` 只跑一个种子 |
| `workers`、`--devices` | 4 个进程，设备自动选择 | `--workers 4 --devices 0 1` 分配渲染进程 |
| `single_waves` | 64 | 单次 SAC 训练轮数 |
| `feedback_waves` | 32 | 闭环和同预算单次 SAC 的训练轮数，每轮 `feedback_updates=384` 次更新 |
| `alignment_waves` | 16 | 学习落点及微调策略的训练轮数 |

未指定 `--output` 时写入 `runs/<suite>/<timestamp>/`。先看 `summary.csv`，再查逐次记录 `trials.csv`。目录还保存配置、训练所得 `*.npz` 权重和适用的 `paired.csv`，不会改写 `results/`。

## 实验套件索引

命令接在 `./run.sh` 后。`main` 是默认套件，`all` 只含原版实验。早期对照用 `test`，与主实验的 `fresh` 分开比较。

| 实验分类 | 套件命令 | CSV 方法代号 `method` | 关键结论 |
|---|---|---|---|
| 主消融 | `--suite main` | `single` `single_anchor` `m2` `m2_both` | 闭环加两项修正提高 14.9 pp。 |
| 主消融 | `--suite factorial` | `single` `single_anchor` `single_center` `single_both`<br>`m2` `m2_anchor` `m2_center` `m2_both` | 闭环只加配准提高 11.1 pp，只加对中提高 8.7 pp。 |
| 主消融 | `--suite matched` | `matched` `matched_both` `m2` `m2_both` | 同预算单次加两项修正后提高 13.2 pp。 |
| 负向探索 | `--suite ablation` | `single` `single_anchor` `m2` `m2_anchor` `m2_center` `m2_both` `m2_learned` | 学习落点为 50.7% (146/288)，低于解析对中。 |
| 负向探索 | `--suite stability` | `m2_both` `m2_active` `m2_balance` `m2_guard` `m2_residual` `m2_risk` | 复查加整塔规划 `m2_guard` 达 58.7% (169/288)，相对主方案的增益区间跨零。 |
| 机理与鲁棒性 | `--suite vision` | `m2_both` `m2_active` | 200 ms 延迟下，复查提高 59.4 pp。 |
| 机理与鲁棒性 | `--suite transport` | `single_both` `m2_both` `m2_balance` | 主方案通过撤手检查后，1.2 倍速下仅 31.0% (76/245) 成塔。 |
| 机理与鲁棒性 | `--suite height` | `coupled` `single_both` `m2_both` `m2_balance` | 增至 6 件，主方案降至 7.3% (7/96)。 |
| 机理与鲁棒性 | `--suite timing` | `m2_both` `m2_balance` | 主方案在 3.6 N 下为 58.2% (447/768)，未随推力增大单调下降。 |
| 机理与鲁棒性 | `--suite robustness` | `single` `single_anchor` `m2` `m2_both` | 视觉、运动、负载等同时变化，主方案降至 20.8% (20/96)。 |
| 早期对照 | `--suite contact` | `fixed_split` `coupled` | 柔顺与速度跟随比固定下降提高 3.1 pp。 |
| 早期对照 | `--suite mechanics` | `plain` `m1` `m2` `m3` `m4` `m1_frozen` `m2_frozen` | 继续添加物理特征，`m4` 降至 42.0% (121/288)。 |
| 早期对照 | `--suite review` | `single` `m2` | 旧测试集上单次比闭环高 7.6 pp，训练预算不同。 |
| 早期对照 | `--suite all` | 汇总 `ablation`、`robustness`、`contact`、`mechanics`、`review` 五组的 15 种方法 | 共 5,280 次评测，按测试集和工况分报。 |

[全部方法与代码](EXPERIMENTS.md#全方法代号与代码映射总表) · [控制公式](EXPERIMENTS.md#单次决策与闭环控制) · [完整消融](EXPERIMENTS.md#a-落点修正与决策频率) · [负向结果](EXPERIMENTS.md#次要探索与负向结果) · [补充数据读法](EXPERIMENTS.md#补充数据怎么筛选)

## 仓库结构与代码交接

```text
run.sh            创建环境、安装依赖、启动实验
main.py           解析参数、调度训练与评测
config.json       随机种子、并行度、训练预算
EXPERIMENTS.md    方法字典、详细结果和复现指南
AGENTS.md         观测边界与防泄漏要求
sim/              场景、视觉、控制、SAC 和独立评分
supplementary/    扩展工况、规则对照、运输和配对分析
results/          历史 CSV、figures/ 和 videos/
tests/            传感器、策略、回报和配对回归测试
assets/           Panda 模型、网格和许可证
```

**单件放置流程**　[vision.py](sim/vision.py) 估计运动和承托面 → [registration.py](sim/registration.py) 修正落点，整塔规划另用 [balance.py](sim/balance.py) → [single.py](sim/single.py) 单次决策或 [policy.py](sim/policy.py) 闭环调节 → [control.py](sim/control.py) 以 500 Hz 输出关节力矩。每件重复同一流程，料口清空、机械臂撤手后由 [scoring.py](sim/scoring.py) 独立验证六个周期。

### 常见交接开发入口

| 想改什么 | 先看哪些文件 | 重点检查 |
|---|---|---|
| 训练预算与并发 | [config.json](config.json)、[main.py](main.py)、[train.py](sim/train.py) | 保持对照组种子和预算一致 |
| 托盘、推力或相机工况 | [scenarios.py](sim/scenarios.py)、[conditions.py](supplementary/conditions.py)、[environment.py](sim/environment.py) | 区分训练随机化与测试档位 |
| 视觉估计与主动复查 | [vision.py](sim/vision.py)、[placement.py](sim/placement.py) | 只使用已送达的帧，处理过期和失测 |
| 配准、对中与抗倾覆落点 | [registration.py](sim/registration.py)、[balance.py](sim/balance.py) | 固定接触权重，分别测配准和对中 |
| SAC 动作、奖励与更新 | [single.py](sim/single.py)、[policy.py](sim/policy.py)、[sac.py](sim/sac.py) | 对齐动作范围，奖励只用可测信号 |
| 新增 `--suite` 对照 | [main.py](main.py)、[evaluate.py](sim/evaluate.py)、[rollout.py](sim/rollout.py) | 配齐方法、工况和参照组 |
| 评分与回归测试 | [scoring.py](sim/scoring.py)、[tests/](tests/) | 核对成败、有效测量数与配对键 |

**提交前**　跑单元测试。固定传感器记录，改变隐藏条件，确认动作和回报不变，详见[观测约束](AGENTS.md)。检查 `trials.csv` 是否包含预期方法、工况和种子。

### 来源

Panda 模型来自 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda)（[Apache 2.0](assets/franka_emika_panda/LICENSE)）。算法参考 [Haarnoja 等，Soft Actor-Critic，2018](https://proceedings.mlr.press/v80/haarnoja18b.html)。
