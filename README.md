# SteadyPlace · 变速输送托盘上的在线视觉叠放

在 MuJoCo 闭环物理仿真中，7 自由度 Panda 机械臂从单件盲出料口逐件取出 **4 件异形日常包装**（纸盒、茶叶罐、椭圆皂盒、窄盖调料罐、倒圆台酸奶杯），在线叠放到沿导轨往复变速运动的托盘上（位移 `±105 mm`，标称周期 `1.75 s`）。

控制器**严格只使用真实工位可测信号**：带传输延迟（`100~200 ms`）、抖动和安装偏移的 **`10 Hz` 固定单目 RGB 图像**，以及 **`500 Hz` 关节编码器**（配合无环境的单臂标称动力学模型），**不读取任何仿真真值、层号、物体 ID 或托盘运动周期**。刚脱指时看似平稳的包装塔，极易在托盘随后的换向加减速中倾覆——**机械臂撤手归位后，整塔必须独立稳定经受连续 6 个往复周期，才算成功。**

---

## 文档导航（按交接需求直达）

| 如果你想…… | 请直接阅读 | 核心内容包含 |
|---|---|---|
| **5 分钟摸清项目全局与跑通代码** | **`README.md`（当前页）** | 任务定义、核心控制流程、两大主实验图表结论、3 步复现与目录结构 |
| **搞懂算法原理、数学公式与代码调用链** | **[`docs/METHODS.md`](docs/METHODS.md)** | 5 类包装物理参数、传感器硬隔离 `Port`、单件 11 段状态机、视觉外推/主动复查/配准对中/先验引导 SAC/500 Hz 计算力矩完整公式 |
| **查清每次实验改了什么、结果变化多少** | **[`EXPERIMENTS.md`](EXPERIMENTS.md)** | **七阶段实验演进全脉络**（每次改动动机、定量指标、95% 置信区间、保留或淘汰原因）、24 种方法字典与 14 个实验套件复现手册 |
| **做课程汇报 PPT 或推进下一步改进** | **[`docs/HANDOFF_AND_PPT.md`](docs/HANDOFF_AND_PPT.md)** | **9 页答辩 PPT 逐页版式与素材映射**、评委高频追问 Top 6 Q&A、基于瓶颈的 **5 大下一步改进方向**及代码二次开发实战示例 |
| **免装环境直接下载数据、高清图与视频** | **[`results/README.md`](results/README.md)** | 6 份静态 CSV 逐列字段字典、Python 筛选脚本、6 张高清实验图画廊与 6 段正反序仿真对比视频索引 |
| **修改特征或奖励前核对合规红线** | **[`AGENTS.md`](AGENTS.md)** | 机器人观测因果边界与防仿真真值泄漏硬性规范 |

---

## 核心方法端到端流程

每件包装从取料到放稳重复执行**完全相同的闭环策略**（不按高度反推层号分派控制器），详细数学推导见 **[`docs/METHODS.md`](docs/METHODS.md)**：

```mermaid
flowchart LR
    A["1. 单目视觉与运动外推<br/>(sim/vision.py)<br/>10Hz RGB ArUco 亚像素交点<br/>4步自回归岭回归预测托盘 y, v, a"] --> B["2. 因果主动视觉复查<br/>(sim/placement.py)<br/>观察位缺帧补等 ≤3×0.1s<br/>上方观测超 0.4s 侧移 65mm 重看"]
    B --> C["3. 几何落点修正<br/>(sim/registration.py)<br/>anchor: 空料口抵消相机偏移<br/>center: 偏心落点内拉 35% (≤2.55mm)"]
    C --> D["4. 先验引导 SAC 接触控制<br/>(sim/single.py, sim/policy.py)<br/>single/matched: 下降前 1 次 3 维参数<br/>m2: 结合动力学残差 20Hz 调 6 维阻抗"]
    D --> E["5. 500Hz 计算力矩与六周期验证<br/>(sim/control.py, sim/scoring.py)<br/>裸臂标称动力学 + 托盘前馈输出力矩<br/>清空归位后独立验证连续 6 个周期"]
```

1. **单目感知与无先验托盘运动预测（[`sim/vision.py`](sim/vision.py), [`sim/contours.py`](sim/contours.py)）**：通过四边黑白阶跃直线拟合求交精化被动标记角点；不预设 `1.75 s` 周期或正弦波形，由已送达帧位移增量的 4 步滑动窗口岭回归外推未来节点并拟合四次多项式，运动观测断档超 `0.40 s` 立即安全停机。
2. **因果触发的主动视觉复查 `m2_active`（[`sim/placement.py`](sim/placement.py)）**：无需重训权重。观察位未确认料口或承托面时最多原地补等 `3 × 0.10 s`；夹物跟随至托盘上方后若承托面观测因手臂遮挡或高延迟过期（`> 0.40 s`），保持托盘同步跟随向远离相机侧平移 `65 mm` 让出视野刷新观测。
3. **两步零训练落点几何修正 `anchor + center`（[`sim/registration.py`](sim/registration.py)）**：
   - **料口视觉配准 (`anchor`)**：用已知世界坐标的空料口底标在线估计相机沿轨安装偏移并扣除；**当抬升段已直接看清手内抓取偏差时自动跳过**，防止同一偏移相机系下双重校正。
   - **解析整塔对中 (`center`)**：扣除测量散度死区后，按最小化 $0.65 u^2 + 0.35(d+u)^2$ 将偏心承托面落点向托盘中心温和拉回 `35%`（最大 `±2.55 mm`），阻断多层同向偏心累积。
4. **分层接触控制：先验引导 SAC 与 `500 Hz` 任务空间计算力矩（[`sim/single.py`](sim/single.py), [`sim/policy.py`](sim/policy.py), [`sim/control.py`](sim/control.py)）**：所有 SAC 均在解析先验附近学习压缩高斯残差，训练奖励完全由开爪后已送达图像计算。单次策略（`single` / `matched`）每件选一次末段下降时长、开爪沿轨速度微调与张爪时长；闭环策略（`m2`）额外引入无力传感器的**标称动力学速度预测残差 `Innovation`** 感知腕部外力与冲击，每 `50 ms`（`20 Hz`）调节沿轨/竖直阻抗频率、阻尼比、动态偏置与开爪速率。

---

## 核心实验结论与演进脉络

项目历经 **早期手工规则 → 闭环接触特征消融 → 落点几何修正 → 训练预算对齐 → 上层规划/RL 负向探索 → 视觉主动复查 → 撤手后倒塔机理拆解** 共七个阶段（完整迭代记录见 **[`EXPERIMENTS.md` §2](EXPERIMENTS.md#2-七阶段实验演进脉络每次改了什么结果是什么)**）。

### 主线一 · 落点几何修正与接触决策频率（`fresh / disturbed`，每种方法 288 单）

在 16 组训练未见的包装组合 × 正反 2 种顺序 × 3 种腕部推力扰动 × 3 个随机种子（共 `288` 单/方法）上的核心结果（`Δ` 为百分点 `pp`，物理指标取中位数，工时不含六周期验证）：

![单次与闭环 SAC 的配准与对中八组因子消融](results/figures/factorial.png)

| 方法与演进关系 | 六周期成塔率 | 相对增益 Δ (pp) 与 95% CI | 脱指偏差 `off_mm` | 滑移 `slip_mm` | 峰值冲击 `peak_n` | 工时 `work_s` |
|---|---|---|---:|---:|---:|---:|
| 单次接触 SAC 基线 `single` | `44.4%` (128/288) | 单次基线 | `4.656` | `1.079` | `6.574 N` | `27.50 s` |
| 单次 + 料口配准 `single_anchor` | `55.2%` (159/288) | 较 `single` **`+10.76`** | `2.989` | `1.240` | `6.681 N` | `27.50 s` |
| 单次 + 配准与对中 `single_both` | `56.3%` (162/288) | 较 `single` **`+11.81`** | `3.148` | `1.260` | `6.820 N` | `27.50 s` |
| 20 Hz 闭环 SAC 基线 `m2` | `42.4%` (122/288) | 闭环基线 | `5.030` | `1.348` | `7.125 N` | `27.50 s` |
| **默认主方案 · 闭环 + 配准与对中 `m2_both`** | **`57.3%` (165/288)** | 较 `m2` **`+14.93`** `[+7.63, +24.31]` | `4.222` | `1.459` | `7.018 N` | `27.50 s` |
| **同训练预算单次 + 配准与对中 `matched_both`** | **`58.3%` (168/288)** | 较 `m2_both` `+1.04` `[-3.82, +6.25]` | **`2.879`** | `1.200` | `6.801 N` | `27.50 s` |

- **先把落点放准是一阶关键**：零重训加上 `anchor + center` 让 `m2` 多成功 **43 单（`+14.93 pp`）**。有趣的是，向内对中让脱指后 `0.2 s` 局部滑移微增了 `0.111 mm`，却因拉回了整塔联合重心而大幅减少运输期倾覆。
- **对齐预算后单次与闭环难分伯仲**：当单次策略 `matched` 使用与 `m2` 完全一致的 256 个随机受扰场景和 `12,288` 次梯度更新后，`matched_both` 与 `m2_both` 仅差 3 单（95% 置信区间跨零）。
- **负向探索同样有明确结论**：继续把上层解析对中替换为端到端 RL 学落点（`m2_learned 50.7%`, `-6.60 pp`）、多界面准静态规划（`m2_balance 57.6%`, `+0.35 pp`）或 `±1 mm` 残差微调（`m2_residual 57.6%`、`m2_risk 56.3%`）均未显著超越简洁的解析对中，详见 [`EXPERIMENTS.md` 阶段五](EXPERIMENTS.md#阶段五负向与次要探索学习落点整塔准静态规划与风险敏感微调-fresh--disturbed)。

### 主线二 · 视觉延迟、丢帧与标定偏移下的主动复查（`--suite vision`，每工况 96 单）

`m2_active` 与 `m2_both` 共用同一套 `m2` 权重，在 8 档受控视觉与分布外扰动下逐单配对评测：

![视觉延迟、丢帧与标定偏移下的主动复查对比](results/figures/vision.png)

| 测试工况 `condition` | 常规观察 `m2_both` | 主动复查 `m2_active` | 增益 Δ (pp) 与 95% CI | 机理总结 |
|---|---:|---:|---|---|
| 基准 `100 ms` (`quiet`) / 无偏移 (`bias_0`) | `54.2%` / `57.3%` | `54.2%` / `57.3%` | `0.00` `[0.00, 0.00]` | 观测本就及时，不触发冗余动作 |
| 延迟 `150 ms` (`delay_150`) | `55.2%` (53/96) | `57.3%` (55/96) | `+2.08` `[0.00, +5.21]` | 少量临界过期帧被补看救回 |
| **延迟 `200 ms` (`delay_200`)** | **`0.0%` (0/96)** | **`59.4%` (57/96)** | **`+59.38`** `[+44.79, +72.92]` | **消除 `0.40 s` 过期引发的 `100%` 提前盲停** |
| **随机丢帧 `1.5%` / `5.0%`** | `37.5%` / `37.5%` | **`57.3%` / `54.2%`** | **`+19.79` / `+16.67`** | 短暂等待下一有效帧补齐缺失观测 |
| 固定大偏移 `±12 mm` (`bias_12`) | `26.0%` (25/96) | `26.0%` (25/96) | `0.00` `[0.00, 0.00]` | **能力边界**：超 `±10 mm` 配准门限的系统偏移重看亦不变 |
| **多因素并发扰动 (`shift`)** | `20.8%` (20/96) | **`45.8%` (44/96)** | **`+25.00`** `[+9.38, +42.71]` | 视觉+变速+低摩擦+负载+推力并发下成塔率翻倍 |
| **8 组工况总计（768 单）** | `36.1%` (277/768) | **`51.4%` (395/768)** | **`+15.36`** | 在常规受扰主任务上联用规划 `m2_guard` 达 `58.7%` |

### 主线三 · 撤手后为什么还会倒塔？（正反序回放与运输动力学）

主方案 `m2_both` 在 288 单中有 **`85.1%`（245 单）成功完成 4 件放置并通过撤手支撑检查**，但仍有 **`27.8%`（80 单）倒在随后的归位或六周期运输中**（`1.2x` 提速更会使撤手合格组成塔率从 `67.3%` 骤降至 `31.0%`，损失 89 单）。同一组包装仅反转来料叠放顺序，就能在 `37.8%` 的非对称配对上逆转成败（完整 16 组数据见 [`results/orders.csv`](results/orders.csv) 与 [`EXPERIMENTS.md` 阶段七](EXPERIMENTS.md#阶段七撤手后倒塔机理拆解与能力边界扫描-main--transport--height--timing)）：

| 包装组合（按原序从底往顶） | 原序成塔率与视频（`seed=793`） | 逆序成塔率与视频（`seed=793`） | 力学原因 |
|---|---|---|---|
| **P15**　酸奶杯 > 纸盒 > 茶叶罐 > 茶叶罐 | `0.0%` (0/9) · [原序失败 MP4](results/videos/P15_drawn_fail.mp4) | **`100.0%` (9/9)** · [逆序成功 MP4](results/videos/P15_reverse_pass.mp4) | 窄底倒圆台酸奶杯（底半径 `21 mm`）垫底必倒；宽底茶叶罐垫底全胜 |
| **P04**　茶叶罐 > 调料罐 > 纸盒 > 调料罐 | **`77.8%` (7/9)** · [原序成功 MP4](results/videos/P04_drawn_pass.mp4) | `0.0%` (0/9) · [逆序失败 MP4](results/videos/P04_reverse_fail.mp4) | 逆序把高且窄顶盖（半径 `24.5 mm`）的调料罐压在首层托三件必倒 |
| **P07**　纸盒 > 纸盒 > 调料罐 > 调料罐 | `0.0%` (0/9) · [原序失败 MP4](results/videos/P07_drawn_fail.mp4) | `33.3%` (3/9) · [逆序回放 MP4](results/videos/P07_reverse_fail.mp4) | 轻窄纸盒（`55 g`，沿轨半宽 `22 mm`）垫底托两只 `125 g` 高罐头重脚轻 |

---

## 快速上手与配置

### 1. 免环境直接看数据与做 PPT
无需安装仿真器，直接浏览 **[`results/`](results/README.md)** 下载全部 CSV 数据表、6 张高清 PNG 图表和 6 段 MP4 视频，配合 **[`docs/HANDOFF_AND_PPT.md`](docs/HANDOFF_AND_PPT.md)** 即可完成汇报材料。

### 2. 一分钟冒烟验活与单元测试
需 **Linux x86-64、Python 3.11（含 `venv`）与支持 EGL 的图形驱动**。[`run.sh`](run.sh) 会自动创建 `.venv` 并安装 [`requirements.txt`](requirements.txt) 中的 4 项锁定依赖（CPU 版 PyTorch、MuJoCo 3.3.7、OpenCV、NumPy），首次建环境约需 1~2 分钟：

```bash
./run.sh --smoke
./run.sh --suite vision --smoke
.venv/bin/python -m unittest discover -s tests -q
```

### 3. 正式从零训练与基础权重复用
正式评测包含 3 个随机种子 `[419, 793, 1259]`。推荐先训练一次主实验存入新目录 `runs/base`，随后用 `--weights runs/base` 复用同种子的 `single` 与 `m2` 权重运行其余对照套件：

```bash
./run.sh --output runs/base --workers 4 --devices 0
./run.sh --suite factorial --weights runs/base
./run.sh --suite matched   --weights runs/base
./run.sh --suite vision    --weights runs/base
./run.sh --suite transport --weights runs/base
```

> **重要提醒**：`--smoke` 仅用于流程验活，**切勿使用冒烟目录或冒烟权重汇报实验成绩**。正式结果输出在 `runs/` 下（含 `summary.csv`、`trials.csv`、`paired.csv` 及 `*.npz` 权重），不会改写仓库内置的 `results/`。默认超参数见 [`config.json`](config.json)（`single_waves=64`, `feedback_waves=32`, `feedback_updates=384`, `alignment_waves=16`）。

### 4. 全部 14 个实验套件（`--suite`）速查

| 类别 | 命令参数（接在 `./run.sh` 后） | 核心评测对象与用途 |
|---|---|---|
| **主线消融** | `--suite main` *(默认)* / `--suite factorial` / `--suite matched` | 核心四组对比 / 2×4 配准与对中全因子消融 / 12,288 步同训练预算单次 vs 闭环 |
| **视觉与边界** | `--suite vision` / `--suite robustness` / `--suite transport` / `--suite height` / `--suite timing` | 8 档视觉退化主动复查 / 分布外综合扰动 / 4 种归位运输速度分叉 / 2~6 层高度 / 24 组推力时机 |
| **上层探索** | `--suite ablation` / `--suite stability` | 端到端学习落点 `m2_learned` / 准静态整塔规划 `m2_balance`、`m2_guard` 与 `±1 mm` 残差 `m2_residual`、`m2_risk` |
| **早期基线** | `--suite contact` / `--suite mechanics` / `--suite review` / `--suite all` | 旧 `test` 集上的手工规则 `fixed_split`/`coupled`、`plain`~`m4` 物理特征与冻结消融、成败反转诊断及原版 5,280 单合集 |

*(每个套件对应的精确方法代号、样本分母与输出 CSV 对照表见 **[`EXPERIMENTS.md` §4](EXPERIMENTS.md#14-个实验套件--suite与结果资产对照总表)**。)*

---

## 仓库结构与代码交接

```text
SteadyPlace/
├── README.md                 # 项目门户：全局概览、核心流程图、主要结论与快速复现
├── EXPERIMENTS.md            # 实验演进手册：七阶段迭代改动与结果、24 方法字典、完整复现说明
├── AGENTS.md                 # 传感器因果边界与防仿真真值泄漏硬性规范
├── docs/
│   ├── METHODS.md            # 核心方法详解：工位建模、11 段状态机、感知/复查/配准/SAC/力矩控制公式
│   └── HANDOFF_AND_PPT.md    # 交接与汇报指南：9 页 PPT 大纲与答辩 Q&A、5 大改进路线、二次开发实战
├── results/                  # 免环境静态实验资产（详见 results/README.md 数据字典）
│   ├── *.csv                 # benchmark / paired / orders / transport_summary / causes / instability
│   ├── figures/              # 6 张高清中文实验图（factorial / vision / withdrawal / orders / height / timing）
│   └── videos/               # 6 段同种子正反序仿真对比视频（P15 / P04 / P07）
├── main.py                   # 统一 CLI 入口：参数校验、多进程 EGL 渲染池、训练与配对评测调度
├── run.sh                    # 一键环境构建（Python 3.11 .venv）与实验启动脚本
├── config.json               # 随机种子 [419, 793, 1259]、并行进程数与各阶段训练轮数配置
├── requirements.txt          # 4 项精确锁定依赖（mujoco, numpy, opencv-python-headless, torch）
├── sim/                      # 核心仿真、感知、规划、强化学习与独立物理评分模块
│   ├── model.py              # Panda 装配、输送托盘驱动与 5 类异形包装几何建模 (CATALOG)
│   ├── scene.xml             # MuJoCo 基础工位场景、光照与相机定义
│   ├── calibration.py        # 相机内外参、4 类被动 ArUco 标签尺寸与工位标定常量
│   ├── camera.py             # 场景与印刷标签的离屏 RGB 光栅化渲染器
│   ├── environment.py        # 物理工位 PackageCell、相机延迟/丢帧队列与硬件隔离接口 Port
│   ├── vision.py             # 亚像素边缘求交、PnP 解算、自回归托盘运动预测与承托面融合
│   ├── contours.py           # 顶面色彩阶跃与料口 CIE Lab 底面接触轮廓区间提取
│   ├── placement.py          # 单件抓取-跟随-放置 11 段状态机与因果主动视觉复查 (m2_active)
│   ├── registration.py       # 料口视觉配准 (anchor)、解析整塔对中 (center) 与上层落点引导包装器
│   ├── balance.py            # 历史界面记忆与多接触面准静态 CoP 抗倾覆裕度规划 (m2_balance)
│   ├── control.py            # 500 Hz 裸臂标称动力学计算力矩 (EncoderArm) 与速度预测残差 (Innovation)
│   ├── single.py             # 单次接触决策策略 (single / matched) 与纯图像可回放奖励
│   ├── policy.py             # 20 Hz 闭环阻抗策略 (plain / m1~m4)、Servo 平滑器与多步奖励
│   ├── sac.py                # 带解析动作先验的 CPU SAC 学习器、Expectile 损失与 NumPy 推理快照
│   ├── scenarios.py          # 训练/测试包装组合严格互斥划分、随机扰动生成与 test/fresh 日程
│   ├── rollout.py            # 植物端扰动注入 (Station)、单单执行与传感器动作确定性回放校验
│   ├── scoring.py            # 独立物理真值监测、撤手承托检查与连续 6 周期稳定性验证
│   ├── train.py              # 多进程采样调度、基础权重复用与多策略训练循环
│   └── evaluate.py           # 14 个实验套件定义、作业去重分发、中位数汇总与配对 Bootstrap
├── supplementary/            # 扩展工况、早期规则对照、短期预测器与事后统计模块
│   ├── conditions.py         # 视觉单因素退化 (vision)、叠放件数 (height) 与推力时机 (timing) 工况构造
│   ├── contact.py            # 早期无学习规则控制器 fixed_split 与 coupled
│   ├── forecast.py           # M4 使用的预热自监督 50 ms 惯性残差预测器
│   ├── transport.py          # 归位终态 MjData 克隆与 0.8x / 1.0x / 1.2x / 非周期变速轨迹分叉
│   ├── effects.py            # 按包装组合聚类的 10,000 次 Bootstrap 配对差值与置信区间计算
│   └── review.py             # 16 组正反序配对统计、准静态临界加速度快照与成败反转表
├── tests/                    # 9 个测试模块共 44 项单元测试（防真值泄漏、传感器因果回放、统计配对）
└── assets/                   # Franka Emika Panda 模型、网格与许可证
```

---

### 来源

Panda 机械臂模型来自 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda)（[Apache 2.0 许可证](assets/franka_emika_panda/LICENSE)）。强化学习基础算法参考 [Haarnoja 等，Soft Actor-Critic，ICML 2018](https://proceedings.mlr.press/v80/haarnoja18b.html)。
