# SteadyPlace 实验指南

## 一分钟全局看板

在 MuJoCo 仿真中，Panda 机械臂在往复运动的托盘上连续叠放 4 件异形包装，托盘位移范围为 ±105 mm，周期 1.75 s。
固定单目相机以 10 Hz 采样，图像有延迟，安装偏移又会让落点持续偏向一侧。
即使物品刚脱指时几乎没滑动，整塔也可能在托盘加减速时倾覆，因此撤手后还要连续验证 6 个运输周期。

| 实验主线 | 评测工况 (split / condition) | 基线 → 主推方法 | 成塔率 % (成功数/总数) | 相对增益 Δ 与关键副现象 | 一句话核心结论 | 对应图表与复现命令 |
|---|---|---|---|---|---|---|
| **一 · 放在哪里** | `fresh / disturbed` | 闭环 `m2` → 配准与对中 `m2_both` | 42.4% (122/288) → **57.3% (165/288)** | **+14.93 个百分点**，滑移 1.348 → 1.459 mm | 主要收益来自配准和对中，多成功 43 单，短时滑移反而增大。 | [落点消融](results/figures/factorial.png) · `./run.sh --suite factorial` |
| 一 · 同预算对照 | `fresh / disturbed` | 闭环 `m2_both` → 单次 `matched_both` | 57.3% (165/288) → 58.3% (168/288) | +1.04 个百分点，95% 区间 [−3.82, 6.25] | 单次决策多成功 3 单，尚不能确定谁更优。 | [配对表](results/paired.csv) · `./run.sh --suite matched` |
| **二 · 何时重看** | `vision / delay_200` | 常规观察 `m2_both` → 主动复查 `m2_active` | 0.0% (0/96) → **59.4% (57/96)** | **+59.38 个百分点**，工时 11.10 → 28.32 s | 200 ms 延迟下原方案提前停止，补看让机械臂有机会完成放置。 | [视觉对照](results/figures/vision.png) · `./run.sh --suite vision` |

[方法速查](#方法速查) · [主要实验](#主要实验结果) · [次要与负向结果](#次要探索与负向结果) · [复现命令](#从零复现) · [课堂汇报](#课堂汇报) · [配置](README.md#快速上手与配置) · [代码入口](README.md#仓库结构与代码交接)

**工位边界**　固定单目相机拍摄带标记的工位和包装，分辨率为 960 × 600。主工况延迟 100 ms，沿轨偏移在 ±8 mm 内。只用已送达的图像和曝光时间估计托盘运动、承托面和抓取偏差，超过 0.4 s 没有有效运动观测时停止跟踪。关节编码器、时钟和已发指令以 500 Hz 同步，由标称模型计算末端运动。每件调用同一策略，层号、库存、物体身份和仿真真值均不进入决策或回报。[观测约束](AGENTS.md) · [视觉估计](sim/vision.py)

## 方法速查

### 单次决策与闭环控制

两者都用软演员评论家算法（Soft Actor-Critic，SAC）。单次策略只选一次接触参数，底层仍持续跟踪托盘。闭环策略在放置过程中反复修改参数。两者共用 [500 Hz 力矩控制器](sim/control.py)。

| 比较项 | `single` 单次 SAC | `m2` 闭环 SAC |
|---|---|---|
| 何时决策 | 每件进入下降段时一次 | 接近、下降、停留和开爪期间每 50 ms 一次 |
| 输入 | 10 维。托盘运动估计、相对速度、承托面漂移、物高、抓取偏差与观测时效等 | 32 维。位置、速度、间隙、指令与动作进度，另加相对速度、振动能量和模型预测误差。未启用的特征槽置零 |
| 输出 | 3 维。最后 8 mm 的下降时长、开爪时的沿轨速度微调、张开时长 | 6 维。沿轨与竖直响应频率、阻尼比、沿轨偏移、末段下降时长、开爪速率 |
| 奖励 | 图像中放置后的增高、偏差和漂移，另计速度差、用时和中止 | 每步检查跟踪偏差与速度突变，每件检查视觉落点，料口清空后复查塔顶 |
| 每种子训练预算 | 64 轮 × 12 单，无额外腕部推力 | 32 轮 × 8 单，随机工况，12,288 次梯度更新 |

以沿轨或竖直方向为例，设位置误差 $e=x_d-x$。控制器先计算期望加速度，再用雅可比和标称动力学模型求关节力矩。

$$
a_{\mathrm{cmd}}=\ddot x_d+2\zeta\omega\dot e+\omega^2 e
$$

$\omega$ 决定回正速度，$\zeta$ 调节阻尼。M2 还用已发力矩预测下一步关节速度，将预测与编码器读数之差投影到沿轨和竖直方向，作为反馈。[控制实现](sim/control.py) · [训练流程](sim/train.py) · [SAC 更新](sim/sac.py)

### 全方法代号与代码映射总表

**看后缀即可判断改动。** `anchor` 用固定料口标记估计相机偏移，手中物品的偏差已直接可见时跳过，避免重复校正。`center` 把承托面偏出噪声带的部分向托盘中心拉回 35%，最多修正 2.55 mm。`both` 同时启用两者。

**四类角色**　主实验核心、公平预算对照、次要探索与负向记录、早期规则与动力学特征演进。下表“额外训练”以已有基础权重为前提。`m2` 同时是主实验的闭环基线和早期特征演进中的第二步，表中只列一次。

| CSV 代号 | 直白中文名 | 角色标签 | 基于谁改动，具体做什么 | 是否需额外训练 | 源码位置 |
|---|---|---|---|---|---|
| `single` | 单次接触决策 | **主实验核心** | 依据相对速度给出初始建议，再由策略为本次下降和开爪选一组参数。 | 训练基础策略 | [sim/single.py](sim/single.py) |
| `single_anchor` | 单次加配准 | **主实验核心** | 在 `single` 的落点上扣除有效的相机偏移。 | 否 | [sim/registration.py](sim/registration.py) |
| `single_center` | 单次加对中 | **主实验核心** | 在 `single` 上向内修正偏心落点，保留原相机估计。 | 否 | [sim/registration.py](sim/registration.py) |
| `single_both` | 单次加两项修正 | **主实验核心** | 在 `single` 上同时做配准和对中，接触参数仍只选一次。 | 否 | [sim/registration.py](sim/registration.py) |
| `m2` | 闭环接触决策 | **主实验核心** | 在 `m1` 的速度和能量反馈上加入模型预测误差，持续调节接触动作。 | 训练基础策略 | [sim/policy.py](sim/policy.py) |
| `m2_anchor` | 闭环加配准 | **主实验核心** | 给 `m2` 校正相机偏移，检查定位误差能解释多少失败。 | 否 | [sim/registration.py](sim/registration.py) |
| `m2_center` | 闭环加对中 | **主实验核心** | 给 `m2` 增加向内修正，检查偏心累积的影响。 | 否 | [sim/registration.py](sim/registration.py) |
| **`m2_both`** | 配准后整塔对中 | **主实验核心** | 给 `m2` 同时加入两项修正。用作常规受扰任务的主方案。 | 否 | [sim/registration.py](sim/registration.py) |
| **`m2_active`** | 失测时主动复查 | **主实验核心** | 在 `m2_both` 上增加等待和侧移，让相机重新看见料口或承托面。 | 否 | [sim/placement.py](sim/placement.py) |
| `matched` | 同预算单次决策 | **公平预算对照** | 保留 `single` 的输入、动作和回报，改用 `m2` 的 256 个随机训练工况和 12,288 次更新。 | 是，重训单次策略 | [sim/train.py](sim/train.py) |
| `matched_both` | 同预算单次加两项修正 | **公平预算对照** | 给 `matched` 加上与 `m2_both` 相同的配准和对中。 | 否，复用 `matched` | [sim/train.py](sim/train.py) · [sim/registration.py](sim/registration.py) |
| `m2_learned` | 学习落点偏移 | **负向记录** | 保留 `m2_anchor` 的配准，以解析对中为起点，用视觉特征为每件物品选一个偏移量。 | 是，训练落点策略 | [sim/registration.py](sim/registration.py) |
| `m2_balance` | 按整塔支撑选点 | **次要探索** | 将 `m2_both` 的局部对中扩展到多个接触面，优先保护最窄的支撑余量。 | 否 | [sim/balance.py](sim/balance.py) |
| `m2_guard` | 主动复查加整塔规划 | **次要探索** | 将 `m2_active` 的补看与 `m2_balance` 的选点结合。 | 否 | [sim/registration.py](sim/registration.py) |
| `m2_residual` | 在规划落点上微调 | **次要探索** | 在 `m2_balance` 选点后，根据剩余支撑空间和观测可信度再调最多 ±1 mm。 | 是，训练微调策略 | [sim/registration.py](sim/registration.py) |
| `m2_risk` | 保守估计动作收益 | **负向记录** | 沿用 `m2_residual` 的动作范围，价值网络高估收益时的损失权重为低估时的 3 倍。 | 是，重训微调策略 | [sim/sac.py](sim/sac.py) |
| `fixed_split` | 固定两段下降 | **早期规则** | 按固定时长接近，再走完最后 8 mm 后开爪。 | 否，规则 | [supplementary/contact.py](supplementary/contact.py) |
| `coupled` | 柔顺下降与速度跟随 | **早期规则** | 相比 `fixed_split`，接近时降低竖直刚度，按相对速度修正跟随，逐渐卸载和开爪。 | 否，规则 | [supplementary/contact.py](supplementary/contact.py) |
| `plain` | 基础闭环 | **早期特征** | 与 `m2` 输出相同，关闭额外物理特征，保留基础视觉和运动反馈。 | 是，单独训练 | [sim/policy.py](sim/policy.py) |
| `m1` | 加入速度与振动能量 | **早期特征** | 在 `plain` 上增加沿轨相对速度及沿轨、竖直两个方向的振动能量。 | 是，单独训练 | [sim/policy.py](sim/policy.py) |
| `m3` | 加入局部支撑裕度 | **早期特征** | 在 `m2` 上输入当前接触面左右还剩多少支撑空间，以及估计是否可用。 | 是，单独训练 | [sim/policy.py](sim/policy.py) |
| `m4` | 加入短期运动预测 | **早期特征** | 在 `m3` 上加入未来 50 ms 的位置预测残差。预测器用预热记录拟合后冻结。 | 是，训练策略和预测器 | [supplementary/forecast.py](supplementary/forecast.py) |
| `m1_frozen` | 固定 M1 后续动作 | **早期特征** | 接近开始 0.15 s 后保持 `m1` 最后一次动作，底层继续跟踪托盘。 | 否，复用 `m1` | [sim/policy.py](sim/policy.py) |
| `m2_frozen` | 固定 M2 后续动作 | **早期特征** | 对 `m2` 做同样的动作冻结，检验接触期间持续更新的作用。 | 否，复用 `m2` | [sim/policy.py](sim/policy.py) |

## 主要实验结果

### 结果怎么读

**每单只计一次成败。** 四件都要抓起、抬升超过 65 mm、撤手时有承托，并由视觉确认料口已空。随后 6 个周期内层间顺序保持有效，机械臂不再碰塔，每周期至少 99% 的采样点保持完整承托链。中途停机也计入分母。[评分代码](sim/scoring.py)

**表中 Δ 一律为百分点。** 成塔率按原始次数四舍五入到一位小数。Δ 用未舍入的比例计算，保留两位。95% 置信区间来自 [配对表](results/paired.csv)，按包装组合整组重采样 10,000 次。没有记录区间的比较只报点估计。

### A 落点修正与决策频率

**`fresh / disturbed` · 每种方法 288 单。** 16 组包装 × 2 种顺序 × 3 种推力 × 3 个种子。每件下降时，腕部会受到正向或反向 2.4 N 持续推力，或三次变向脉冲。[八组消融图](results/figures/factorial.png) · `./run.sh --suite factorial` · `./run.sh --suite matched`

每行使用同一套接触权重。**Δ 相对本行无修正方案**，未测的组合不填零。

| 接触策略 | 无修正 | 仅配准 `anchor` | 仅对中 `center` | 同时启用 `both` |
|---|---|---|---|---|
| 单次 `single` | 44.4% (128/288) | 55.2% (159/288) · +10.76 | 51.0% (147/288) · +6.60 | 56.3% (162/288) · +11.81 |
| 闭环 `m2` | 42.4% (122/288) | 53.5% (154/288) · +11.11 | 51.0% (147/288) · +8.68 | **57.3% (165/288) · +14.93** |
| 同预算单次 `matched` | 45.1% (130/288) | 未测 | 未测 | **58.3% (168/288) · +13.19** |

| 要检验的问题 | 配对差值方向 | Δ | 95% 置信区间 |
|---|---|---:|---:|
| 闭环加两项修正，收益多大？ | `m2_both` − `m2` | **+14.93** | [7.63, 24.31] |
| 已有配准，再加对中呢？ | `m2_both` − `m2_anchor` | +3.82 | [−0.35, 7.99] |
| 已有对中，再加配准呢？ | `m2_both` − `m2_center` | +6.25 | [−0.35, 14.58] |
| 原预算、都有修正，闭环比单次如何？ | `m2_both` − `single_both` | +1.04 | [−3.82, 5.56] |
| 同预算、无修正，单次比闭环如何？ | `matched` − `m2` | +2.78 | [−4.17, 9.72] |
| 同预算、都有修正，单次比闭环如何？ | `matched_both` − `m2_both` | **+1.04** | [−3.82, 6.25] |

- **先把落点放准。** 相对原始 M2，仅配准多成功 32 单，仅对中多成功 25 单，两项合用多成功 43 单。两项收益有重叠，不能相加。已启用一项时，另一项的增量区间均跨零。
- **相同训练预算下，单次决策与闭环表现接近。** 两者都用 256 个随机工况、12,288 次更新。修正后单次多成功 3 单，区间跨零。当前证据优先支持改善落点几何误差。两者的回报、决策频率和采样条数仍不同，无法单独归因于频率。

### B 视觉延迟与失测下的主动复查

**`vision` · 每种方法每档 96 单。** `m2_active` 与 `m2_both` 共用 M2 权重和相机。以无推力的 `quiet` 为基准，每次只改变一个相机条件，最后用 `shift` 检查多因素变化。[视觉对照图](results/figures/vision.png) · `./run.sh --suite vision`

[复查逻辑](sim/placement.py) 只由已送达的观测触发。**料口或承托面看不清**，每次等 0.10 s，最多再看 3 帧。**运送后承托面观测过期**，机械臂在安全高度侧移 65 mm，让出视野再返回。仍无有效观测就停止。

| 工况 `condition` | 常规观察 `m2_both` | 主动复查 `m2_active` | Δ | 95% 置信区间 | 复查能解决什么 |
|---|---|---|---:|---:|---|
| 基准 100 ms `quiet` | 54.2% (52/96) | 54.2% (52/96) | 0.00 | [0.00, 0.00] | 信息及时，成功数相同 |
| 延迟 150 ms `delay_150` | 55.2% (53/96) | 57.3% (55/96) | +2.08 | [0.00, 5.21] | 补看后多成功 2 单 |
| **延迟 200 ms `delay_200`** | **0.0% (0/96)** | **59.4% (57/96)** | **+59.38** | **[44.79, 72.92]** | 等待或侧移后重新确认承托面 |
| 丢帧 1.5% `drop_015` | 37.5% (36/96) | 57.3% (55/96) | +19.79 | [4.17, 37.50] | 后续有效帧补足观测 |
| 丢帧 5% `drop_050` | 37.5% (36/96) | 54.2% (52/96) | +16.67 | [3.12, 32.29] | 允许短时失测后重试 |
| 无偏移 `bias_0` | 57.3% (55/96) | 57.3% (55/96) | 0.00 | [0.00, 0.00] | 两者成功数相同 |
| 固定偏移 ±12 mm `bias_12` | 26.0% (25/96) | 26.0% (25/96) | 0.00 | [0.00, 0.00] | 重复观察仍有同样的偏移 |
| 多因素变化 `shift` | 20.8% (20/96) | 45.8% (44/96) | +25.00 | [9.38, 42.71] | 视觉、运动、摩擦、负载和推力同时改变 |

**补看改善信息过期和丢帧，固定标定偏差仍需单独处理。** 200 ms 时常规方案的工时中位数仅 11.10 s，因为作业提前中止。主动复查为 28.32 s，常规基准为 27.50 s。不能把提前中止当成效率提升。

回到主实验 A 的 `fresh / disturbed`，主动复查为 **58.3% (168/288)**，相对 `m2_both` 仅 +1.04 个百分点，95% 区间 [0.00, 2.08]。延迟实验中的大幅提升只适用于相应工况。用 `./run.sh --suite stability` 复现这组常规受扰对照。

### C 撤手后为什么还会倒塔

**固定主方案 `m2_both`，依次检查失败阶段、物品顺序和运输速度。** [撤手后六周期](results/figures/withdrawal.png) · [物品顺序图](results/figures/orders.png) · `./run.sh --suite main` · `./run.sh --suite transport`

**先区分放偏与滑移。** 脱指偏差是物品底面中心与承托面中心的沿轨距离。滑移是脱指后两者相对位置的最大变化，冲击取首触后的法向力峰值。[主任务数据](results/benchmark.csv) 对这三项先取每单最大值，再对有测量的作业取中位数。工时中位数包含复查等待，不含六周期验证。

| `fresh / disturbed` | 脱指偏差 mm | 脱指后 0.2 s 滑移 mm | 首触后 0.1 s 峰值 N | 工时 s |
|---|---:|---:|---:|---:|
| 未修正闭环 `m2` | 5.030 | 1.348 | 7.125 | 27.50 |
| 主方案 `m2_both` | 4.222 | 1.459 | 7.018 | 27.50 |
| 同预算单次 `matched_both` | 2.879 | 1.200 | 6.801 | 27.50 |

**定位失败阶段。** [作业原因](results/causes.csv) 统计全部作业的最终结果。[失稳复盘](results/instability.csv) 只追查通过撤手检查、随后未通过验证的作业。

| 主方案最终结果 | 占全部作业 | 判据 |
|---|---:|---|
| 观察中止 | 4.2% (12/288) | 9 单承托面观测过期，3 单不可见 |
| 撤手时支撑不足 | 10.8% (31/288) | 撤手时物品没有得到有效承托 |
| 运输验证失败 | 27.8% (80/288) | 撤手时有支撑，随后未通过六周期验证 |
| 六周期成塔 | **57.3% (165/288)** | 完成放置并通过全部验证 |

通过撤手检查的占 **85.1% (245/288)**。其中运输失败的 80 单按首次违反间距判据的阶段分解如下。

| 归位 `inspect` | 观察 `observe` | 验证 `verify` | 间距始终合格但验证失败 |
|---:|---:|---:|---:|
| 31.3% (25/80) | 3.8% (3/80) | 63.8% (51/80) | 1.3% (1/80) |

**35.0% (28/80)** 在验证开始前已违反间距判据。首次违反间距的时刻与第一次判失败的周期分别记在 `order_lost_s` 和 `first_bad_cycle`，均不能精确代表开始倾斜的时刻。

**再反转来料顺序。** [顺序表](results/orders.csv) 每种顺序各测 3 种推力 × 3 个种子。点击成塔率可看其中一条回放，视频固定为种子 793、正向持续推力。Δ 为逆序减原序。

| 组合 | 原序，从底往顶 | 原序 | 逆序 | Δ |
|---|---|---|---|---:|
| P04 | 茶叶罐、调料罐、纸盒、调料罐 | [77.8% (7/9)](results/videos/P04_drawn_pass.mp4) | [0.0% (0/9)](results/videos/P04_reverse_fail.mp4) | −77.78 |
| P07 | 纸盒、纸盒、调料罐、调料罐 | [0.0% (0/9)](results/videos/P07_drawn_fail.mp4) | [33.3% (3/9)](results/videos/P07_reverse_fail.mp4) | +33.33 |
| P15 | 酸奶杯、纸盒、茶叶罐、茶叶罐 | [0.0% (0/9)](results/videos/P15_drawn_fail.mp4) | [100.0% (9/9)](results/videos/P15_reverse_pass.mp4) | +100.00 |

**最后只改运输轨迹。** [运输表](results/transport_summary.csv) 从同一个归位状态复制四条轨迹，机械臂不再参与。下表的两列 Δ 都相对原速计算，置信区间只对应右侧的撤手通过组。

| 轨迹 `mode` | 整单成塔率 | 整单 Δ | 通过撤手检查后的成塔率 | 撤手通过组 Δ | 该组 95% 置信区间 |
|---|---|---:|---|---:|---:|
| 原速 `nominal` | 57.3% (165/288) | 基线 | 67.3% (165/245) | 基线 | — |
| 0.8 倍 `slow` | 60.4% (174/288) | +3.13 | 71.0% (174/245) | +3.67 | [1.47, 6.41] |
| 1.2 倍 `fast` | 26.4% (76/288) | −30.90 | 31.0% (76/245) | −36.33 | [−48.97, −24.77] |
| 非周期变速 `variable` | 32.3% (93/288) | −25.00 | 38.0% (93/245) | −29.39 | [−43.27, −17.32] |

1. **短时少滑也可能放偏。** 配准与对中使脱指偏差减小 0.808 mm，滑移却增加 0.111 mm。滑移只衡量脱指后又移动了多少，无法反映起初就有的偏心。
2. **窄盖的位置要连同上方物品一起看。** P04 把窄盖调料罐 `spice_jar` 换到底部后，成功数从 7 单降到 0 单。P07 把两只调料罐换到底部却多成功 3 单。剔除倒序相同的 P10 后，**37.8% (51/135)** 的配对改变了成败，不能由此规定窄盖一律放顶层。
3. **托盘加减速会放大已有的不稳定。** 同一批通过撤手检查的塔，减速挽回 9 单，加速损失 89 单。这个对照能量化运输轨迹的影响，无法给出完美放置时的速度上限。

## 次要探索与负向结果

### A 学习落点与整塔规划

**`fresh / disturbed` · 每种方法 288 单。** 共同基线是 `m2_both`，成塔率 **57.3% (165/288)**。Δ 与区间方向均为探索方法减主方案。[汇总表](results/benchmark.csv) · [配对表](results/paired.csv) · `./run.sh --suite ablation` · `./run.sh --suite stability`

| 探索方法 | 试了什么 | 成塔率 | Δ | 95% 置信区间 | 为什么暂不替换主方案 |
|---|---|---|---:|---:|---|
| `m2_learned` | 单独训练落点策略 | 50.7% (146/288) | −6.60 | 未提供 | 比解析对中少成功 19 单 |
| `m2_balance` | 逐个接触面评估抗倾覆裕度 | 57.6% (166/288) | +0.35 | [−1.39, 2.08] | 多成功 1 单，未显示稳定优势 |
| `m2_guard` | 主动复查和整塔规划联用 | 58.7% (169/288) | **+1.39** | **[−0.69, 3.47]** | 点估计最高，但区间跨零 |
| `m2_residual` | 让 SAC 在规划落点附近微调 | 57.6% (166/288) | +0.35 | [−3.47, 4.17] | 与不微调的 `m2_balance` 成功数相同 |
| `m2_risk` | 加大高估动作价值的惩罚 | 56.3% (162/288) | −1.04 | [−3.82, 1.74] | 比普通微调少成功 4 单 |

历史配对表未收录 `m2_learned` 的区间。可用 `ablation` 同批重跑它和 `m2_both`，查看新生成的 `paired.csv`。

**规划依据。** 水平加速度为 $a$、上方负载重心高出承托面 $h$ 时，准静态近似下支撑力作用点需要偏移

$$
\lvert\Delta y\rvert \approx \frac{h\lvert a\rvert}{g}.
$$

例如 $h=0.10$ m、$|a|=1$ m/s² 时，偏移约 10.2 mm。[规划器](sim/balance.py) 从视觉轮廓估计支撑宽度，从托盘位移历史估计加速度范围，在 ±3 mm 内比较候选落点。证据不足时回退到解析对中。

**保留解析对中。** 简单的向内修正已经能处理一部分偏心。准静态规划没有完整刻画碰撞和滑动。加入 SAC 微调后，滑移中位数从 1.393 增至 1.474 mm，成塔率没有提高。微调是否增加了动作方差还需单独测量，现有结果不能确定原因。

### B 早期规则与闭环物理特征

> **本表只用早期 `test / disturbed` 划分。确定性规则每种 96 单，学习策略用 3 个种子、每种 288 单。严禁与 `fresh` 表直接跨表相减。**

规则组以 `fixed_split` 为基线，学习组以同划分下的 `m2` 为基线。`./run.sh --suite contact` · `./run.sh --suite mechanics` · `./run.sh --suite review`

| 分组 | 方法 | 成塔率 | 组内 Δ | 这项对照回答什么 |
|---|---|---|---:|---|
| 规则 | `fixed_split` | 45.8% (44/96) | 基线 | 固定下降时序 |
| 规则 | `coupled` | 49.0% (47/96) | +3.13 | 降低刚度并减小沿轨速度差 |
| 学习 | **`single`** | **52.8% (152/288)** | +7.64 | 单次决策参照，训练预算未对齐 |
| 学习 | `plain` | 46.5% (134/288) | +1.39 | 关闭附加物理特征 |
| 学习 | `m1` | 44.8% (129/288) | −0.35 | 加入相对速度与振动能量 |
| 学习 | **`m2`** | **45.1% (130/288)** | 基线 | 再加模型预测误差 |
| 学习 | `m3` | 44.1% (127/288) | −1.04 | 再加局部支撑裕度 |
| 学习 | `m4` | 42.0% (121/288) | −3.13 | 再加冻结的短期预测器输出 |
| 学习 | `m1_frozen` | 44.1% (127/288) | −1.04 | 保持 M1 的动作 |
| 学习 | `m2_frozen` | 41.7% (120/288) | −3.47 | 保持 M2 的动作 |

**继续增加特征没有换来更高成塔率。** 从 M2 到 M3、M4，成功数从 130 降至 127、121。M4 冻结的是预测器，`m2_frozen` 保持的是控制动作，两项实验检验不同问题。

### C 件数与扰动边界

| 扫描项目 | 控制变量 | `m2_both` 成塔率 | 交接结论 |
|---|---|---|---|
| [连续叠放件数](results/figures/height.png) | 固定三次变向推力，原序列截短或追加物品后再倒序 | 2 件 94.8% (91/96) → 4 件 55.2% (53/96) → 6 件 7.3% (7/96) | 四件组只测一种推力。不能直接套用四件主任务的分母 |
| [腕部推力时机](results/figures/timing.png) | 每次推力持续 120 ms，每档合并 4 个时窗和 2 个方向 | 1.2 N 56.9% (437/768) · 2.4 N 56.0% (430/768) · 3.6 N 58.2% (447/768) | 成塔率未随幅值单调下降。时窗从下降指令 `touch` 开始计时 |

## 从零复现

### 结果资产与复现命令

下表的历史数据和演示素材都在 [results/](results) 下，`split / condition` 是 [benchmark.csv](results/benchmark.csv) 的筛选条件。图片和原速回放可直接下载。每条命令都从仓库根目录执行。

| 实验模块 | CSV 文件与筛选条件 | 现成图表或视频 | 一键复现命令 |
|---|---|---|---|
| 主 A · 核心四组 | [benchmark](results/benchmark.csv) · `fresh / disturbed`，`single`、`single_anchor`、`m2`、`m2_both` | [撤手至六周期](results/figures/withdrawal.png) | `./run.sh --suite main` |
| 主 A · 八组消融 | [benchmark](results/benchmark.csv) · `fresh / disturbed`，单次与闭环各四组 | [配准与对中](results/figures/factorial.png) | `./run.sh --suite factorial` |
| 主 A · 同预算 | [paired](results/paired.csv) · `fresh / disturbed`，`baseline` 为 `matched` 或 `matched_both` | [预算对照表](#a-落点修正与决策频率) | `./run.sh --suite matched` |
| 主 B · 补看与失测 | [benchmark](results/benchmark.csv)、[paired](results/paired.csv) · `vision`，如 `delay_200` | [视觉退化](results/figures/vision.png) | `./run.sh --suite vision` |
| 主 C · 正反序 | [orders](results/orders.csv) · 按 `pair` 查组合 | [顺序图](results/figures/orders.png) · [六段回放](results/videos) | `./run.sh --suite main` |
| 主 C · 运输与失稳 | [运输对照](results/transport_summary.csv) · `m2_both`，原速见 `nominal`。[作业原因](results/causes.csv) · `m2_both`。[失稳](results/instability.csv) · `lost_stage` | [六周期曲线](results/figures/withdrawal.png) | `./run.sh --suite transport` |
| 次 A · 学习落点 | [benchmark](results/benchmark.csv) · `fresh / disturbed`，`m2_learned` | [落点对照](#a-学习落点与整塔规划) | `./run.sh --suite ablation` |
| 主 B 受扰对照与次 A 规划 | [benchmark](results/benchmark.csv)、[paired](results/paired.csv) · `fresh / disturbed`，`m2_both`、`m2_active` 和四种规划方案 | [规划对照](#a-学习落点与整塔规划) | `./run.sh --suite stability` |
| 次 B · 手工规则 | [benchmark](results/benchmark.csv) · `test / disturbed`，`fixed_split` 和 `coupled` | [早期对照](#b-早期规则与闭环物理特征) | `./run.sh --suite contact` |
| 次 B · 闭环特征 | [benchmark](results/benchmark.csv) · `test / disturbed`，`plain`、M1～M4 和动作冻结组 | [特征对照](#b-早期规则与闭环物理特征) | `./run.sh --suite mechanics` |
| 次 B · 成败相反 | [benchmark](results/benchmark.csv) · `test / disturbed`，`single` 和 `m2` | 重跑生成 `reversals.csv` | `./run.sh --suite review` |
| 次 C · 件数 | [benchmark](results/benchmark.csv) · `height / height_2` 至 `height_6` | [件数曲线](results/figures/height.png) | `./run.sh --suite height` |
| 次 C · 推力 | [benchmark](results/benchmark.csv) · `timing`，如 `open_2.4_pos` | [时机热力图](results/figures/timing.png) | `./run.sh --suite timing` |
| 综合扰动对照 | [benchmark](results/benchmark.csv) · `fresh / quiet` 与 `fresh / shift` | 四种基线见汇总表 | `./run.sh --suite robustness` |
| 原版合集 | [benchmark](results/benchmark.csv) · `fresh` 和 `test` 中的原版组 | 主实验、`ablation`、`robustness`、`contact`、`mechanics`、`review` | `./run.sh --suite all` |

### 补充数据怎么筛选

先在 [benchmark.csv](results/benchmark.csv) 确认 `split + condition + method`，再按问题查下表。包装顺序单独看 [orders.csv](results/orders.csv)，`drawn_only` 和 `reverse_only` 分别统计只有原序或只有逆序成功的配对数。

| 要查什么 | 文件与范围 | 如何读 |
|---|---|---|
| 两种方法差多少 | [paired.csv](results/paired.csv) · 154 组对照 | `pp` 为 `method` 减 `baseline`，`lower95` 和 `upper95` 为区间端点。`pairs` 统计配对数，`bags` 统计重采样的包装组合数。 |
| 改变运输轨迹挽回了几次 | [transport_summary.csv](results/transport_summary.csv) · 3 种方法 × 4 条轨迹 | 按 `method` 和 `mode` 筛选。`jobs` 为整单分母，`eligible` 为通过撤手检查的作业数。`recovered` 和 `lost` 分别是相对原速新增和失去的成功次数。 |
| 作业在哪一步失败 | [causes.csv](results/causes.csv) · `fresh / disturbed` 的 15 种方法，共 4,320 次作业 | 每行按 `method + cause` 汇总 `jobs`。只看失败时排除 `cause=success`，计算失败率时分母仍含成功作业。 |
| 撤手后何时失稳 | [instability.csv](results/instability.csv) · `m2_both` 的 80 次运输失败 | `first_bad_cycle` 是首次未通过验证的周期。`order_lost_s` 是首次违反层间间距判据的时刻，`lost_stage` 是当时阶段。未违反时，时刻留空。 |

### 课堂汇报

**只看数据或做 PPT，无需安装仿真环境。** 直接打开 [实验图](results/figures) 和 [原速视频](results/videos)。建议按下面六页组织，图表保留工况、分母和单位。

| 页 | 这页回答什么 | 直接取用 |
|---|---|---|
| 1 | 同一组物品为什么有时站不稳？ | 并排播放 P15 [原序](results/videos/P15_drawn_fail.mp4) 与 [逆序](results/videos/P15_reverse_pass.mp4)，先看末件放置，再看运输 |
| 2 | 机器人能看到什么、控制什么？ | [两种控制器与公式](#单次决策与闭环控制)。画出相机、编码器、运动估计、动作和关节力矩 |
| 3 | 成塔率主要靠什么提高？ | [落点消融](results/figures/factorial.png) 和 [同预算对照](#a-落点修正与决策频率)，区分几何修正与决策频率 |
| 4 | 哪些视觉问题值得多看一次？ | [视觉实验](results/figures/vision.png)，对比延迟与固定偏移 |
| 5 | 撤手后还会倒多少？ | [运输曲线](results/figures/withdrawal.png) 配 [速度对照](results/transport_summary.csv)，交代整单与撤手通过组的差别 |
| 6 | 泛化到哪些包装和件数？ | [物品顺序](results/figures/orders.png)、[件数](results/figures/height.png)，附 [推力时机](results/figures/timing.png) 作为扩展 |

视频为带标记的单目视觉仿真回放，展示镜头与策略使用的固定相机视角不同。P07 逆序视频仅展示其中一次失败，整组结果以 [orders.csv](results/orders.csv) 为准。制作参考文献页时可查阅[模型与算法来源](README.md#来源)。

### 1 分钟冒烟验活

Linux x86-64 需要 Python 3.11、`venv` 和支持 EGL 的驱动。模型随仓库提供。先用 `--help` 快速核对入口，再跑 `--smoke` 验证训练和评测。首次安装依赖和仿真可能超过 1 分钟。

```bash
git clone --depth 1 https://github.com/EterHF/SteadyPlace.git
cd SteadyPlace
python3.11 main.py --help
./run.sh --smoke
./run.sh --suite vision --smoke
```

主实验应打印四种方法，视觉实验应打印两行 `delay_200`。能写出 `trials.csv` 和 `summary.csv` 即可检查流程，单个作业可能失败。回归测试用 `.venv/bin/python -m unittest discover -s tests -q`。

### 完整重跑与权重复用

默认 `./run.sh` 从头训练并评测主实验。计划做多组对照时，先把主实验输出到新的空目录 `runs/base`，再复用同一批基础权重。

```bash
./run.sh --output runs/base
./run.sh --suite factorial --weights runs/base
./run.sh --suite matched --weights runs/base
./run.sh --suite vision --weights runs/base
./run.sh --suite transport --weights runs/base
```

- [默认配置](config.json) 使用种子 419、793、1259。`--weights` 只读取同种子的 `single` 和 `m2` 权重，`matched` 及其他新增策略仍需训练。可用 `--workers 4 --devices 0` 指定并行度和 EGL 设备。
- 新结果保存在 `runs/`，不会改写 `results/`。按 `split + condition + method` 对齐 `summary.csv` 与 [benchmark.csv](results/benchmark.csv)。`*_jobs` 是各指标有效作业数，`*_count` 是有效放置次数。早期训练使用过 OSMesa，当前默认 EGL，重训数值可能有差异。
- [原因表](results/causes.csv) 汇总多次受扰实验。在 `trials.csv` 中筛选 `fresh` 的 `positive`、`negative`、`multiple`，对同配置同权重作业按 `case + profile + seed + method` 去重，再按 `method + cause` 计数。
- 复盘运输时，在 `transport.csv` 中筛选 `method=m2_both`、`mode=nominal` 和 `cause=transport_instability`。将 `first_failed_cycle` 与[失稳表](results/instability.csv)的 `first_bad_cycle` 对照，再看 `lost_stage`。首次违反间距判据的时刻和界面编号只在历史专项表中提供。

### 分母和差值方向

1. **分开测试集。** `test` 和 `fresh` 使用相同的留出包装组合，但顺序和工位参数不同。只能在同一划分、同一工况内比较方法。
2. **先看分母。** 主任务 288 单覆盖三种推力。单个视觉工况 96 单是 32 种顺序 × 3 个种子，早期规则的 96 单是 32 种顺序 × 3 种推力。运输配对只用通过撤手检查的作业。
3. **核对正负号。** `paired.csv` 的 `pp` 等于 `method` 减 `baseline`。反向引用时差值取负，区间由 $[L,U]$ 改为 $[-U,-L]$。同一方法跨工况时，`condition` 写方法名，另两列写工况名。
4. **隔离冒烟权重。** 正式报告核对运行目录的 `config.json`，确保 `smoke=false`、种子齐全、输出目录独立。严禁复用冒烟权重。
