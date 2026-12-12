# SteadyPlace · 变速输送托盘上的在线叠放

Panda 机械臂从单件料口取出四件包装，在往复变速的托盘上叠放。包装从纸盒、茶叶罐、皂盒、调料罐和酸奶杯中抽取，允许重复。接近承托面和开爪时，腕部可能受到沿轨推力。**撤手后，整塔还要稳定运行 6 个周期。**

[实验指南与方法速查](EXPERIMENTS.md) · [仿真视频](results/videos) · [实验图](results/figures) · [汇总数据](results/benchmark.csv)

拿到 CSV 后，先用 [方法速查](EXPERIMENTS.md#方法速查) 查 `method` 的输入、动作和对照组。准备 PPT 可直接看 [课堂汇报](EXPERIMENTS.md#课堂汇报) 中的数字、图表与视频。

## 从零运行

需要 Linux x86-64、Python 3.11（含 `venv`）和支持 EGL 的图形驱动。首次运行需要联网安装依赖。机械臂模型已随仓库提供，场景由代码生成，无需准备数据或权重。

```bash
git clone https://github.com/EterHF/SteadyPlace.git
cd SteadyPlace
./run.sh
```

`./run.sh` 创建并使用 `.venv`，安装 [四项依赖](requirements.txt)，从头训练两套策略，完成 1,152 次主评测。快速检查用 `./run.sh --smoke`，它用第一个种子、少量真实作业完成训练更新和四种方法的评测。**冒烟成绩不代表正式性能。**

第二条主线用 `./run.sh --suite vision`，从头训练闭环 SAC，比较相机延迟、丢帧和标定偏差下的主动复查。加 `--smoke` 可快速测试 200 ms 延迟工况。

- 已安装依赖可直接用 `python main.py`。用 `python main.py --help` 查看参数，`python -m unittest discover -s tests -q` 运行测试。
- [config.json](config.json) 默认使用种子 419、793、1259 和 4 个渲染进程。单次 SAC 每种子训练 64 轮 × 12 个作业，闭环 SAC 训练 32 轮 × 8 个作业。可用 `--workers 8 --devices 0 1` 指定并行度和 EGL 设备。SAC 在 CPU 上更新。
- 每次运行在 `runs/<实验名>/<时间>/` 生成参数、策略、逐次记录 `trials.csv` 和汇总 `summary.csv`。完整主实验另有配对比较 `paired.csv`。默认各次独立训练。已有完整主实验结果时，可给其他命令加 `--weights runs/main/<时间>`，复用相同种子的单次和闭环 SAC。新策略仍需训练，勿用冒烟权重报告成绩。

## 主实验

### 四件混合包装的在线叠放

物品脱指后即使几乎没滑动，也可能已经偏离托盘中心。连续几件偏向同侧，整塔就容易在下一次加速时倒下。

1. **接触控制**　单次 SAC 每件决策一次，调整末段下降时间、沿轨速度和开爪时长。闭环 SAC（M2）每 50 ms 更新沿轨与竖直阻抗、阻尼、沿轨偏置、下降时长和开爪速率。它还利用相对速度、振动能量和标称机械臂的运动预测误差。
2. **视觉配准**　抓取偏差不可见时，用固定料口标记估算相机沿轨偏移。已直接看见手中物品时，避免重复校正。
3. **整塔对中**　先对准可见承托面，再根据它相对托盘中心的偏移向内修正。忽略测量噪声范围内的偏差，修正量不超过 3 mm。主方案 `m2_both` 组合以上两种修正，与 `m2` 共用同一套闭环权重。

主测试集 `fresh` 使用训练时没见过的 16 组包装，每组按正反顺序各放一次。每种顺序测正向、反向持续推力（±2.4 N，持续 0.46 s）和三次变向脉冲，共 3 个训练种子，每种方法 288 个作业。

| 方法 | 成塔 | 脱指偏差 mm | 滑移 mm | 冲击 N | 作业时间 s |
|---|---:|---:|---:|---:|---:|
| 单次 SAC `single` | 128/288 · 44.4% | 4.66 | 1.08 | 6.57 | 27.5 |
| 单次 SAC 加配准 `single_anchor` | 159/288 · 55.2% | **2.99** | 1.24 | 6.68 | 27.5 |
| 闭环 SAC `m2` | 122/288 · 42.4% | 5.03 | 1.35 | 7.12 | 27.5 |
| **闭环 SAC 加配准和对中 `m2_both`** | **165/288 · 57.3%** | 4.22 | 1.46 | 7.02 | 27.5 |

主方案比原 M2 多成功 **43 次**，提高 14.9 个百分点（按包装组合重采样，95% 区间为 +7.6 至 +24.3）。比单次 SAC 加配准多成功 6 次，区间为 −3.5 至 +6.6，尚不能确认有优势。两类 SAC 训练工况和预算不同，优先比较同一策略修正前后。

**评分口径**　四件都要抓起、抬升超过 65 mm 并在撤手时得到支撑。后续每个周期至少 99% 的采样点保持完整承托链，顺序不变，机械臂不再碰塔。视觉中断计入失败。偏差取脱指时沿轨中心差，滑移取其后 0.2 s 内最大相对位移，冲击取首触后 0.1 s 内峰值力。三项均先取作业内最大绝对值，再报有效作业中位数。用时不含验证周期。

### 不同物品和排列顺序

`./run.sh` 同时生成 [orders.csv](results/orders.csv)，见 [16 组顺序对比](results/figures/orders.png)。`bottom_to_top` 从底往顶读，`drawn_only` 和 `reverse_only` 统计同一扰动、同一种子下只有该顺序成功的次数。每种顺序各测 9 次。

| 四件中有几种物品 | 组合数 | 主方案成塔 | 一个实例，按原序从底往顶 | 原序 / 逆序成功 |
|---|---:|---:|---|---:|
| 2 种 | 6 | 68/108 | P07 纸盒、纸盒、调料罐、调料罐 | 0/9 · 3/9 |
| 3 种 | 7 | 77/126 | P15 酸奶杯、纸盒、茶叶罐、茶叶罐 | 0/9 · 9/9 |
| 4 种 | 3 | 20/54 | P09 皂盒、调料罐、茶叶罐、酸奶杯 | 6/9 · 8/9 |

P10 倒序后完全相同，保留在原 288 次主评测中。其余 135 对中，51 对改变了成败。P15 逆序后从 0/9 提高到 9/9，P04 却从 7/9 降到 0/9。这批实验没有全同物品对照，不能单独判断物品种类数的影响。

下表视频均为主方案在正向持续推力下的原速回放，训练种子为 793。文件名中 `drawn` 表示原序，`reverse` 表示逆序，`pass` 和 `fail` 表示六周期验证结果。

| 组合 | 原序 | 逆序 |
|---|---|---|
| P15 | [失败](results/videos/P15_drawn_fail.mp4) | [通过](results/videos/P15_reverse_pass.mp4) |
| P04 | [通过](results/videos/P04_drawn_pass.mp4) | [失败](results/videos/P04_reverse_fail.mp4) |
| P07 | [失败](results/videos/P07_drawn_fail.mp4) | [失败](results/videos/P07_reverse_fail.mp4) |

### 视觉延迟和丢帧下的主动复查

`./run.sh --suite vision` 比较原主方案与 `m2_active`，两者共用闭环权重和传感器。料口状态不清时，主动复查最多再看 3 帧。承托面观测过期时，机械臂在安全高度侧移 65 mm 再返回。复查后仍无有效观测就停止，等待时间计入工时。

| 工况 | 原主方案 | 主动复查 |
|---|---:|---:|
| 基准 / 延迟 150 ms / 延迟 200 ms | 52 / 53 / 0 | 52 / 55 / **57** |
| 丢帧 1.5% / 5% | 36 / 36 | **55 / 52** |
| 无相机偏移 / 偏移 ±12 mm | 55 / 25 | 55 / 25 |
| 视觉、运动和负载等同时变化 | 20 | **44** |

每格按工况列成功次数，每个工况各 96 次。[八组对比图](results/figures/vision.png) 中合计 277/768 → 395/768，新增 118 次成功，原有成功全部保留。200 ms 时原方案 94 次因承托面观测过期、2 次因不可见提前停止。主动复查的用时中位数为 28.32 s，正常工况为 27.50 s。重复观察对固定标定偏差没有改善。

## 补充实验

| 目的与改动 | 从零运行 | 主要结果 |
|---|---|---|
| 单次 / 闭环 SAC × 视觉配准 × 整塔对中 | `./run.sh --suite factorial` | 每种 288 次，八组消融见下表 |
| 原消融，额外学习一维落点修正 | `./run.sh --suite ablation` | 学习修正 50.7%，配准加解析对中 57.3% |
| 单次和闭环 SAC 匹配训练工况、256 个作业和 12,288 次更新 | `./run.sh --suite matched` | 单次加配准对中 58.3%，闭环 57.3%。决策频率、样本数和回报仍不同 |
| 主动复查、整塔规划、两者组合、受限残差和风险敏感 SAC | `./run.sh --suite stability` | 依次为 58.3%、57.6%、58.7%、57.6%、56.3%。联合方案比原主方案多成功 4 次，95% 区间为 −0.7 至 +3.5 个百分点 |
| 从同一归位后状态分出四种运输轨迹 | `./run.sh --suite transport` | 原主方案通过撤手检查的 245 次中，0.8 倍、原速、1.2 倍和非周期变速各通过 174、165、76、93 次 |
| 每件施加一次 120 ms 推力，改变时机、方向和强度 | `./run.sh --suite timing` | [扰动热力图](results/figures/timing.png) 中未见强度与成塔率的单调关系，时窗从 `touch` 指令开始计时 |
| 同一控制器连续放 2～6 件，统一用三次变向脉冲 | `./run.sh --suite height` | [件数对比](results/figures/height.png) 中主方案各通过 91、77、53、26、7 次，每组 96 次。六件时 51 次因视觉问题停止 |
| 延迟、丢帧、低摩擦、质量与重心同时变化 | `./run.sh --suite robustness` | 主方案无推力 52/96，组合变化 20/96 |
| 固定分段下降与柔顺、速度联合反馈 | `./run.sh --suite contact` | 早期测试集上 44/96 和 47/96 |
| 闭环增加能量、动力学残差、支撑裕度和预测，另测接近后冻结动作 | `./run.sh --suite mechanics` | 普通闭环 46.5%，M1 至 M4 分别为 44.8%、45.1%、44.1%、42.0% |
| 复盘单次 SAC 和 M2 成败相反的作业 | `./run.sh --suite review` | 36 次仅单次成功，其中 26 次 M2 滑移更小，仍然失败 |

**[八组消融](results/figures/factorial.png)**　下表为六周期成功次数。每格 288 次，各行内共用同一套策略权重。

| 策略 | 不加修正 | 仅配准 | 仅对中 | 配准和对中 |
|---|---:|---:|---:|---:|
| 单次 SAC | 128 | 159 | 147 | 162 |
| 闭环 SAC | 122 | 154 | 147 | 165 |

[整塔规划](sim/balance.py) 根据可见轮廓、历史承托面和视觉估计的加速度，在 ±3 mm 内选择抗倾覆裕度较大的落点。轮廓不足时回退到原对中方式。[受限残差](sim/registration.py) 在允许范围内微调最多 1 mm，风险组将[评论家](sim/sac.py)高估的代价设为低估的三倍。两种残差都未稳定提升成塔率。

[撤手后六周期](results/figures/withdrawal.png) 中，原主方案 245 次通过撤手检查，最终 165 次成功。要复盘其余 80 次，在运输实验生成的 `transport.csv` 中筛选 `method=m2_both`、`mode=nominal` 和 `cause=transport_instability`。其中 28 次在归位或观察时已违反层间垂向间距判据，51 次在验证期间首次违反，1 次始终满足间距判据但未通过验证。

### 补充数据

| 数据 | 读表说明 |
|---|---|
| [154 组配对比较](results/paired.csv) | `pp` 为 `method` 减 `baseline` 的成塔率差，单位为百分点。按包装组合 `pair` 升序分组，重采样 10,000 次得到 95% 区间。 |
| [12 组运输对照](results/transport_summary.csv) | 3 种方法 × 4 种轨迹。`eligible` 为通过撤手检查的作业数，`recovered` 和 `lost` 分别为相对原速新增和失去的成功次数。 |
| [作业结果与失败原因](results/causes.csv) | `fresh` 受扰工况下 15 种方法共 4,320 次作业。83 行中包含 15 行 `success`，只看失败时排除这些行。 |
| [80 例运输失稳复盘](results/instability.csv) | `first_bad_cycle` 为首次未通过验证的周期，`order_lost_s` 为首次违反间距判据的仿真时刻。该时刻不一定是首次倾斜，未违反时留空。 |

`./run.sh --suite all` 沿用原版 5,280 次评测，包含原主实验、`ablation`、`robustness`、`contact`、`mechanics` 和 `review`。新增实验按表独立运行，避免默认启动长时间扫描。[结果汇总](results/benchmark.csv) 列出作业和测量覆盖数。`test` 是早期工况，`fresh` 重新抽取顺序、物理参数和相机偏移，两者分开比较。历史闭环训练前 9 轮用 OSMesa，后续和正式评测用 EGL。当前默认全程 EGL，重训成绩可能有数值差异。

## 观测边界与代码

相机以 10 Hz 拍摄 960 × 600 的单目 RGB，记录曝光时刻及当时的编码器位姿。主评测延迟 100 ms，图像抖动标准差 0.5 px，相机沿轨偏移在 ±8 mm 内。所有包装顶面共用同一图案。只用已送达的图像估计托盘运动、承托面和抓取偏差。运动估计过期 0.4 s 后停止，配准证据不足时不校正，连续 3 帧看见空料口才结束。

关节编码器、时钟和已发指令以 500 Hz 同步更新，假设编码器无丢样。每次放置调用同一策略。层号、库存、物体身份、真实托盘轨迹和接触力均不进入决策或回报。仿真真值只用于物理过程、渲染和独立评分。详见 [观测约束](AGENTS.md)。

```text
run.sh · main.py · config.json   安装、入口与默认参数
EXPERIMENTS.md                   方法对照、复现步骤、结果解读与汇报素材
assets/                          Panda 模型、网格和许可证
sim/                             场景、视觉、控制、SAC、训练和评分
supplementary/                   工况、运输分叉、配对分析、规则控制和失败复盘
results/                         主结果、顺序对照、补充数据、videos/ 与 figures/
tests/                           观测、动作、回报和配对回归测试
```

## 修改与扩展指南

只想调训练量或并行度，先看 [config.json](config.json)。要改放置策略，可从 [placement.py](sim/placement.py) 的 `pickup_and_place()` 顺着读。每件物品先估计承托面和抓取偏差，再选落点，最后执行下降、松爪和撤手。

### 想改现有行为

| 想改什么 | 从哪里下手 | 具体改动与检查 |
|---|---|---|
| 训练轮数、随机种子、并行度 | [config.json](config.json) | `single_waves`、`feedback_waves`、`alignment_waves` 分别控制单次、闭环和额外对中 SAC。临时试跑可用 `--seeds 419 --workers 4`。 |
| 托盘速度或运动规律 | [scenarios.py](sim/scenarios.py) 的 `schedule()`、`scenario()` | 主评测在 `fresh` 中设 `period`，周期越短速度越快。改运动曲线看 [rollout.py](sim/rollout.py) 的 `Station.rail()`，位置、速度和加速度要一致。 |
| 推力方向、强度和持续时间 | [scenarios.py](sim/scenarios.py) 的 `TEST_FORCES` | 每段写成 `[开始秒数, 持续秒数, 沿轨力 N]`，从每次进入 `touch` 阶段计时。正负号决定方向，多段就写多组。训练时的随机推力另在 `scenario()` 中生成。 |
| 相机延迟、丢帧或定位误差 | [scenarios.py](sim/scenarios.py)、[environment.py](sim/environment.py) | `scenario()` 设置延迟和丢帧率，`schedule()` 设置主评测的相机偏移。`PackageCell.capture()` 负责采样、像素抖动和延迟送达。 |
| 托盘运动预测、塔顶定位或抓取偏差 | [vision.py](sim/vision.py) | 分别看 `PredictiveTrayMotion.update()`、`TopVision.surface()` 和 `TopVision.grip_offset()`。保留曝光时间检查和失测处理。 |
| 落点偏了，或对中修正过强 | [registration.py](sim/registration.py) | `registration()` 判断料口标记是否可信，`prior()` 决定向中心修正多少，`decision()` 合成落点。分别比较 `m2_anchor`、`m2_center` 和 `m2_both`。 |
| 下降太快、开爪太急或接触太硬 | [single.py](sim/single.py)、[policy.py](sim/policy.py) | 单次策略改 `decode_action()`。闭环策略在 `Servo.select()` 改动作范围，在 `Servo.step()` 改平滑、下降和开爪过程。底层力矩计算见 [control.py](sim/control.py) 的 `EncoderArm.torque()`。 |
| SAC 学什么、怎样更新 | [single.py](sim/single.py)、[policy.py](sim/policy.py)、[registration.py](sim/registration.py) | 三套回报分别在 `reward_from()`、`reward_steps()`、`placement_reward()`。改采样和更新次数看 [train.py](sim/train.py)，改网络或损失看 [sac.py](sim/sac.py)。 |

### 想增加新内容

| 想加什么 | 需要一起改的地方 |
|---|---|
| 更换物品或改变件数 | [model.py](sim/model.py) 的 `CATALOG` 记录尺寸和质量，新形状还要改 `package_model()` 或 `rings()`。只测件数用 `--suite height`，改 [conditions.py](supplementary/conditions.py) 的 `height_cases()`。改训练组合时再调整 `design()` 并检查训练与测试集合互斥。 |
| 物品顺序对比 | [scenarios.py](sim/scenarios.py) 的 `schedule()` 生成原序、逆序，实验结束后由 [review.py](supplementary/review.py) 的 `order_results()` 配对。物品列表不能进入策略。 |
| 主动复查和抗倾覆 | [placement.py](sim/placement.py) 的 `inspect_feeder()`、`inspect_support()` 控制补看和侧移。[balance.py](sim/balance.py) 的 `plan()` 选择落点，`_margins()` 计算各接触面的稳定裕度。 |
| 新的闭环观测 | 在 [policy.py](sim/policy.py) 的 `FeedbackPlacement.packet()` 取可测信号，在 `physical_features()` 做归一化。若输入长度变化，同步改 `OBS_DIM`，检查 M4 预留的最后三维。 |
| 新的闭环动作 | 在 [policy.py](sim/policy.py) 同步修改 `ACTION_DIM`、`Servo.select()` 和 `Servo.step()`。增加维度时还要检查 [sac.py](sim/sac.py) 的 `SACLearner` 和 `ActorSnapshot`，目前只接受 1、3、6 维动作。 |
| 新控制器或消融组 | 在 [evaluate.py](sim/evaluate.py) 的 `comparisons()` 加入对照，在 [rollout.py](sim/rollout.py) 的 `rollout()` 接入控制器。纯规则方法还要加入 `RULES`，新闭环学习方法检查 [policy.py](sim/policy.py) 的 `MODES` 和 [train.py](sim/train.py) 的 `train()`。 |
| 独立的 `--suite` 实验组 | 在 [main.py](main.py) 的 `arguments()` 增加选项，在 [evaluate.py](sim/evaluate.py) 的 `comparisons()` 指定测试集、方法和工况。使用 `fresh` 受扰工况时，保留 `m2_both` 作为配对参照，或同步修改 `paired()`。 |
| 新评分指标 | 在 [scoring.py](sim/scoring.py) 记录物理量，在 [evaluate.py](sim/evaluate.py) 的 `evaluate()` 写入逐次结果。要汇总中位数和有效作业数，再把字段加入 `METRICS`。失测填 `None`，保留失败作业。 |

下面两个例子可分别尝试，仓库默认配置保持不变。作业数按默认的三个种子计算。

<details>
<summary>例一 · 单独增加 250 ms 相机延迟，如何与 100 ms 基准配对？</summary>

1. 在 [conditions.py](supplementary/conditions.py) 的 `vision_cases()` 中把 `(150, 200)` 改为 `(150, 200, 250)`。保留从 `quiet` 复制的工况，仅改变 `delay_ms`。
2. 运行 `./run.sh --suite vision`，在 `paired.csv` 中比较 `delay_250` 和 `quiet`，再比较同一延迟下的两种方法。
3. 该改动会增加 192 次作业。同步更新 [test_experiment.py](tests/test_experiment.py) 的数量和 [test_conditions.py](tests/test_conditions.py) 的相机工况检查。

</details>

<details>
<summary>例二 · 增加“对中修正减半”的消融，怎样共用原来的 M2 权重？</summary>

1. 在 [registration.py](sim/registration.py) 的 `OPTIONS` 加入 `"half"`。在 `decision()` 中给它单独一条分支，令 `action = 0.5 * prior(obs)`。保持视觉配准、最终限幅和原有 `both` 分支不变。
2. 把 `"m2_half"` 加到 [evaluate.py](sim/evaluate.py) 顶部的 `ABLATION`，`comparisons()` 会自动包含这组对照。前缀 `m2` 让它与 `m2_both` 共用同一次训练的闭环策略。
3. 运行 `./run.sh --suite ablation`，比较两组的成塔率、脱指偏差和滑移。在 `paired.csv` 中，`pp` 的方向是 `m2_both` 减去对照组，单位为百分点。
4. 在 [test_registration.py](tests/test_registration.py) 的回放测试中加入 `"half"`，检查同一观测下配准量不变、对中动作减半。单独加此例会新增 288 个作业，`all` 总数变为 5,568。

</details>

**改完怎么检查**　运行 `.venv/bin/python -m unittest discover -s tests -q`。改输入或回报时，固定传感器记录，改变隐藏工况，确认策略输出和回报不变。增减实验组时，同步核对 [test_experiment.py](tests/test_experiment.py) 的作业数和配对断言。`--smoke` 每组只取一个工况，新增工况还要在正式运行的 `trials.csv` 中核对。

## 来源

模型来自 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda)（[Apache 2.0](assets/franka_emika_panda/LICENSE)）。算法参考 [Haarnoja 等，Soft Actor-Critic，2018](https://proceedings.mlr.press/v80/haarnoja18b.html)。
