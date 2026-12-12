# SteadyPlace 交接开发、下一步改进路线与 PPT 制作指南

本文档专为**接手本项目的同学**设计，涵盖三大实用板块：
1. **课程汇报 / 答辩 PPT 逐页制作蓝图**（9 页标准结构、现成图表视频索引、演讲要点与评委高频追问 Q&A）；
2. **下一步算法改进路线图**（针对现有实验暴露的 4 大真实物理瓶颈，给出具体可落地课题、预期收益与代码切入点）；
3. **代码二次开发地图与防真值泄漏自检清单**（附 2 个 Step-by-Step 实战修改示例）。

> **配套文档导航**：[返回项目主页](../README.md) · [核心方法与端到端流程详解](METHODS.md) · [七阶段实验演进与完整数据](../EXPERIMENTS.md) · [结果图表与 CSV 字段字典](../results/README.md) · [观测安全边界](../AGENTS.md)

---

## 目录

1. [第一部分：课程汇报与答辩 PPT 制作蓝图（9 页直接成稿）](#1-第一部分课程汇报与答辩-ppt-制作蓝图9-页直接成稿)
   - [9 页推荐幻灯片结构与素材映射](#11-9-页推荐幻灯片结构与素材映射)
   - [答辩评委高频追问与标准回答（Top 6 Q&A）](#12-答辩评委高频追问与标准回答top-6-qa)
2. [第二部分：下一步改进方向路线图（基于实验瓶颈）](#2-第二部分下一步改进方向路线图基于实验瓶颈)
3. [第三部分：代码交接地图与二次开发实战示例](#3-第三部分代码交接地图与二次开发实战示例)

---

## 1. 第一部分：课程汇报与答辩 PPT 制作蓝图（9 页直接成稿）

> **免安装提示**：制作 PPT 所需的全部高清实验图（[`results/figures/*.png`](../results/figures/)）、原速仿真对比视频（[`results/videos/*.mp4`](../results/videos/)）与汇总表格（[`results/*.csv`](../results/README.md)）均已保存在仓库中，直接下载即可排版。制表时请务必保留**评测工况、样本分母（如 `288` 或 `96`）与差值单位（`pp` 百分点）**。

### 1.1 9 页推荐幻灯片结构与素材映射

| 页码 | 建议页面标题 | 本页核心论点（一句话 Takeaway） | 推荐版式与直接引用的仓库素材 | 讲稿核心数字（精确可核查） |
|---:|---|---|---|---|
| **P1** | **问题定义：变速托盘上的异形包装在线叠放** | 放手瞬间平稳不等于成塔——整塔必须在撤手后独立扛过 **6 个完整往复加减速周期**。 | **左右双视频并排**：<br/>左放 [`P15_drawn_fail.mp4`](../results/videos/P15_drawn_fail.mp4)，右放 [`P15_reverse_pass.mp4`](../results/videos/P15_reverse_pass.mp4) | Panda 臂、5 种异形日常包装连续叠 4 件；托盘行程 `±105 mm`、周期 `1.75 s`；撤手后连续验证 `6` 个周期（每周期接触链保持 `≥99%`）。 |
| **P2** | **工位挑战与严格的真实传感器边界** | 全程仅靠带延迟/偏移的 `10 Hz` 单目 RGB 与 `500 Hz` 编码器，**零仿真真值泄漏**。 | **左系统边界图，右输入禁令表**：<br/>参考 [`METHODS.md` §1.2](METHODS.md#12-严格的传感器观测边界-agentsmd-simplacementpyport) | 相机 `960×600`、默认延迟 `100 ms`、外参随机偏移 `±8 mm`；未知层号、未知物体类别（共用匿名顶标）、未知托盘周期、无六维力传感器。 |
| **P3** | **核心方法流程：感知—复查—配准对中—接触控制** | 分层解耦架构：无先验运动外推 + 因果主动复查 + 几何落点修正 + 先验引导 SAC 与 500 Hz 计算力矩。 | **流程图 + 控制律公式**：<br/>直接复用 [`METHODS.md` §2.1](METHODS.md#21-全局数据流与模块调用链) 架构图与阻抗力矩公式 $a_{\mathrm{cmd}}=\ddot x_d+2\zeta\omega\dot e+\omega^2 e$ | 4 步自回归岭回归运动预测（`0.40 s` 超时保护）；`m2` 利用单臂标称模型预测残差 `Innovation` 感知外力冲击，每 `50 ms`（`20 Hz`）调阻抗。 |
| **P4** | **早期探索转折：为什么滑移压到 `0.83 mm` 还会倒？** | 堆叠闭环接触特征能压低瞬时滑移，但**相机偏移与偏心累积造成的“放偏”才是倒塔主因**。 | **演进对比表**：<br/>引用 [`EXPERIMENTS.md` 阶段一 & 阶段二](../EXPERIMENTS.md#阶段二引入强化学习接触控制与闭环物理特征消融-test--disturbed) | `test` 集上手工规则 `45.8% → 49.0%`；闭环 `m2` 滑移压至全组最低 `0.827 mm`（冻结动作掉 `3.47 pp`），但脱指偏差达 `6.653 mm`，继续加 `m3/m4` 反而退化至 `42.0%`。 |
| **P5** | **主线突破一：落点几何修正 vs 接触决策频率** | 料口配准 + 解析整塔对中使成塔率提升 **`+14.93 pp`**；对齐预算后单次与闭环表现相当。 | **左放大图 [`factorial.png`](../results/figures/factorial.png)，右放预算对齐表**：<br/>引用阶段三 & 阶段四 | `fresh / disturbed`（288 单）：`m2` `42.4% → m2_both 57.3%`（净增 43 单，95% CI `[+7.63, +24.31]`）；同 12,288 步更新预算下 `matched_both` 达 `58.3%`（差 `+1.04 pp`，CI 跨零）。 |
| **P6** | **主线突破二：视觉退化下的因果主动复查** | 观察位短等与托盘上方侧移 `65 mm` 窥视，将 `200 ms` 高延迟成塔率从 **`0%` 拉回 `59.4%`**。 | **整页主图 [`vision.png`](../results/figures/vision.png) + 底部边界提示框** | `delay_200`：`0.0% → 59.4% (+59.38 pp)`；丢帧 `1.5%/5%`：`+19.79 / +16.67 pp`；多因素 `shift`：`20.8% → 45.8% (+25.00 pp)`；`±12 mm` 固定标定偏移：`0.00 pp`（明确方法边界）。 |
| **P7** | **严谨消融与负向记录：为什么不选更复杂的上层 RL？** | 端到端学落点掉 `6.6 pp`，准静态多界面规划与 RL 残差微调未显著优于一行解析对中公式。 | **简洁对比表**：<br/>引用 [`EXPERIMENTS.md` 阶段五](../EXPERIMENTS.md#阶段五负向与次要探索学习落点整塔准静态规划与风险敏感微调-fresh--disturbed) | 相对 `m2_both (57.3%)`：`m2_learned 50.7% (-6.60 pp)`，`m2_balance 57.6% (+0.35 pp)`，`m2_residual 57.6%`，`m2_risk 56.3% (-1.04 pp)`，联用复查 `m2_guard 58.7% (+1.39 pp)`。 |
| **P8** | **倒塔机理深挖：撤手后时间线、顺序效应与运输速度** | `85.1%` 作业成功撤手，但 `27.8%` 倒于运输加减速；来料正反序可令成塔率 `0% ↔ 100%` 翻转。 | **左 [`withdrawal.png`](../results/figures/withdrawal.png)，右 [`orders.png`](../results/figures/orders.png)** | 80 单运输失败中 `35.0%`（28 单）在归位期就已失序；`1.2x` 提速使撤手合格组从 `67.3%` 暴跌至 `31.0% (-36.33 pp)`；15 组非对称包装中 `37.8%` 配对正反序成败翻转。 |
| **P9** | **系统能力边界与下一步改进路线** | 短脉冲腕部推力已被吸收，高层累积力臂（6 件 `7.3%`）与偏航朝向是下一代突破口。 | **左 [`height.png`](../results/figures/height.png)，右 [`timing.png`](../results/figures/timing.png) + 3 条改进卡片** | 叠放 2→4→6 件：`94.8% → 55.2% → 7.3%`；`1.2~3.6 N` 短脉冲下稳定在 `56%~58%`；下一步做**手腕偏航长轴对齐**与**低加速度相位择机落件**。 |

*(注：展示视频采用易于观众看清全局的旁侧镜头渲染，机器人控制器实际使用的是固定在 `(1.20, -0.04, 0.58) m` 的带标记单目工位相机视角；参考文献页可标注 [MuJoCo Menagerie Panda (Apache 2.0)](../assets/franka_emika_panda/LICENSE) 与 [Haarnoja et al., SAC, ICML 2018](https://proceedings.mlr.press/v80/haarnoja18b.html)。)*

---

### 1.2 答辩评委高频追问与标准回答（Top 6 Q&A）

1. **问：“为什么加入配准与对中（`m2_both`）后，脱指滑移反而从 `1.348 mm` 增加到了 `1.459 mm`，但成塔率却大幅提高了 `14.93 pp`？”**
   - **答**：因为 `slip_mm` 只测量脱指后 `0.20 s` 内上下两件的**局部相对滑动**，无法反映下层本身是否已经偏离托盘中心。未修正的 `m2` 顺着偏斜的下层往上放，局部贴合得很好（滑移小），但整座塔重心严重偏向一侧（脱指偏差 `5.030 mm`），托盘一换向就整体倾覆；`center` 主动把落点往托盘中心内拉最多 `2.55 mm`，落件瞬间与微微倾斜的下层顶面有轻微重整微滑（`+0.111 mm`），却换来了整塔联合重心居中，使撤手无支撑和运输倒塔合计减少了 43 单。
2. **问：“20 Hz 闭环阻抗 SAC（`m2`）比单次决策 SAC（`single/matched`）复杂得多，为什么对齐训练预算后 `matched_both (58.3%)` 和 `m2_both (57.3%)` 几乎一样？那闭环控制还有价值吗？”**
   - **答**：这是一个通过严格对齐 256 个随机受扰场景和 12,288 次更新才得出的重要实证结论。原因在于两套方案底层都共用了带托盘运动前馈的 **500 Hz 任务空间计算力矩控制器**，且 `matched` 使用了针对相对速度设计的解析动作先验，足以应对当前 `2.4~3.6 N` 量级的腕部扰动。同时，`m2` vs `m2_frozen (-3.47 pp)` 证明闭环阻抗调节本身确实有效，只是在当前任务中**落点几何误差（`+13~15 pp`）是一阶瓶颈**，接触控制频率是二阶因素。若未来面对持续接触外力或高刚度装配，闭环残差反馈的价值会进一步放大。
3. **问：“为什么 `200 ms` 相机延迟下 `m2_both` 成塔率直接是 `0.0%`，而 `m2_active` 能达到 `59.4%`，甚至比 `100 ms` 基准（`54.2%`）还略高几个点？”**
   - **答**：`m2_both` 的 `0%` 不是放歪了，而是**安全停机**——机械臂夹物同步移动到托盘上方需 `1.08 s`，期间手臂恰好挡住相机看塔顶的视线；当延迟达 `200 ms` 时，到达下降点时最后一次看见塔顶的图像年龄全部超过 `0.40 s` 安全阈值，触发 `BlindStop` 提前中止（中位用时仅 `11.10 s`）。`m2_active` 侧移 `65 mm` 让出视线后拿到了**刚拍下的新鲜无遮挡顶面观测**，比 `100 ms` 基准下“直接用运送前略旧一点但未满 `0.40 s` 的观测”还要新鲜，因此点估计略高（`59.4% vs 54.2%`，配对差 `+5.21 pp`，95% CI `[-8.33, +18.75]`，统计上与基准持平）。
4. **问：“既然有 `anchor` 料口视觉配准，为什么在 `bias_12`（`±12 mm` 固定相机偏移）工况下 `m2_both` 和 `m2_active` 都掉到了 `26.0%`？”**
   - **答**：源码 [`sim/registration.py:30`](../sim/registration.py) 中，为防止料口标签被部分遮挡产生的离群误检污染落点，`registration()` 设定了 `|bias| <= 10.0 mm` 的合法安装漂移安全门限！`bias_12` 故意施加了超出该门限的 `12 mm` 偏移，导致配准模块将其判定为异常值拒绝校正（实测脱指偏差 `12.34~12.47 mm`）；而主动复查重看多少帧，测到的固定标定偏差依然是 `12 mm`，所以两者同为 `26.0%`。这也提示下一步可通过双源几何校验安全放宽配准量程。
5. **问：“你们是如何从代码上保证强化学习没有偷偷利用托盘 `1.75 s` 周期、物体 ID 或层号作弊的？”**
   - **答**：有三道硬防线：① 物理隔离接口 `Port`（`sim/environment.py:72`）只传延迟队列送达的 RGB 像素与编码器角位移，所有包装贴完全相同的 `ID 2` 匿名 ArUco 码，力学控制器只加载无环境的裸臂模型 `build_model(arm_only=True)`；② 托盘运动由 `PredictiveTrayMotion` 从最近历史像素增量在线做 4 步岭回归拟合，在 `1.93 s` 非周期调制下照常工作；③ `tests/` 中有专门的**隐藏条件不变性回归测试**——固定传感器历史记录，强行篡改隐藏摩擦系数、真实速度、层号和库存，断言策略特征、动作与奖励逐比特完全不变。
6. **问：“为什么不用规则直接把宽底重的罐子排在下面、窄底酸奶杯排在上面？”**
   - **答**：当前工位是**单件顺序盲出料口（One-Pocket Feeder）**，每次只送出一件且桌面没有缓冲区，机械臂必须来一件叠一件，无法预知后续来料，因此 `P15` 原序与逆序展示了在无缓冲产线上固有物理稳定裕度的巨大差异；若未来产线允许增设一个桌面暂存位，结合我们的视觉底面轮廓提取 `bottom_chord` 即可实现在线重排。

---

## 2. 第二部分：下一步改进方向路线图（基于实验瓶颈）

根据阶段六与阶段七的定量诊断，主方案 `m2_both` 剩余 `42.7%`（`123/288`）失败由三部分构成：**撤手后运输倒塔 `27.8%`（80 单）**、**撤手时无有效支撑 `10.8%`（31 单）**、**视觉过期/不可见中止 `4.2%`（12 单）**；此外在极端工况下存在 **`bias_12` 大外参偏移退化** 与 **5~6 层高塔陡降**。据此按投入产出比排序推荐以下 5 个改进方向：

| 优先级 | 改进方向名称 | 针对哪项实测瓶颈 | 具体技术方案与物理依据 | 涉及修改文件与合规要点 |
|:---:|---|---|---|---|
| **P0** | **手腕偏航角长轴对齐**<br/>*(Active Yaw Alignment)* | 撤手后运输倒塔（`80/288`）与正反序敏感（如纸盒 `P07`） | 当前 [`sim/placement.py:163`](../sim/placement.py) 固定 `yaw = 0.0` 不转手腕。但长方体纸盒（`66×44 mm`）和椭圆皂盒（`70×48 mm`）长短轴相差 `22 mm`！利用 `TopReader` 已测出的顶标朝向 `square_yaw` 与 `ContourReader` 截面宽度，在 `follow` 段旋转手腕使**包装长边平行于托盘往复加速导轨（`y` 轴）**，可直接将沿轨支撑半宽从 `22~24 mm` 增至 `33~35 mm`（抗倾覆力矩上限提升约 `45%`）。 | 修改 `sim/placement.py` 与 `sim/contours.py`；仅用已送达 RGB 图像估计主轴方向，完全符合 [`AGENTS.md`](../AGENTS.md)。 |
| **P0** | **低加速度相位择机落件**<br/>*(Phase-Gated Touchdown)* | 归位期瞬间倒塔（80 单中有 **28 单在撤手后 `<1 s` 归位途中已失序**） | 当前到达 `above` 后立即执行 `descend/touch/open`，若开爪时刻恰好撞上托盘行程两端（`±105 mm`）的换向峰值加速度（`~1.65 m/s²`），刚脱指尚未完全贴稳的包装极易倾覆。利用 `PredictiveTrayMotion` 已外推的短期加速度预测曲线，当预测触地/开爪处于高加速度幅值窗口时，在安全高度跟随等待 `0.1~0.3 s`，**选在托盘过平衡位置（加速度过零）窗口着陆开爪**。 | 修改 `sim/placement.py` 或作为 `single/m2` 的前置等待动作；**注意不可硬编码 `1.75 s` 周期**，只从在线多项式导数判断相位。 |
| **P1** | **宽量程双源外参在线配准**<br/>*(Wide-Range Registration)* | `vision / bias_12` 成塔率跌至 `26.0%` | 当前 [`sim/registration.py:30`](../sim/registration.py) 将 `abs(bias) > 10 mm` 硬截断判为无效。可联合 ① 空料口固定地标 `POCKET` 测量偏差与 ② 夹持抬升段 `grip_offset`（手内标签与 500 Hz 编码器 `TCP` 的系统性残差均值）做交叉一致性验证，在双源吻合时安全将配准门限扩展至 `±25 mm`，并在 `lift` 段微调停顿姿态提高 `seen` 命中率。 | 修改 `sim/registration.py:registration()`，同步在 `tests/test_registration.py` 增加大偏移与遮挡离群点区分测试。 |
| **P1** | **高塔视场居中复查与高度连续刚度缩放** | `--suite height` 5 件 `27.1%`、6 件 `7.3%` | 5~6 件时塔高近 `0.40 m`，托盘行至导轨两端时塔顶超出相机上视场边缘（`nominal_visible=False`），且高层挠度放大接触冲击。① 在 `inspect_support` 补看时优先等待托盘位移 $\lvert y_{\text{tray}}\rvert < 40\text{ mm}$（视场中央）采样；② 根据**视觉实测高度 $z_{\text{support}}$ 的平滑连续函数**降低末段接近速度与初始法向刚度。 | 修改 `sim/placement.py` 与 `sim/policy.py`；**严禁按高度区间离散反推“第几层”分派独立控制器**（违反 [`AGENTS.md`](../AGENTS.md) 第 3 条）。 |
| **P2** | **动力学冲量感知的整塔规划**<br/>*(Beyond Quasi-Static CoP)* | `m2_balance` 较解析对中仅 `+0.35 pp` | 现有 [`sim/balance.py`](../sim/balance.py) 采用准静态 $\Delta y \approx h\lvert a\rvert / g$，忽略了上下层接触弹性（`solref`）引发的摇摆共振频率与摩擦锥滑移耦合。可利用已观测的塔顶随托盘加减速的横向微摆动幅值（`visible_offsets` 斜率与相位差）在线辨识整塔等效摆动柔度，主动避开倾覆侧。 | 修改 `sim/balance.py` 与 `sim/placement.py:visible_offsets()`。 |

---

## 3. 第三部分：代码交接地图与二次开发实战示例

### 3.1 核心模块职责与修改入口速查表

| 开发需求 | 首要阅读与修改文件 | 关键函数 / 类 | 必查联动项 |
|---|---|---|---|
| 调整训练轮数、种子、并行度 | [`config.json`](../config.json), [`main.py`](../main.py), [`sim/train.py`](../sim/train.py) | `arguments()`, `train()` | 对照组与实验组必须保持相同的 `seeds` 与梯度更新预算 |
| 修改包装尺寸形状或新增物品 | [`sim/model.py`](../sim/model.py), [`sim/scenarios.py`](../sim/scenarios.py) | `CATALOG`, `rings()`, `design()` | 运行 `check_splits()` 确保训练与测试包装多重集严格零交集 |
| 新增测试扰动、延迟或推力工况 | [`sim/scenarios.py`](../sim/scenarios.py), [`supplementary/conditions.py`](../supplementary/conditions.py) | `scenario()`, `vision_cases()`, `timing_cases()` | 测试参数只能留在 `plant` 侧，严禁穿过 `Port` 进入控制器 |
| 改进单目检测、运动预测或轮廓 | [`sim/vision.py`](../sim/vision.py), [`sim/contours.py`](../sim/contours.py) | `TopReader`, `PredictiveTrayMotion`, `footprint()` | 只能读取 `stamp <= now` 的已送达帧；保留 `0.40 s` 过期保护 |
| 改进主动复查或偏航/择机放置 | [`sim/placement.py`](../sim/placement.py) | `PackageCentering.inspect_support()`, `pickup_and_place()` | 所有等待或绕行必须通过 `port.move()` 真实推进物理仿真并计入 `work_s` |
| 改进配准、对中或抗倾覆落点 | [`sim/registration.py`](../sim/registration.py), [`sim/balance.py`](../sim/balance.py) | `registration()`, `prior()`, `decision()`, `plan()` | 保持 `Guidance.verify()` 从传感器快照确定性回放完全一致 |
| 修改 SAC 状态、动作、先验或奖励 | [`sim/single.py`](../sim/single.py), [`sim/policy.py`](../sim/policy.py), [`sim/sac.py`](../sim/sac.py) | `physical_features()`, `Servo`, `optical_fit()`, `SACLearner` | `ActorSnapshot` 当前校验动作维度 `action_dim in (1, 3, 6)`；改维度需同步更新 |
| 注册新方法或新增 `--suite` | [`main.py`](../main.py), [`sim/evaluate.py`](../sim/evaluate.py), [`sim/rollout.py`](../sim/rollout.py) | `comparisons()`, `rollout()`, `paired()` | 纯规则方法需加入 `RULES`（仅跑 `seed=0`）；核对 `tests/test_experiment.py` 作业总数断言 |

### 3.2 两个 Step-by-Step 实战扩展示例

#### 实战例一：新增“250 ms 极端相机延迟”工况并与 100 ms 基准做配对检验

1. 打开 [`supplementary/conditions.py`](../supplementary/conditions.py)，在 `vision_cases()` 中将 `for ms in (150, 200):` 扩展为 `for ms in (150, 200, 250):`（仅修改植物端 `case["plant"]["delay_ms"]`，其余条件均从 `quiet` 深拷贝以保证严格配对）。
2. 若已有基础权重 `runs/base`，直接执行：
   ```bash
   ./run.sh --suite vision --weights runs/base
   ```
   无需重新训练任何网络即可完成评测（新增 `2 种方法 × 32 顺序 × 3 种子 = 192` 单，`vision` 总作业数由 `1,536` 增至 `1,728`）。
3. 在生成的 `paired.csv` 中查看两类配对行：① `condition=delay_250, method=m2_active, baseline=m2_both`（该延迟下主动复查的净增益）；② `condition=m2_active, method=delay_250, baseline=quiet`（250 ms 相对 100 ms 基准的性能衰减）。
4. 若准备合入主分支，同步更新 [`tests/test_experiment.py`](../tests/test_experiment.py) 中 `"vision"` 的预期作业数与 [`tests/test_conditions.py`](../tests/test_conditions.py) 的工况列表断言。

#### 实战例二：新增一个零训练成本的“强对中（回拉 50%）”消融组 `m2_strong`

1. 在 [`sim/registration.py`](../sim/registration.py) 顶部的 `OPTIONS` 元组中加入 `"strong"`；在 `decision()` 中增加分支，令向内修正系数由 `0.35` 改为 `0.50`（保留 `anchor` 配准与 `±18 mm` 总限幅不变）。
2. 在 [`sim/evaluate.py`](../sim/evaluate.py) 的 `ABLATION`（或自定义套件）中加入 `"m2_strong"`。由于前缀是 `m2_`，`train.py` 与 `rollout.py` 会自动识别并**直接共享同种子的 `m2` 闭环接触权重**，无需任何额外训练。
3. 运行 `./run.sh --suite ablation --weights runs/base`，在输出目录的 `summary.csv` 与 `paired.csv` 中对比 `m2_strong` 与 `m2_both` 的成塔率、脱指偏差 `off_mm` 及短时滑移 `slip_mm`。
4. 在 [`tests/test_registration.py`](../tests/test_registration.py) 中把 `"strong"` 加入传感器确定性重放与隐藏变量扰动测试。

### 3.3 提交代码或汇报结果前的 4 步自检清单

1. **跑通全量单元测试**：
   ```bash
   .venv/bin/python -m unittest discover -s tests -q
   ```
   确保全部 44+ 项测试为 `OK`。
2. **防真值泄漏回归检查（遵守 [`AGENTS.md`](../AGENTS.md)）**：若新增了任何观测特征、复查触发条件或训练奖励，务必仿照 `tests/test_balance.py` / `tests/test_policy.py` 编写不变性测试——**在保持已送达传感器序列完全一致的前提下，改变隐藏摩擦系数、真实托盘相位/速度、当前层号与剩余库存，断言策略输出动作与奖励值逐比特不变**。
3. **核对回放自洽性**：`sim/rollout.py` 在每次训练和评测结束时会自动调用 `verify_actions()`、`verify_records()` 与 `guide.verify()`，若抛异常说明策略内部存在依赖隐藏状态或非确定性副作用的 Bug，切勿注释跳过。
4. **正式数据三核对**：检查输出目录 `config.json` 中 `"smoke": false`、三个种子 `[419, 793, 1259]` 齐全，且 `trials.csv` 行数与预期配对分母严格吻合。
