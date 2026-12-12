# SteadyPlace 核心方法与端到端控制流程详解

本文档面向项目交接、算法深读与二次开发，完整拆解 **SteadyPlace（变速输送托盘上的在线视觉叠放）** 的物理工位假设、传感器隔离边界、单件抓取—叠放—验证状态机，以及四大核心算法模块的数学公式、阈值参数与源码实现位置。

> **快速导航**：[返回项目主页](../README.md) · [实验演进与完整结果](../EXPERIMENTS.md) · [交接改进与 PPT 指南](HANDOFF_AND_PPT.md) · [结果数据字典](../results/README.md) · [观测安全边界](../AGENTS.md)

---

## 目录

1. [工位物理建模与严格观测边界](#1-工位物理建模与严格观测边界)
2. [端到端作业与单件放置状态机流程](#2-端到端作业与单件放置状态机流程)
3. [模块一：单目视觉感知与无先验托盘运动外推](#3-模块一单目视觉感知与无先验托盘运动外推)
4. [模块二：因果触发的主动视觉复查 (`m2_active`)](#4-模块二因果触发的主动视觉复查-m2_active)
5. [模块三：落点几何修正与多界面抗倾覆规划](#5-模块三落点几何修正与多界面抗倾覆规划)
6. [模块四：先验引导 SAC 接触控制与 500 Hz 计算力矩](#6-模块四先验引导-sac-接触控制与-500-hz-计算力矩)
7. [独立物理评分与终态分叉验证机制](#7-独立物理评分与终态分叉验证机制)

---

## 1. 工位物理建模与严格观测边界

### 1.1 物理工位与五类异形包装 (`sim/model.py`, `sim/environment.py`)

在 MuJoCo 物理仿真（底层动力学步长 `0.5 ms` / `2000 Hz`，开启多点连续碰撞检测 `mjENBL_MULTICCD`）中，工位由以下三部分组成：

- **机械臂与夹爪**：7 自由度力矩受控 Franka Emika Panda 机械臂（关节力矩上限 `[87, 87, 87, 87, 12, 12, 12] N·m`，伺服控制周期 `2 ms` / `500 Hz`），配平行夹爪（张开指令 `OPEN = 255.0`，夹持指令 `HOLD = 118.0`）。工位存在轻微标定未建模误差：机械臂基座沿导轨方向（`y` 轴）有 `±1.0 mm` 安装偏移，半数工位夹爪存在 `20 ms` 指令传输延迟。
- **单件料口（One-Pocket Feeder）**：位于固定桌面坐标 `(0.540, -0.176, 0.120) m`。料口每次仅送出一件待抓包装（带 `±1.5 mm` 水平随机偏置）；仅当当前物品被抓离料口中心超过 `46 mm` 且完成回撤（`retract`）后，料口才会补入下一件。全部 4 件取空后，料口底面露出固定的 `EMPTY` 视觉标记。
- **往复变速输送托盘（Reciprocating Conveyor Tray）**：标称中心 `(0.520, 0.180, 0.120) m`，沿 `y` 轴导轨做大振幅往复运动（振幅 `TRAVEL = ±105 mm`，标称周期 `1.75 s`，峰值速度约 `0.377 m/s`，峰值加速度约 `1.35 m/s²`）。在随机训练工况（`train`）与分布外综合扰动工况（`shift`）下，托盘周期在 `[1.74, 2.14] s`（`shift` 为 `1.93 s`）内变化，并叠加非平稳相位调制 $\theta(t) = \omega t + \phi_0 + A_m \sin(\omega_m t + \phi_m)$。

工位待叠放物品从 **5 类几何与质量差异显著的日常异形包装**（`CATALOG`）中有放回抽取 4 件（训练集与测试集的 4 件多重集组合**严格互斥**，见 `sim/scenarios.py:design()`）：

| 包装代号 | 中文名 | 几何类型 (`kind`) | 外廓尺寸 `宽(x) × 深(y) × 高(z)` | 质量 | 接触面几何特性（为何叠放顺序高度敏感） |
|---|---|---|---|---:|---|
| `carton` | 小纸盒 | 长方体 `box` | `66 × 44 × 38 mm` | `55 g` | 质量最轻，沿轨方向深度仅 `44 mm`（半宽 `22 mm`） |
| `tin` | 圆形茶叶罐 | 圆柱体 `cylinder` | `58 × 58 × 52 mm` | `105 g` | 上下底等宽对称（半径 `29 mm`），承托面较稳健 |
| `soap_case` | 椭圆皂盒 | 椭圆柱 `oval` | `70 × 48 × 34 mm` | `72 g` | 最矮，椭圆截面沿轨半宽 `24 mm` |
| `spice_jar` | 窄盖调料罐 | 缩口瓶肩 `shoulder` | `58 × 58 × 72 mm` | `125 g` | **最高最重**；底部半径 `29 mm`，但 48% 高度以上收缩为**半径 `24.5 mm` 的窄顶盖**，对上层承托面积骤减 |
| `yogurt_cup` | 带盖酸奶杯 | 倒圆台 `frustum` | `64 × 64 × 56 mm` | `110 g` | **上宽下窄**：顶盖半径 `32 mm`，但**底面半径仅 `21.0 mm`**，在加速托盘上自身抗倾覆力臂最窄 |

### 1.2 严格的传感器观测边界 (`AGENTS.md`, `sim/placement.py:Port`)

本项目在架构层面通过 `PackageCell.sensor_port()` 实施硬隔离，**所有规则策略、强化学习策略、状态估计器与训练奖励函数只能访问已送达的传感器信号**，严禁任何形式的仿真真值泄漏：

| 维度 | 允许控制器与训练奖励使用的可测信号 | 严禁进入决策、特征、奖励或终止逻辑的隐藏真值 |
|---|---|---|
| **视觉通道** | `10 Hz` 固定单目 RGB 图像（`960×600`）及其曝光时间戳 `stamp`；图像经延迟队列（默认 `100 ms` 延迟、`0.5 px` 抖动、`±8 mm` 相机沿轨安装偏移，测试含丢帧与更高延迟）送达后才可见 | 未送达的未来帧、真实相机外参偏移量、遮挡期间的真实物体三维位姿 |
| **本体通道** | `500 Hz` 关节位置/速度编码器 `(q, dq)`、控制器时钟 `now`、已发出的历史控制指令、以及由**无环境单臂标称模型** `EncoderArm` (`arm_only=True`) 解算的末端正运动学（FK）与动力学预测 | 真实工位 `MjModel/MjData`、真实负载质量/质心偏移、夹爪通信延迟、腕部外部推力波形与接触力传感器真值 |
| **任务先验** | 相机标称内外参、固定工位与料口标定位置、ArUco 标签公称边长、包装公称质量区间 `[40, 160] g`；**每件放置调用完全相同的策略** | 当前是第几层、剩余库存件数、包装类别 ID（所有包装贴相同的匿名顶面标签 `ID 2`）、托盘真实周期 `1.75 s` 或正弦运动公式、接触摩擦系数、场景随机种子 |

---

## 2. 端到端作业与单件放置状态机流程

### 2.1 全局数据流与模块调用链

```mermaid
flowchart TD
    subgraph Plant["物理工位与传感器渲染 (sim/environment.py, sim/camera.py)"]
        MJ["MuJoCo 2000 Hz 物理引擎<br/>变速托盘 + 异形包装 + 腕部扰动推力"]
        CAM["10 Hz 单目 RGB 相机<br/>延迟队列 (100~200 ms) + 丢帧 + 安装偏移"]
        ENC["500 Hz 关节编码器 (q, dq)"]
        MJ --> CAM
        MJ --> ENC
    end

    subgraph Perception["因果感知与运动估计 (sim/vision.py, sim/contours.py)"]
        READ["TopReader / ContourReader<br/>ArUco 亚像素交点 + PnP + 上下边缘轮廓"]
        MOT["PredictiveTrayMotion<br/>4步自回归岭回归 + 四次多项式运动外推"]
        VIS["TopVision 多帧融合<br/>料口状态 / 承托面高度与散度 / 手内抓取偏差"]
        CAM --> READ --> VIS
        READ --> MOT
    end

    subgraph Planning["主动复查与落点几何修正 (sim/placement.py, sim/registration.py, sim/balance.py)"]
        ACT["主动视觉复查 (m2_active)<br/>观察位等待 ≤3×0.1s / 托盘上方侧移 65mm 窥视"]
        REG["几何落点决策 (Guidance)<br/>anchor 料口配准 + center 解析对中 / balance 整塔裕度"]
        VIS --> ACT --> REG
        MOT --> REG
    end

    subgraph Control["分层接触控制 (sim/single.py, sim/policy.py, sim/control.py)"]
        SAC1["单次 SAC (single / matched)<br/>下降前 1 次输出 3 维接触参数"]
        SAC2["闭环 SAC (m2, 20 Hz)<br/>结合动力学残差 Innovation 输出 6 维阻抗/轨迹参数"]
        TRQ["EncoderArm 500 Hz 任务空间计算力矩<br/>标称单臂动力学 + 托盘前馈 + 零空间阻尼"]
        REG --> SAC1 --> TRQ
        REG --> SAC2 --> TRQ
        ENC --> SAC2
        ENC --> TRQ
        TRQ -->|"7轴关节力矩 + 夹爪指令"| MJ
    end

    subgraph Eval["事后独立物理评分 (sim/scoring.py, supplementary/transport.py)"]
        VER["机械臂归位停稳后<br/>连续 6 个托盘往复周期稳定性验证 & 运输分叉测试"]
        MJ -.->|"仅评测阶段读取，严禁回传策略"| VER
    end
```

### 2.2 单件抓取与叠放 11 段状态机 (`sim/placement.py:PackageCentering`)

整单入口 `place_until_empty()` 启动后，机械臂先移至不遮挡相机的安全观察位 `INSPECT = (0.415, -0.065, 0.415) m`（`inspect 0.82 s` + `observe 0.36 s`），随后循环执行完全一致的 `pickup_and_place()` 状态机，直至视觉连续 3 帧确认料口已空（抛出 `EndJob` → `stop = "visible_empty"`）：

| 序号 | 阶段名称 (`stage`) | 目标位置 / 关键动作 | 持续时长 | 托盘跟随 `follow` | 控制器接管逻辑 |
|---:|---|---|---:|:---:|---|
| 0 | `inspect_feeder` | 读取料口状态与当前托盘承托面；若为空则正常结单 | `0 s`（`active` 最多补等 `3×0.10 s`） | 否 | 失测时抛 `BlindStop` 安全停机 |
| 1 | `approach`（预接近） | 移至料口待抓物品正上方 `+83 mm` 处 | `0.78 s` | 否 | 常规高刚度（`1000`）五次多项式跟踪 |
| 2 | `approach`（下探） | 下降至由视觉顶面高度推算的物品几何中心 `source` | `0.56 s` | 否 | 常规高刚度跟踪 |
| 3 | `grip`（闭合夹爪） | 保持位姿，夹爪指令切至 `HOLD = 118.0` | `0.32 s` | 否 | 记录 `since = now + 0.10 s` 供后续测抓取偏差 |
| 4 | `lift`（垂直抬升） | 抬升至安全高度 `max(0.27 m, above_z)`，开启 `85 g` 标称负载补偿 | `0.60 s` | 否 | 抬升完毕后尝试用无遮挡帧刷新一次承托面 |
| 5 | `follow`（同步切入） | 平滑汇入运动托盘承托面上方 `+84 mm`（`above`）并同步沿轨速度 | `1.08 s` | **是** | 坐标系权重由固定系五次平滑过渡至托盘移动系 |
| 5+ | `inspect_support` | 检查脱离机械臂遮挡后的最新承托面；`active` 在过期时侧移 `-65 mm` 补看 | `0 s` 或 `0.82 s` | **是** | `alignment()` 拒绝超过 `0.40 s` 的过期承托/运动估计 |
| 6 | `descend`（接近承托面） | 对齐修正后的水平落点 `xy`，下降至目标放置位上方 `+23 mm` | `0.47 s` | **是** | 进入腕部扰动观测区间，启动 `Innovation` 残差滤波 |
| 7 | `touch`（末段触地） | 从 `+23 mm` 降至 `+8 mm` 再完成最后 `8 mm` 接触着陆（腕部推力从本段起点计时） | 总预算 `0.80 s` | **是** | `single` 选一次末段时长 `tail_s`；`m2` 以 `20 Hz` 闭环调节阻抗与参考间隙 |
| 8 | `settle`（接触驻留） | 维持目标放置位吸收冲击 | `0.14 s`（`m2` 为 `0.04 s`） | **是** | `soft=True` 降低竖直刚度（或由 `m2` `Servo` 控制） |
| 9 | `open`（卸载开爪） | 平滑张开夹爪并卸除负载前馈；`single` 叠加沿轨速度微调，`m2` 平滑消退水平偏置 | `0.24 s`（`m2` 为 `0.34 s`） | **是** | 确保手指脱离时不拖拽已落稳的包装 |
| 10 | `retract`（垂直脱离） | 保持托盘同步跟随，垂直抽离至 `above`（`+84 mm`） | `0.55 s` | **是** | 脱离瞬间独立评分器检查下层法向承托力 |
| 11 | `inspect` + `observe` | 退回固定观察位 `INSPECT` 并停留曝光，观察落稳后的新塔顶与料口 | `0.72 s + 0.32 s` | 否 | 采集开爪后 `0.50~1.80 s` 视觉帧计算训练奖励 |

此外，`place_until_empty()` 设有两道防死锁保护：若连续 `22.0 s` 观测到的承托面高度变化不超过 `15 mm`，以 `visual_no_progress` 退出；若总作业时长超过 `300.0 s`，触发 `equipment_timeout` 退出。

---

## 3. 模块一：单目视觉感知与无先验托盘运动外推

源码位于 [`sim/calibration.py`](../sim/calibration.py)、[`sim/vision.py`](../sim/vision.py) 与 [`sim/contours.py`](../sim/contours.py)。

### 3.1 四类被动视觉标记与亚像素边缘交点精化 (`TopReader`)

工位侧面偏上方固定一台单目相机（标称光心 `EYE = (1.20, -0.04, 0.58) m`，注视点 `LOOK_AT = (0.50, 0.00, 0.18) m`，垂直视场角 `FOV_Y = 35°`，分辨率 `960 × 600`），仅识别 `DICT_4X4_50` 字典中的 4 类被动印刷标签：

- `ID 0`（`TRAY_LABEL`，边长 `33 mm`）：贴于托盘朝向相机的侧壁已知平面 $x = 0.52 + 0.11112\text{ m}$ 上，通过单目射线—平面交点（`rays_at_plane`）直接换算托盘当前沿轨位移 `displacement`。
- `ID 2`（`TOP`，边长 `26 mm`）：**所有包装顶面共用的匿名标签**。经 `cv2.solvePnP(..., SOLVEPNP_IPPE_SQUARE)` 解算三维顶面中心 `top` 与四重对称偏航角 `square_yaw`（过滤法向倾角过大 `rot[2,2] < 0.65` 的误检）。若顶面中心落在料口半径 `42 mm` 内，则记入待抓物观测 `feeder`。
- `ID 3`（`BARE`，边长 `35 mm`）：印在托盘顶面放置垫中心，未被首件物品遮挡时指示空托盘可用。
- `ID 4`（`EMPTY`，边长 `35 mm`）：印在单件料口底面，用于确认料口已抓空，同时通过射线与已知料口底面高度求交测得光学中心 `pocket_y`，供 `anchor` 模块在线估计相机安装偏移。

**亚像素直线交点精化 (`refine_border`)**：由于斜视角下 ArUco 默认角点微调易受透视模糊影响导致单目深度与高度跳变，`refine_border()` 在每条候选边 `[0.15, 0.85]` 区间均匀布设 19 条法向采样线（跨度 `±2.2 px`），定位黑白阶跃中点并用最小二乘拟合四条边界直线，最后两两求交还原精确角点（若对比度不足或交点偏离超 `2.5 px` 则安全回退原角点）。

### 3.2 无周期先验的托盘运动预测 (`LocalTrayMotion` & `PredictiveTrayMotion`)

控制器**不知道托盘周期为 `1.75 s`，也不假设正弦轨迹**，仅从已送达的 `(曝光时间 stamp, 托盘位移 displacement)` 序列实时外推当前时刻 `now` 的位置、速度与加速度：

1. **冷启动局部多项式 (`LocalTrayMotion`)**：维护最近 `6` 帧有效测量，只要帧间断档不超过 `max_age_s = 0.40 s`，即以最新曝光时刻为原点拟合 3 次多项式并外推至 `now`。一旦最新有效帧距今超过 `0.40 s`（例如严重丢帧或长延迟），立即抛出 `TrackingLost("tray_motion_unobservable")` 拒绝盲目跟随。
2. **在线自回归局部增量预测 (`PredictiveTrayMotion`)**：当历史缓存累积达 `14~32` 帧时：
   - 取中位帧间隔 $\Delta t$ 将历史位移线性插值到等距时间网格，求相邻位移增量序列 $\delta_k = y_k - y_{k-1}$；
   - 构造长度为 4 的滑动窗口特征 $\mathbf{u}_k = [\delta_{k-3}, \delta_{k-2}, \delta_{k-1}, \delta_k]^\top$ 预测下一步增量 $\delta_{k+1}$，采用**偏向持续运动先验** $\mathbf{w}_0 = [0, 0, 0, 1]^\top$ 的岭回归（正则系数 $\lambda = N_{\text{win}} \cdot (10^{-3})^2$）闭式求解局部线性预测权重：
     $$\mathbf{w} = \left(\mathbf{U}_c^\top \mathbf{U}_c + \lambda \mathbf{I}_4\right)^{-1}\left(\mathbf{U}_c^\top (\mathbf{v} - \bar{v}) + \lambda \mathbf{w}_0\right)$$
   - 从最新曝光时刻起**仅基于历史观测向前滚动自回归预测 5 个未来步节点**，连同过去 3 个真实节点共 8 个点拟合 4 次平滑多项式，从而在补偿 `100~200 ms` 相机传输延迟的同时，适应变速调制周期而无相位滞后。

### 3.3 承托面、抓取偏差与上下边缘轮廓融合 (`TopVision`, `ContourReader`)

- **承托面融合 (`TopVision.surface`)**：筛选最近 `0.40 s` 内同时测得托盘位移的帧，将可见顶面坐标转换至**托盘局部坐标系** $\mathbf{p}_{\text{rel}} = [x - x_{\text{tray}}, y - y_{\text{tray}}(t), z]^\top$；若开启 `exclude_gripper=True`，利用曝光时刻同步记录的机械臂末端位姿剔除距手中持物顶面 `40 mm` 内的自身标签。取距最高可见面 `20 mm` 内的至少 `2` 帧求中位数作为承托面中心 `center`，并以中位径向偏差 `scatter` 度量观测噪声。
- **手内抓取偏差 (`TopVision.grip_offset`)**：夹爪闭合抬升 `0.10 s` 后，在 `1.2 s` 窗口内匹配靠近 `TCP`（`< 29 mm`）的可见顶面标签，变换到腕部局部系求中位数并限幅在 `±12 mm` 内，返回 `(grip_xyz, seen)`。若因视角遮挡未观测到手中标签，则 `seen = False`、返回零向量。
- **接触轮廓区间提取 (`sim/contours.py:footprint`)**：供 `m3/m4` 特征与 `balance` 整塔规划使用。对已置承托面（`top_chord`），在顶面平面沿导轨两侧投射 `x ∈ {-5, 0, +5} mm` 三条扫描线，跳过标签白边静区后检测材质色彩阶跃边缘；对待抓料口物品（`bottom_chord`），在相机侧低处采样材质种子点，转入 `CIE Lab` 颜色空间并结合料口两侧桌面背景自适应阈值做连通域分割，提取下缘接触桌面轮廓点并利用中心对称凸包估算保守底面半宽（内缩 `4 mm` 安全余量，要求至少 `2` 帧极差 `≤ 8 mm` 方可采信，否则保留 `None` 未知状态）。

---

## 4. 模块二：因果触发的主动视觉复查 (`m2_active`)

源码位于 [`sim/placement.py`](../sim/placement.py) 的 `PackageCentering.inspect_feeder()` 与 `inspect_support()`。

### 4.1 为什么常规策略在高延迟与丢帧下会崩溃？

在 `pickup_and_place()` 中，机械臂在 `lift` 后需耗时 `1.08 s` 执行 `follow` 移动至托盘承托面上方 `+84 mm` 处。在此期间，机械臂末端与手中持有的包装恰好位于固定相机与塔顶承托面之间，极易遮挡塔顶标签；一旦相机延迟升至 `200 ms` 或发生随机丢帧，到达下降决策点时最后一次无遮挡承托面观测的年龄 `now - support.stamp` 就会超过 `0.40 s` 安全上限，导致常规策略 `m2_both` 触发 `BlindStop("support_observation_expired")` 提前停机（`200 ms` 延迟下 96 单全军覆没，中位停机工时仅 `11.10 s`）。

### 4.2 两阶段因果主动复查逻辑

`m2_active`（以及联用整塔规划的 `m2_guard`）**完全复用 `m2` 的神经网络权重，不读取任何额外信息**，仅在观测缺失或过期时插入两类受限的主动恢复动作：

1. **观察位驻留补看 (`inspect_feeder`)**：当机械臂位于 `INSPECT` 观察位，若尚未凑齐确认料口状态或托盘承托面所需的多帧有效图像，最多额外原地执行 `3` 次 `0.10 s` 的 `observe` 等待新帧送达（合计最多检查 4 次）；若仍不可见再安全报 `BlindStop`。
2. **托盘上方同步侧移窥视 (`inspect_support`)**：当机械臂完成 `follow` 到达承托面上方 `above` 时，若排除夹爪后未能看到新鲜承托面且旧观测年龄已超过 `0.40 s`：
   - 机械臂**保持托盘沿轨跟随 (`follow=True`) 与夹持状态**，在当前安全高度向远离相机的 `-x` 方向平移 `65 mm`（目标 `peek = above + [-0.065, 0, 0]`），依次执行：
     - 移出让出视线：`0.34 s`
     - 侧位驻留等待新帧曝光并穿过延迟队列送达：`0.18 s`
     - 移回原下降准备点 `above`：`0.30 s`
   - 每段结束后立即尝试刷新 `surface(..., exclude_gripper=True)`。返回 `above` 后仍由统一的 `alignment()` 严格核验时效：刷新成功则正常下降放置，刷新仍失败则安全停机。所有复查耗时如实计入作业工时 `work_s`。

---

## 5. 模块三：落点几何修正与多界面抗倾覆规划

源码位于 [`sim/registration.py`](../sim/registration.py) 与 [`sim/balance.py`](../sim/balance.py)。

每次进入下降段前，上层几何模块基于当前已送达传感器快照 `witness` 计算沿导轨方向（`y` 轴）的最终目标落点（相对托盘基准中心，硬限幅为 `±18 mm`）：

$$
y_{\mathrm{target}} = \operatorname{clip}\!\left(y_{\mathrm{support}} - g_y - c_{\mathrm{anchor}} + \Delta y_{\mathrm{offset}},\ -0.018,\ +0.018\right)
$$

其中 $y_{\mathrm{support}}$ 为视觉测得的当前承托面中心沿轨坐标，$g_y$ 为手内抓取沿轨偏差（未见时为 $0$），$c_{\mathrm{anchor}}$ 为料口视觉配准修正量，$\Delta y_{\mathrm{offset}} \in [-3\text{ mm}, +3\text{ mm}]$ 为整塔对中或抗倾覆规划偏移量。

### 5.1 料口视觉配准 (`anchor`) 与防双重校正准则

当相机存在未知的沿轨外参安装偏移 $b_{\mathrm{cam}}$ 时，视觉测得的托盘承托面与物品位置都会系统性偏离真实物理位置。`registration()` 利用每次取空或间隙可见的**世界系已知固定地标——空料口底面标签 `POCKET`** 在线估计该偏移：

- **筛选与鲁棒门限**：收集最近 `0.80 s` 内所有检测到 `EMPTY` 标签的帧；要求有效帧数 `≥ 3` 且最新一帧年龄 `≤ 0.40 s`。取各帧测量值与标称位置 `POCKET.center[1]` 之差的中位数作为 $\hat{b}$；若 $|\hat{b}| > 10\text{ mm}$（超出合理安装漂移范围，如 `bias_12` 工况）或中位绝对偏差 $\operatorname{MAD} > 1.5\text{ mm}$，则判定配准无效（`valid = False`，返回 $0$）。
- **关键防双重校正逻辑 (`used = valid and not seen`)**：
  - 若机械臂在抬升途中**没有看清手内物品**（`seen = False`，$g_y = 0$），手内物品依靠机械臂编码器按固定标定料口抓取（位于真实世界系），而承托面 $y_{\mathrm{support}}$ 是在偏移后的相机系测得的，含有误差 $+\hat{b}$，此时必须扣除 $c_{\mathrm{anchor}} = \hat{b}$！
  - 若机械臂在抬升途中**已经直接看清了手内物品**（`seen = True`），则手内偏差 $g_y$ 与承托面 $y_{\mathrm{support}}$ **是在同一个偏移后的相机坐标系下测得的**，相减 $y_{\mathrm{support}} - g_y$ 时相机平移偏移已经自然抵消！此时若再扣除 $\hat{b}$ 反而会人为引入一倍反向误差，因此代码中明确规定 `seen = True` 时跳过配准（`correction = 0.0`）。
- **闭环状态对齐 (`GuidedFeedback.packet`)**：当 `m2` 闭环策略启用配准时，`GuidedFeedback` 同步将 `p["offset"] += self.registration`，使闭环 SAC 看到的“末端相对修正后承托面误差”与配准参考系严格自洽，同时保留主动对中偏移 $\Delta y_{\mathrm{offset}}$ 作为可感知的控制引导量。

### 5.2 解析整塔对中先验 (`center`)

多层叠放时，哪怕每层只向同一侧偏心 `3~4 mm`，四层累积后的联合重心也会逼近下层窄接触面边缘，在托盘换向最大加速度处倾覆。`prior(obs)` 在不依赖任何历史层记忆的前提下，通过对称软死区二次规划把偏心承托面向托盘中心温和拉回：

1. **扣除观测散度死区**：设测量噪声带 $\eta = \max(1.5\text{ mm},\ 1.5 \times \text{scatter})$，仅对超出噪声带的确定性偏心部分修正：
   $$d = \operatorname{sign}(y_{\mathrm{support}})\,\max\!\left(0,\ |y_{\mathrm{support}}| - \eta\right)$$
2. **局部居中与全局回中加权最优**：平衡“与当前下层承托面对齐（权重 0.65）”与“向托盘中心 `y = 0` 收拢（权重 0.35）”：
   $$\min_{\Delta y}\; 0.65\,(\Delta y)^2 + 0.35\,(d + \Delta y)^2 \quad\Longrightarrow\quad \Delta y^* = -0.35\,d$$
3. **安全限幅**：将归一化动作限制在 $[-0.85, +0.85]$（留出 `atanh` 裕度供上层 SAC 采样），对应物理最大向内修正量为 $\pm 0.85 \times 3\text{ mm} = \pm 2.55\text{ mm}$。`both` 模式即同时开启 `anchor` 与 `center`。

### 5.3 多界面准静态抗倾覆规划 (`balance`) 与上层残差学习变体

为检验更精细的整塔力学建模能否超越简单解析对中，`sim/balance.py` 与 `sim/registration.py` 进一步实现了四种探索方案（均不违反观测约束）：

- **`m2_balance`（多接触面准静态支撑裕度规划）**：
  - **界面几何记忆 (`BalanceMemory`)**：绝不盲信上一次开爪必然成功；仅当下一次在 `0.40 s` 内观测到高度升幅与前一件物高吻合（误差 $\le \max(12\text{ mm}, 0.30 h)$）时，才将前一次测得的底边 `base` 与顶边 `rim` 归档为被压住的历史接触面 `buried`，并随流逝时间按 **`0.2 mm/s` 线性拓宽其位置不确定度**（超过 `32 s` 丢弃；未知轮廓绝不凭空创造支撑，但其上方物体的重量仍计入倾覆负载）。
  - **双向加速度包络 (`acceleration_envelope`)**：对最近 `3.2 s` 内至少 `7` 帧已送达托盘位移做非均匀步长二阶差分，取 $|a|$ 的 `90%` 分位数再加 `0.1 m/s²` 作为托盘峰值水平加速度估计 $a_{\mathrm{env}}$。
  - **最坏质量比压力中心（CoP）裕度 (`_margins`)**：在公称质量区间 `[40, 160] g`（最大最小质量比 `4:1`）、重心沿轨不确定度 `±2 mm`、重心高度 $0.70 h$ 假设下，利用排序极值公式 `_upper_mean` 精确求出第 $i$ 层接触面上方所有物体的最坏水平压力中心极值 $[y_{\mathrm{CoP},i}^-,\, y_{\mathrm{CoP},i}^+]$（其中单件惯性偏移半径含 $\frac{z \cdot a_{\mathrm{env}}}{g}$），进而得到所有可测接触面在正反两个加速方向上的**最窄剩余支撑裕度** $M(\Delta y)$。
  - **候选网格择优**：在解析先验 $\Delta y^*$ 及 $[-3, +3]\text{ mm}$ 的 13 个等距网格点（步长 `0.5 mm`）上最大化：
    $$J(\Delta y) = \text{trust} \cdot \min\!\big(M(\Delta y),\ 4\text{ mm}\big) - \frac{(\Delta y - \Delta y^*)^2}{0.010}$$
    即一旦所有界面均有 `4 mm` 以上充足裕度就保持解析对中先验；裕度不足时按观测可信度 `trust` 向最危险界面的安全侧让位。数据不足时无缝回退至 `center`。
- **`m2_guard`**：同时开启 `m2_active` 主动视觉复查与 `m2_balance` 多界面选点。
- **`m2_learned`**：在 `m2_anchor` 基础上，以 `prior(obs)` 为动作先验，用 10 维放置级视觉特征训练 1 维 SAC 直接输出 $[-3, +3]\text{ mm}$ 落点偏移（每单 4 步转移，使用局部+全局居中视觉奖励 `placement_reward`）。
- **`m2_residual` 与 `m2_risk`**：在 `m2_balance` 选点后，拼接 5 维规划状态（规划偏移、最小裕度、有效位、可信度、可行残差半径 `room ≤ 1 mm`）构成 15 维观测，训练 1 维 SAC 在剩余安全半径内做 `±1 mm` 级微调；其中 `m2_risk` 将双 Critic 均方误差改为 $\tau = 0.25$ 的 **Expectile 非对称平方损失**（对高估 Q 值的惩罚权重为低估的 `3` 倍，追求保守选点）。

---

## 6. 模块四：先验引导 SAC 接触控制与 500 Hz 计算力矩

源码位于 [`sim/sac.py`](../sim/sac.py)、[`sim/single.py`](../sim/single.py)、[`sim/policy.py`](../sim/policy.py)、[`sim/control.py`](../sim/control.py) 与 [`sim/train.py`](../sim/train.py)。

### 6.1 先验引导压缩高斯 SAC (`sim/sac.py`)

所有学习策略统一采用带解析动作先验 $a_{\mathrm{prior}}(o) \in (-1, 1)^d$ 的离策略 Soft Actor-Critic：

$$
z = \operatorname{atanh}\!\big(a_{\mathrm{prior}}(o)\big) + \mu_\theta(o) + \sigma_\theta(o) \odot \epsilon, \qquad a = \tanh(z) \in [-1, 1]^d
$$

- Actor 与双 Critic 均为两层 `64` 维隐藏层 ReLU MLP（学习率 `3e-4`，折扣因子 $\gamma = 0.99$［上层落点策略为 `0.97`］，软更新系数 $\tau = 0.005$，自动熵温度目标 $\mathcal{H}_{\mathrm{target}} = -d$）。
- Actor 输出层权重和均值偏置初始化为全零、`log_std` 偏置初始化为 `-1.0`，使得策略在训练初期自然围绕稳定的解析先验探索。
- **推理与训练解耦**：主进程在单线程 CPU 上用 PyTorch 更新网络，每轮导出纯 NumPy 只读快照 `ActorSnapshot`（`*.npz`）分发给多进程 MuJoCo/EGL 采样器，工作进程完全不加载 PyTorch，极大降低多进程内存与线程争用。

### 6.2 单次接触决策 (`single` / `matched`) vs 20 Hz 闭环接触控制 (`m2`)

两类策略在进入 `touch`（距承托面 `+23 mm` 准备最后接触与开爪）后接管底层运动参数，对比如下：

| 维度 | 单次接触决策 `single` / `matched` (`sim/single.py`) | 20 Hz 闭环接触控制 `m2` (`sim/policy.py`) |
|---|---|---|
| **决策时机与频率** | 每件物品进入 `touch` 段时**仅决策 1 次**（每单最多 4 个 RL 步） | 在 `touch (0.80 s) + settle (0.04 s) + open (0.34 s)` 共 `1.18 s` 窗口内，**每 `50 ms`（25 个伺服拍，20 Hz）更新 1 次** |
| **动作先验 $a_{\mathrm{prior}}$** | `analytic_action(o)`：按沿轨相对速度补偿开爪移速、延长下降时长并缩短开爪爬坡 | `neutral(o) = 0`（对应标称阻抗 $\omega_y=26, \omega_z=13, \zeta=1.0$、零偏置、`0.44 s` 下降、`4.0 /s` 开爪率） |
| **观测空间** | **10 维**：托盘速度、加速度、沿轨相对速度、末端竖直速度、承托面漂移、运动观测年龄、直接承托标志、物高、抓取沿轨偏差、抓取可见标志 | **32 维**（固定槽位，未启用特征置零）：<br/>• `[0..20]` 基础运动、相对位置间隙、进度标志与当前平滑指令（21 维）<br/>• `[21..23]` 沿轨相对速度及沿轨/竖直比弹簧-动能（3 维，`m1+`）<br/>• `[24..25]` 标称动力学速度预测残差 `Innovation`（2 维，`m2+`）<br/>• `[26..28]` 局部准静态左右支撑裕度（3 维，`m3+`）<br/>• `[29..31]` 冻结 50 ms 惯性预测器残差（3 维，`m4`） |
| **动作空间与物理映射** | **3 维**：<br/>1. 最后 `8 mm` 下降时长 `tail_s ∈ [0.34, 0.50] s`（前 `15 mm` 用时 `0.80 - tail_s`）<br/>2. 开爪段峰值沿轨速度微调 `speed_y ∈ [-15, +15] mm/s`<br/>3. 夹爪三次平滑张开时长 `ramp_s ∈ [0.08, 0.20] s` | **6 维**（经时间常数 `40 ms` 一阶低通滤波平滑驱动 `Servo`）：<br/>1. 沿轨自然频率 $\omega_y \in [18.0, 34.0]\text{ rad/s}$<br/>2. 竖直自然频率 $\omega_z \in [8.8, 17.2]\text{ rad/s}$<br/>3. 阻尼比 $\zeta \in [0.75, 1.25]$<br/>4. 接触期沿轨动态参考微调 `offset ∈ [-3.0, +3.0] mm`（末 `80 ms` 平滑归零）<br/>5. 最后 `8 mm` 下降时长 `duration ∈ [0.38, 0.50] s`<br/>6. 开爪速率 `grip_rate ∈ [0, 10.0] /s`（最后 `140 ms` 强制保底张满） |
| **纯传感器训练奖励** | 每件回撤观察后由**已送达图像**评 `optical_fit`（开爪后 `0.60 s` 早窗 5 帧与 `1.32 s` 晚窗 5 帧的层高吻合度 $2.0 R_{\mathrm{rise}}$ − 目标偏移代价 $0.8 C_{\mathrm{off}}$ − 早晚漂移代价 $0.7 C_{\mathrm{drift}}$），再扣开爪相对速度差、超时与非空异常停机惩罚 | 每 `50 ms` 步计跟踪偏差与速度突变微代价 $-\big(0.045\min(\frac{\|\Delta y\|}{12\text{ mm}},1) + 0.008\min(\frac{\|\Delta v\|}{0.15},1) + 0.002\big)$；每件末步叠加 `optical_fit`；整单确认 `visible_empty` 后再在观察位额外采集 `3.2 s` 图像叠加塔顶驻留奖励 `terminal_score` |
| **每随机种子训练预算** | • `single`：`64 轮 × 12 单 = 768 单`（无腕部推力原版工单），批大小 `64`，约 `3,000` 次梯度更新<br/>• `matched`：**与 `m2` 完全对齐**（同一批 `256` 个随机受扰工单、`32` 轮、批大小 `128`、共 **`12,288` 次梯度更新**） | `32 轮`（首轮 `16` 单随机预热 + 后续 `30 × 8 = 240` 单在线采样，共 `256` 个含推力/摩擦/周期调制的随机工单），每单更新 `48` 次（每轮 `384` 次，首轮 `768` 次），批大小 `128`，共 **`12,288` 次梯度更新** |

### 6.3 500 Hz 任务空间计算力矩与无力传感器残差观测器 (`sim/control.py`)

底层 `EncoderArm` 维护一份**仅包含 Panda 机械臂自身、不含托盘和包装**的独立标称 MuJoCo 模型 (`build_model(arm_only=True)`)，每 `2 ms` 执行一次：

1. **任务空间参考加速度**：结合五次多项式段内插值与视觉外推的托盘沿轨位移/速度/加速度前馈，计算 6 维末端位姿误差 $e = [\mathbf{p}_d - \mathbf{p},\ e_{\mathrm{rot}}]^\top$ 与速度误差 $\dot{e} = \mathbf{v}_d - \mathbf{J}\dot{\mathbf{q}}$，按二阶阻抗律求期望笛卡尔加速度：
   $$\mathbf{a}_{\mathrm{cmd}} = \ddot{\mathbf{x}}_d + 2\boldsymbol{\zeta}\odot\boldsymbol{\omega}\odot\dot{\mathbf{e}} + \boldsymbol{\omega}^2 \odot \mathbf{e}$$
   默认自然频率为 $\boldsymbol{\omega} = [26,\ 26,\ 18\sqrt{k_z/1000},\ 20,\ 20,\ 20]\text{ rad/s}$（常规 $k_z=1000$，`soft=True` 时 $k_z=620$；`m2` 接管时实时替换沿轨 $\omega_y$、法向 $\omega_z$ 及阻尼比 $\zeta_{y,z}$）。
2. **冗余机械臂阻尼最小二乘逆动力学**：引入关节零空间速度阻尼 $\ddot{\mathbf{q}}_{\mathrm{null}} = -3.0\,\dot{\mathbf{q}}$ 与奇异鲁棒正则项 $\lambda_J \mathbf{I}_6$（$\lambda_J = 2\times 10^{-4}$）：
   $$\ddot{\mathbf{q}}_{\mathrm{cmd}} = \ddot{\mathbf{q}}_{\mathrm{null}} + \mathbf{J}^\top \left(\mathbf{J}\mathbf{J}^\top + \lambda_J \mathbf{I}_6\right)^{-1}\left(\mathbf{a}_{\mathrm{cmd}} - \dot{\mathbf{J}}\dot{\mathbf{q}} - \mathbf{J}\ddot{\mathbf{q}}_{\mathrm{null}}\right)$$
   $$\boldsymbol{\tau} = \operatorname{clip}\!\left(\mathbf{M}(\mathbf{q})\ddot{\mathbf{q}}_{\mathrm{cmd}} + \mathbf{c}(\mathbf{q},\dot{\mathbf{q}}) + \mathbf{D}\dot{\mathbf{q}} + \mathbf{J}_p^\top \big(m_{\mathrm{nom}}(\mathbf{a}_{p,d} + [0, 0, g]^\top)\big),\ -\boldsymbol{\tau}_{\max},\ +\boldsymbol{\tau}_{\max}\right)$$
3. **标称动力学预测残差 (`Innovation`)**：在无六维腕力传感器的条件下，为让 `m2` 感知外部腕部推力与接触冲击，`Innovation` 在每个 `2 ms` 步利用标称惯性阵预测下一拍关节速度 $\hat{\dot{\mathbf{q}}}_{t+1} = \dot{\mathbf{q}}_t + \Delta t\,\mathbf{M}^{-1}(\boldsymbol{\tau}_t - \mathbf{c}_t - \mathbf{D}\dot{\mathbf{q}}_t)$，与下一拍真实编码器读数做差后投影至末端沿轨和竖直加速度残差 $\mathbf{r} = \mathbf{J}_{yz}(\dot{\mathbf{q}}_{t+1} - \hat{\dot{\mathbf{q}}}_{t+1}) / \Delta t$，再经时间常数 `30 ms` 的一阶低通滤波送入 `m2` 观测向量的第 `24..25` 维。

---

## 7. 独立物理评分与终态分叉验证机制

源码位于 [`sim/scoring.py`](../sim/scoring.py)、[`supplementary/transport.py`](../supplementary/transport.py) 与 [`supplementary/review.py`](../supplementary/review.py)。**本层所有指标仅在评测模式（`evaluation=True`）下记录，训练阶段完全关闭。**

### 7.1 六周期成塔判据 (`six = 1`)

一个评测作业被判为最终成功（`six = 1, cause = "success"`），必须**同时满足**以下两阶段全部条件：

1. **撤手前完单合格 (`valid = True`)**：
   - 策略以 `stop == "visible_empty"` 正常主动结束，且实际抓取尝试次数、放置事件数与工单总件数 $n$ 完全相等，料口与库存确已清空且无重复抓同一件；
   - **抓取抬升合格**：每件物品在 `grip/lift` 期间双指确实夹住，且底面抬升高度超过桌面 **`65 mm`**；
   - **撤手承托合格**：每件物品在 `retract` 抽离阶段与正下方目标承托面（第 1 件为托盘顶面，第 $k$ 件为第 $k-1$ 件）之间的真实法向接触力 **`> 0.05 N`**（否则记为 `unsupported_at_withdrawal`）。
2. **归位后连续 6 个托盘周期验证合格 (`stable = True`)**：
   - 机械臂退回固定观察位 `INSPECT` 保持静止，不再发出任何策略指令；
   - 托盘继续连续运行 **6 个完整往复周期**（标称周期下共 $6 \times 1.75\text{ s} = 10.50\text{ s}$，$5,250$ 个伺服拍）：
     - 全程相邻两层质心高度差必须严格大于两件半高均值的50%（$z_k - z_{k-1} > \frac{h_k + h_{k-1}}{4}$，不塌落、不错层）；
     - 全程任何包装不得触碰静止机械臂的任何连杆；
     - **每个周期内至少 `99%` 的采样拍**必须同时维持从托盘底面到最顶层的完整相邻法向接触链（$n$ 对期望接触面法向力均 `> 0`）。任一周期不达标即判为 `transport_instability`。

### 7.2 连续物理诊断指标与运输轨迹分叉

- **每单连续指标（单内多件先取最大绝对值 `max`，跨作业汇总取有效测量中位数 `median`）**：
  - **脱指偏差 `off_mm`**：`open/retract` 期间手指与包装首次连续脱离接触满 `10 ms` 的起始时刻，该包装底面中心相对下方承托面中心的沿轨偏移绝对值（`mm`）。
  - **短时滑移 `slip_mm`**：从上述脱指确认时刻起 `0.20 s` 窗口内，两接触面沿轨相对中心差相对脱指初值的最大漂移量（`mm`）。
  - **首触峰值冲击 `peak_n`**：下降期间包装首次与非机械臂物体产生 `> 0.05 N` 法向接触力起 `0.10 s` 内的总法向冲击力峰值（`N`）。
  - **作业工时 `work_s`**：从作业启动到策略停止（含主动复查等待，**不含**归位后的六周期验证时长）的控制器用时（`s`）。
- **运输终态分叉测试 (`supplementary/transport.py`)**：在 `--suite transport` 中，当机械臂归位停稳的同一物理瞬间，通过 `MjData.__copy__` **完整克隆当时的刚体位姿、速度与接触求解器热启动状态**，在不开启相机、不运行任何控制策略的前提下分叉出 4 条运输轨迹：
  - `nominal`：原速 `1.0x`；
  - `slow`：经 `0.8 s` 三次平滑速度斜坡降至 `0.8x` 速度（位置、速度、加速度在分叉点连续）；
  - `fast`：经 `0.8 s` 斜坡升至 `1.2x` 速度；
  - `variable`：叠加两个无公度频率（$1\text{ rad/s}$ 与 $\sqrt{3}\text{ rad/s}$）的非周期变速轨迹，并按实际累积驱动相位满 $2\pi$ 划分 6 个真实物理周期。
