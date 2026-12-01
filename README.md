# SteadyPlace

Franka Panda 从固定料台抓取四个边长 50 mm 的方块，在变速往复输送的托盘上逐层叠放。机械臂撤手后，四层积木须在一个完整的输送周期内保持层序与承托。[稳定叠放演示](results/stack_demo/demo.mp4) · [同一基线加快输送后的倾倒演示](results/stack_demo/fast/demo.mp4)

## 单目 RGB 在线叠放

相机拍摄工件和托盘上的方形标记，控制器从图像决定在哪里抓、何时随托盘换向松爪，以及怎样修正落点。关节角、角速度和机器人模型用于逆动力学控制。在 12 个起始工况、48 组配对中，真值组 48/48 成塔，直接读取标记角点的 RGB 组 43/48，细化角点的 RGB 组 46/48。后两组撤手后滑移 P90 分别为 31.47 和 8.07 mm。[视觉试验与配对结果](results/vision_pilot/RESULTS.md) · [相机画面同步对照](results/vision_pilot/comparison.mp4)

## 真值基准中，机械臂读什么、控制什么

原实验中的控制器直接读取 MuJoCo 的数值状态，包括机械臂关节状态、夹爪位姿、托盘位移与速度，以及积木的位置和朝向。托盘相位由工况设定的周期、初始相位和仿真时钟计算。演示视频由渲染器单独生成，供观看回放。

| 决策 | 何时读取哪些输入 | 输出怎样作用到机械臂 |
| --- | --- | --- |
| 选开爪时机 | 每层开始载物运输时，用托盘周期、初相位和当前时钟预测原定开爪时的相位 | 输出一个时间修正，最多提前或推迟 0.32 s，使开爪接近托盘换向点。载物运输增加多少时间，空载撤离就缩短多少 |
| 选夹爪落点 | 每层最后一段下降前，读取所持方块相对夹爪的偏移、方块朝向和下方支撑面位姿 | 输出夹爪的三维目标位置。水平修正抵消抓偏，竖直修正让方块底面在开爪前接上支撑面 |
| 执行轨迹 | 每 2 ms 读取关节角、角速度、夹爪实际位姿和目标轨迹 | 六维逆动力学同时跟踪位置与姿态，输出 7 个关节力矩。夹爪按修正后的时间表闭合、张开 |

以上三步构成确定性主方案。SAC 对照在第三、四块各下降前接收一个 52 维数值向量，其中 6 维描述托盘和放置阶段，6 维来自已知轨迹的加速度预览，40 维从四块积木的仿真状态计算。它输出沿输送方向的落点修正（±8 mm）和下降时长修正（±120 ms）。[各输入对应的仿真字段与回放实例](docs/METHODS.md) · [冻结参数](results/stack_target90/selection.json)

## 真值基准的独立测试

测试覆盖三个托盘周期、72 个新低摩擦相位，每相位施加第四层横向 ±1 mm 和时序 ±20 ms 的四种误差组合。所有方法均在 **20.92 s** 撤手。滑移统计包含倾倒试次，首触峰值统计实际发生接触的试次。

| 方案设计 | 低摩擦成塔 | 撤手后滑移 P90 | 第四块首触峰值中位数 |
| --- | ---: | ---: | ---: |
| 相位调度＋六维跟踪与落点修正 | **288/288（100%）** | **6.42 mm** | **1.15 N** |
| 原强前馈，按固定时间和名义落点放置 | 198/288（68.8%） | 182.93 mm | 5.17 N |
| 原强前馈＋换向调度 | 243/288（84.4%） | 103.18 mm | 6.20 N |
| 六维跟踪与落点修正，沿用固定运输时间 | 229/288（79.5%） | 137.33 mm | 1.46 N |
| 六维跟踪与落点修正，调度目标从换向点移到行程中点 | 280/288（97.2%） | 6.22 mm | 1.60 N |
| 原强前馈＋两阶段 SAC | 711/864（82.3%） | 71.26 mm | 5.36 N |
| 主方案＋上述同一批 SAC 权重 | 784/864（90.7%） | 12.93 mm | 1.30 N |

确定性方案每工况计一次。两行 SAC 各汇总三个训练种子。已有落点修正时，加入相位调度救回 59 次。已有调度时，加入六维跟踪与落点修正救回 45 次，两组收益均来自最快的 1.39 s 周期。相对原 SAC，主方案的开爪切向冲量中位数从 29.24 升至 39.09 mN·s。[实验总览](results/EXPERIMENT_SUMMARY.md) · [逐方法结果](results/stack_target90/RESULTS.md) · [逐次原始数据（JSON.GZ）](results/stack_target90/confirmation.json.gz)

## 快速复现

从项目根目录配置 Python 3.11 环境。以下命令使用 CPU 版 PyTorch。

```bash
conda create -y -p "$PWD/.conda/envs/carryplace" -c conda-forge python=3.11 pip
conda activate "$PWD/.conda/envs/carryplace"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-rl.txt
python -m sim.replay_frozen
```

默认命令测最快周期的第一个低摩擦相位及四种末层误差，预期为 `primary: 4/4`。下列两条命令分别重放完整主方案和七种方案的配对实验。仓库提供种子 41、42、43 的冻结 SAC 权重，可直接评测。

```bash
python -m sim.replay_frozen --full --workers 8
python -m sim.replay_frozen --full --compare --workers 8
```

结果写入 `runs/replay/` 下对应目录。`summary.json` 逐次记录成塔、滑移、首触峰值、切向冲量和用时，完整回放另写 `metrics.json`。可用 `--output` 指定其他目录。[评测协议](results/stack_target90/PROTOCOL.md) · [参考统计](results/stack_target90/comparison.json) · [原始数据校验值](results/stack_target90/audit.json)

## 演示与基线

- **基础物理演示**仅需 `requirements.txt`。运行 `python -m sim.demo --output runs/demo`。录制视频需安装带 `libx264` 的 FFmpeg，在 Linux 上可用 `MUJOCO_GL=egl python -m sim.demo --render --output runs/demo`。
- **定时松爪与承托判据**可用 `python -m sim.evaluate_baselines --workers 8 --output runs/baselines` 重放。[首轮逐工况结果](results/stack_baselines/summary.json)
- **SAC、TD3 与拟合 Q**包含末层残差和第三、四层两阶段决策。训练设置及种子见配置，受扰训练、提前修正与渐进卸载的消融另有记录。[初始 SAC/TD3 配置](configs/stack_learning) · [两阶段配置](configs/residual_experiments.json) · [SAC 消融](results/course_ablation/RESULTS.md)

<details>
<summary>从头运行首轮 SAC 和 TD3 基线</summary>

```bash
mkdir -p runs/stack-learning
cp -r configs/stack_learning/. runs/stack-learning/
(
  export PYTHONPATH="$PWD"
  cd runs/stack-learning || exit
  for stage in . sac td3 evaluate; do
    (cd "$stage" && python -m sim.learn_baselines) || exit
  done
)
```

</details>

## 待做实验

- [ ] 保持行程和 20.92 s 节拍，在新相位上测量周期短于 1.39 s 时仍能达到 90% 成塔率的速度边界。
- [ ] 在相机流中加入处理延迟、遮挡和标定偏差，测量它们对落点修正、法向冲击和滑移的影响。
- [ ] 在新控制器上重训两阶段 SAC，按相同节拍比较成塔率和开爪切向冲量。

## 引用与许可

仿真使用 MuJoCo，Franka Panda 模型来自 MuJoCo Menagerie 的固定版本，模型及网格采用 Apache-2.0 许可。[MuJoCo](https://mujoco.org/) · [Panda 模型与原始版本](https://github.com/google-deepmind/mujoco_menagerie/tree/fb36886b3023db08c198264e1e9956ab202c3e3b/franka_emika_panda) · [模型许可证](assets/franka_emika_panda/LICENSE)

控制与任务设计参考操作空间控制、移动承托和接触预测。[Khatib 1987](https://khatib.stanford.edu/publications/pdfs/Khatib_1987_RA.pdf) · [Keep it Upright](https://arxiv.org/abs/2305.17484) · [Contact-Implicit MPC](https://arxiv.org/abs/2505.13350)

学习基线采用 Stable-Baselines3 的 SAC 和 TD3，残差动作设计参考机器人残差强化学习与 Panda 接触装配。[Residual Reinforcement Learning for Robot Control](https://arxiv.org/abs/1812.03201) · [Panda 装配中的残差学习](https://www.ias.informatik.tu-darmstadt.de/uploads/Team/JoaoCarvalho/Adapting_Object_Centric_Probabilistic_Movement_Primitives_with_Residual_Reinforcement_Learning.pdf) · [Soft Actor-Critic](https://proceedings.mlr.press/v80/haarnoja18b.html) · [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)
