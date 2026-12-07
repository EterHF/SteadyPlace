# SteadyPlace

Franka Panda 从单个料口逐件拿取包装，叠放到往复变速的输送托盘上。四件全部放好后，塔须连续六个托盘周期保持层序，每个周期至少 99% 的采样时刻保持全部层间支撑，机械臂全程脱离。五种刚性包装包括纸盒、茶罐、皂盒、窄盖调料罐和酸奶杯。[仿真录像](results/stack_capacity/audit/three_packages.mp4) · [物品外形](results/stack_capacity/audit/packages.png)

标定单目相机以 10 Hz 拍摄，每件包装顶面贴同款标记。控制器从已送达图像估计承托面、抓取偏差和托盘运动，用 500 Hz 的关节编码器计算夹爪位姿与速度。每件调用同一策略。最近有效托盘曝光超过 0.40 s 时停止跟随。真实摩擦、托盘运动和接触力只用于生成仿真及事后评分。[观测约束](AGENTS.md)

## 哪些改动有用

下表是相机延迟 100 ms 时的正式结果。22 种四件组合共 88 个作业，各方法面对相同的物品、顺序、运动起点和成像噪声。托盘周期 1.75 s，件间摩擦系数 0.22。各组用时中位数均为 27.50 s。

| 控制方法 | 末段动作 | 六周期成塔 | 首触峰值 N | 脱指后滑移 mm |
|---|---|---:|---:|---:|
| `fixed_split` | 固定分段下降，停留后开爪 | 48/88 | 6.39 | 1.06 |
| `relief` | 停留时按编码器跟踪偏差微调高度（±1 mm），逐渐卸载、开爪并竖直撤手 | 45/88 | 6.87 | 1.02 |
| `paced` | 在轻触卸压基础上，把最后 8 mm 从 0.42 s 延长到 0.50 s，总时长相同 | 45/88 | 5.40 | 0.89 |
| `constant_soft` | 在新节奏下，把末段竖直跟踪频率从 14.2 降至 8.8 rad/s | 44/88 | 4.89 | 0.73 |
| `normal` | 估计间隙从 8 mm 减至 1 mm 时，逐渐降低同一竖直增益 | 43/88 | 5.01 | 0.74 |
| `tangent` | 按夹爪与承托面的速度差修正沿轨加速度，遮挡时用视觉估计的托盘速度 | 44/88 | 5.56 | 0.85 |
| `coupled` | 同时调竖直增益和沿轨加速度 | 45/88 | 4.69 | 0.82 |

峰值取每件首触后 100 ms 内的最大法向力，滑移取脱指后 0.20 s 内相对承托面的最大沿轨位移。表中两项均先取作业内最差的可测放置，再取组内中位数。固定低增益降低了冲击和短时滑移，成塔次数仍以固定分段最多。联合反馈在已有包装上开爪的 255 次中，全部只能用托盘的视觉速度估计承托面速度。延迟增至 150 ms 时，固定分段与联合反馈分别成塔 42/88 和 41/88。[逐作业数据](results/reference.csv)

另有一组独立的 32 个四件作业，用于比较**联合规划和强化学习**。`joint` 从可见轮廓估算支撑宽度，根据运动预测选择沿轨落点和开爪时机。`prior` 是解析接触控制，`analytic` 是在验证集选定参数的解析对照。残差 SAC 在名义面上方 23 mm 处用视觉和编码器决策一次，调节最后 8 mm 的下降时间、沿轨速度微调和渐开时长。100 ms 下固定分段成塔 17/32，联合规划 15/32，解析先验 17/32，三个 SAC 种子依次为 17/32、16/32、15/32。[划分与种子](sim/parallel_design.py) · [训练好的策略](policies)

## 复现

需要 Python 3.11 和支持 EGL 的 Linux 图形驱动。运行仿真和已训练策略只需基础依赖。

```bash
git clone https://github.com/EterHF/SteadyPlace.git
cd SteadyPlace
conda create -y -p ./.conda/envs/carryplace python=3.11 pip
conda activate ./.conda/envs/carryplace
python -m pip install -r requirements.txt
export MUJOCO_GL=egl PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
python -m sim.evaluate --case B19_1_drawn --methods fixed_split constant_soft --verify
```

这个工况中固定低增益成塔，固定分段在撤手后失稳。将工况换成 `B19_1_reverse`，同批物品反序供料，两种方法的成败互换。

```bash
# 在全部 88 个接触工况上复现 100 ms 对照，并保存逐作业 CSV
python -m sim.evaluate --all --workers 4 --verify --output runs/contact.csv
# 在相同工况下比较规划、解析控制和三个已训练的 SAC 策略
python -m sim.evaluate --suite policy --case test_P00_drawn --verify
# 检查观测、动作回放和实验划分
python -m unittest discover -s tests -q
```

参考 CSV 含 968 个接触作业和 672 个规划及学习对照作业。用 `--delay-ms 150` 改图像延迟，`--traces runs/traces` 保存逐件观测、动作和事后评分。CSV 中的空值表示缺测或该项不适用。三周期滑移只对交完四件的作业计算，提前停机计成塔失败。原来的 2–11 件数量实验可用 `python -m sim.run_baseline` 复现单个作业，或用 `--all` 跑全组。[数量实验原始记录](results/stack_capacity/ladder/trials.jsonl.gz)

## 继续改进

- **接触与撤手**　从 `feedback_targets` 修改“估计间隙 → 竖直增益”或“沿轨速度差 → 加速度”，用同一工况与 `fixed_split`、`constant_soft` 比较。评测入口支持指定方法、图像延迟和输出 CSV。[控制律](sim/precontact_control.py) · [评测入口](sim/evaluate.py)
- **落点与开爪时机**　在支撑边界和视觉运动预测给定的情况下，修改候选落点或时机评分。[联合规划](sim/stability_planner.py)
- **残差 SAC**　动作、视觉回报和观测回放在同一模块。默认每个种子训练 64 轮，每轮 12 个作业。加 `--waves 2` 可先试两轮，同一输出目录支持续训。修改动作或回报后，给新实验指定独立的 `--output` 目录。[观测、动作与回报](sim/residual_placement.py) · [SAC 算法来源](https://proceedings.mlr.press/v80/haarnoja18b.html)

```bash
python -m pip install torch==2.7.1
python -m sim.train_sac --seed 419 --workers 4
python -m sim.evaluate --suite policy --methods prior --actor runs/sac/419/actor.npz
```

仿真使用 MuJoCo，标记识别使用 OpenCV。Panda 模型和网格来自 MuJoCo Menagerie，按 Apache-2.0 使用。[MuJoCo](https://github.com/google-deepmind/mujoco) · [OpenCV](https://github.com/opencv/opencv) · [Panda 模型](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda) · [资产许可](assets/franka_emika_panda/LICENSE)
