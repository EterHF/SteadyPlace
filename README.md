# SteadyPlace

Franka Panda 在往复变速的输送托盘上逐件叠放物品。MuJoCo 工位从空托盘开始，单个料口按随机顺序送入 2–11 件直立物品。任务包含标准方块和五种刚性包装，包括纸盒、圆茶罐、椭圆皂盒、窄盖调料罐、带盖酸奶杯。机械臂撤手后，塔须连续六个运动周期保持层序和支撑。[物品外形](results/stack_capacity/audit/packages.png) · [实际仿真录像](results/stack_capacity/audit/three_packages.mp4)

## 基线方法

- **观测**　单目相机以 10 Hz 拍摄，画面延迟 100 ms 送达。每件包装顶面贴同款 26 mm 标记。机器人由画面估计物品高度、承托面和抓取偏差，由 500 Hz 关节编码器计算夹爪位姿。
- **跟随与放置**　用最近最多 32 帧托盘标记预测沿轨运动。下降前按承托面中心与抓取偏差确定落点，标称 Panda 动力学将跟踪指令转为关节力矩。柔顺停留 0.14 s 后立即松爪、撤手，每一件都执行同一策略。
- **失测与结束**　下降前要求承托面观测在 0.40 s 内，过期则停机。连续三帧看到空料口后结束。库存、放置序号和托盘运动真值属于场景及评分数据。[观测与评分细则](results/stack_capacity/ladder/PROTOCOL.md) · [控制器](sim/anonymous_policy.py) · [视觉预测](sim/local_visual_control.py) · [输入回放核验](results/stack_capacity/audit/verified.json)

## 基线结果

主评测共 1,920 次机械臂作业，覆盖 2–11 件和四档托盘运动。每个作业另测同一工况下居中摆好、与托盘同速的塔，检验输送过程本身能否保持稳定。下表为混合日用品在低速档（周期 1.75 s）撤手后持续六周期的成塔次数。

| 件数 | 机械臂放置 | 居中摆放对照 |
|---|---:|---:|
| 2 | 32/32 | 32/32 |
| 3 | 23/32 | 22/32 |
| 4 | 10/32 | 20/32 |

四件任务另有两批独立工况，原基线分别为 19/32 和 9/32。每批均含 16 个独立起点，每个起点测同一批物品的正序和反序。[全部工况与指标](results/stack_capacity/ladder/RESULTS.md) · [三批四件作业明细](results/stack_capacity/low_four_baseline.csv) · [主评测原始记录](results/stack_capacity/ladder/trials.jsonl.gz)

## 运行

在支持 EGL 的 Linux 环境，从仓库根目录执行。默认示例运行一个已登记的低速四件作业。

```bash
conda create -y -p ./.conda/envs/carryplace python=3.11 pip
conda activate ./.conda/envs/carryplace
python -m pip install -r requirements.txt
MUJOCO_GL=egl python -m sim.run_baseline
```

默认示例 `P06_04_low_household_reverse` 成塔。加 `--case P06_04_low_household_drawn` 可复现同批物品换序后撤手失稳的案例。加 `--all` 可顺序运行主评测。记录保存在 `runs/baseline/<种子>/`。[场景清单](results/stack_capacity/ladder/registration.json) · [工位配置](configs/stack_capacity.json)

仿真使用 MuJoCo，标记识别使用 OpenCV ArUco。Panda 模型与网格来自 MuJoCo Menagerie，资产按 Apache-2.0 许可分发。[MuJoCo](https://github.com/google-deepmind/mujoco) · [OpenCV](https://github.com/opencv/opencv) · [Panda 模型来源](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda) · [资产许可](assets/franka_emika_panda/LICENSE)
