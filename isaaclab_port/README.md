# Walk These Ways Go2 在 Isaac Lab 3.0 中运行

默认回放上游 `pretrain-go2` 的 TorchScript 策略。入口使用仓库里的 Go2 URDF、两份策略权重和原电机网络。无需在现有 Conda 环境里安装旧版 Isaac Gym。

在 `walk-these-ways-go2` 目录运行：

```bash
conda activate isaaclab
python isaaclab_port/run.py --device cpu --viz none --collision-only --gait trotting --steps 300
```

省略 `--collision-only` 会导入原始外观网格。支持图形界面的机器可改用 `--device cuda:0 --viz kit`。使用 `--gait pronking|trotting|bounding|pacing`、`--vx`、`--vy`、`--yaw-rate` 和 `--frequency` 调整命令。默认命令为前进 1.5 m/s、步频 3 Hz，默认步态是 pronking，与上游演示一致。回放默认输出 `runs/isaaclab/go2_replay.csv`，记录模拟时间、速度、机身高度和终止信息。

可使用冻结的 WTW 预训练权重训练高层自动步态选择器。参数和实现见 [步态自适应说明](GAIT_ADAPTATION.md)。

## 策略对接

每步从 Isaac Lab 读出投影重力、关节角和角速度。按 `FL, FR, RL, RR` 的腿顺序组装 15 维命令、当前和上一帧动作、四腿时钟等字段，得到 70 维观测。维护最近 30 帧，展开后将 2100 维历史传入适应模块，再把历史和适应模块的输出拼接给动作网络。物理步长为 5 ms，策略每四个物理步更新一次。电机默认继续使用上游 TorchScript 网络，关节目标按原缩放、延时和力矩上限执行。可通过 `--actuator pd` 切换到 PD 做对照。

回放用平地评估跨模拟器表现。原 Isaac Gym 地形、接触求解和随机化条件与此实现存在差异，回放数据应作为 Isaac Lab 复现结果解读。

## 在 Isaac Lab 重新训练

当前推荐使用 [平地第一阶段训练](FLAT_STAGE1.md)：保留上游 WTW 的适应/动作网络及初始权重，进行受约束的 PPO 微调，并每 200 轮独立验证。下述随机初始化 PPO 基线为早期实验，5000 轮评估未达到稳定行走要求。

以下命令使用 RSL-RL PPO 基线，复用同一套关节控制、历史观测和步态命令，并随机采样速度和步频。

```bash
python isaaclab_port/run.py --mode train --device cuda:0 --viz none --collision-only \
  --num-envs 512 --iterations 2000 --output runs/isaaclab/go2_train
```

训练输出包括 TensorBoard 日志和 `latest.pt`。加 `--checkpoint runs/isaaclab/go2_train/latest.pt` 可继续训练，或切到 `--mode play` 回放该基线。原仓库的完整训练使用 PPO-CSE、特权观测、域随机化和命令课程。这里的 PPO 基线使用历史观测训练，采用移植中的速度、步态接触、动作平滑等奖励。

### 六步态底层训练

使用 `--train-gaits six`，每次回合重置均匀采样 Trot、Run、Bound、Pronk、Limp、Hop 的命令档案，并随机采样运动速度。`--terrain rough` 启用与高层相同的混合地形，`--terrain` 是 `--adapt-terrain` 的别名。生成地形上的终止判断使用相对地块高度，越出地块会重置；CPU 和 GPU 均显式隔离不同环境之间的碰撞。

```bash
CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=1 \
  /home/server/miniconda3/envs/isaaclab/bin/python -u isaaclab_port/run.py \
  --mode train --terrain rough --train-gaits six \
  --device cuda:0 --viz none --collision-only \
  --num-envs 256 --iterations 5000 --output runs/isaaclab/go2_lowlevel_six
```

这是随机初始化的 Isaac Lab PPO 底层基线，直接输出 12 个关节动作。上游电机网络继续将关节目标转换为力矩。它使用 30 帧历史观测，但尚未复现上游 PPO-CSE 的特权教师、独立适应模块训练与完整课程。每 100 轮保存 `model_*.pt`，训练结束保存 `latest.pt`。续训时增加 `--checkpoint`，并保持相同的地形和步态采样参数。

训练所得策略可用以下方式测试单项步态（替换检查点路径和 `--gait`）：

```bash
python isaaclab_port/run.py --mode play --checkpoint runs/isaaclab/go2_lowlevel_six/latest.pt \
  --gait limping --terrain rough --device cuda:0 --viz none --collision-only --steps 500
```

高层通过 `--lowlevel-checkpoint` 显式绑定已验收底层模型。当前完整实验及配套模型见 [高层结果](../runs/isaaclab_archive/go2_grounded_validated_20261202/highlevel/REPORT.md)，不要使用早期失败基线替换它。

### 六步态评估与录制

`--mode play --gait-suite --checkpoint <检查点> --output <结果目录>` 依次固定六种步态档案，使用确定性策略回放。每种步态输出独立 CSV，并在 `summary.json` 汇总速度误差、摔倒次数、未摔倒环境比例、直立/倒置时间比例和足端接触匹配率。统计使用自动重置前的状态；稳态指标剔除每次重置后的前 1 秒，整体速度、姿态和摔倒统计包含整个测试时段。接触顺序为 FL、FR、RL、RR。直立指机身上方向与世界上方向夹角小于 45 度，倒置指夹角大于 90 度。原环境仅按机身接触/高度判定摔倒，故还需结合姿态指标和视频判断。接触匹配率比较实际接触与命令参考支撑相位，不能单独证明已实现某种步态。

```bash
python isaaclab_port/run.py --mode play --gait-suite --checkpoint <检查点> \
  --terrain rough --device cuda:0 --viz none --collision-only \
  --num-envs 8 --steps 500 --vx 1.0 --output <评估目录>

python isaaclab_port/run.py --mode play --gait-suite --checkpoint <检查点> \
  --terrain flat --device cuda:0 --viz none --enable_cameras \
  --num-envs 1 --steps 400 --vx 1.0 --output <视频统计目录> --video-dir <视频目录>
```

视频使用原始机器人外观、跟随视角、25 FPS，每种步态一段 8 秒 MP4，标注速度命令、实际速度和摔倒次数。保留启动过渡、摔倒及重置过程。平地录制默认显示 Isaac Lab 的官方网格地板（资源缓存于 `resources/isaaclab_grid/`）；网格仅提供视觉背景，碰撞仍使用原平地网格及摩擦参数。

足端支撑信号使用精确地面碰撞网格 `/World/Ground/terrain/mesh` 的过滤接触力，避免总净接触力中的自碰撞影响。旧报告在此修正前生成的接触指标不再有效。

当前目录使用 Git 部分克隆，检出了仿真所需源码、模型和最新 TorchScript 权重。若需要全部历史检查点、图表和其他资产，可在网络可用时运行 `git sparse-checkout disable` 拉取。

## 本机验证

使用用户现有的 `isaaclab` 环境和 CPU。命令前进速度均为 1.5 m/s，每个环境执行 400 个策略步，共 8 秒仿真时间。

| 上游策略步态 | 并行环境 | 平均实测前向速度 | 终止重置 |
|---|---:|---:|---:|
| pronking | 1 | 1.301 m/s | 0 |
| trotting | 2 | 1.389 m/s | 0 |

以上为早期接口验证记录，其临时 CSV 已清理。pronking 验证使用原始外观网格，trotting 使用碰撞几何。RTX 4090 的无界面 CUDA 验证中，pronking 使用 2 个并行环境，各运行 8 秒，平均前向速度为 1.306 m/s，终止重置为 0；RSL-RL 使用 32 个并行环境完成一次更新并保存检查点。当前训练、量化 CSV 与视频以 [最新底层报告](../runs/isaaclab_archive/go2_grounded_validated_20261202/lowlevel/REPORT.md) 和 [最新高层报告](../runs/isaaclab_archive/go2_grounded_validated_20261202/highlevel/REPORT.md) 为准。
