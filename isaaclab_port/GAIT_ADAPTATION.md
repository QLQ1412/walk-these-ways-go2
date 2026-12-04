# 在 WTW 上训练自动步态选择

`adapt-train` 在预训练 WTW 控制器上训练一个独立的高层策略。上游适应模块、动作网络和低层执行器继续控制 Go2 的 12 个关节。高层 PPO 在 Trot、Run 和四种恢复步态之间选择。各步态使用 WTW 原有的步频、相位和支撑占比命令。

2026-12-03 已完成底层复查及控制修正，六种步态均完成短时平地检查；Limp 单列为航向精度较弱的恢复候选，见 [复查记录](../runs/isaaclab_archive/go2_grounded_validated_20261202/lowlevel/audit/AUDIT.md)。高层须绑定通过新验收的底层模型；旧高层检查点使用上游原权重及旧奖励/终止实现，不能直接用于这次复训结论。

当前实验已完成 2000 次更新、独立评估及平地/粗糙地形 Demo，见 [结果与视频](../runs/isaaclab_archive/go2_grounded_validated_20261202/highlevel/REPORT.md) 和 [最终状态](../runs/isaaclab_archive/go2_grounded_validated_20261202/highlevel/status.json)。当前冻结模型为 `runs/isaaclab_archive/go2_grounded_validated_20261202/lowlevel.pt`（相对于项目根目录），其控制配置随检查点加载。

### 验收后训练并自动录制

```bash
CUDA_VISIBLE_DEVICES=1 OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=1 \
  /home/server/miniconda3/envs/isaaclab/bin/python -u isaaclab_port/train_selector_pipeline.py \
  --lowlevel-checkpoint <已通过六步态与航向验收的检查点> \
  --output <新的高层实验目录> --num-envs 128 --iterations 2000
```

该脚本先做短训和两种地形的录制检查，再从头训练高层、对多个检查点独立评估、与固定 Trot 对照，最后录制平地和粗糙地形各 10 秒的网格背景 Demo。`status.json` 保存阶段、子进程和活动日志，`REPORT.md` 在评估与录制完成后生成。`--smoke-only` 仅检查短训与录制流程。训练是否优于固定 Trot 以最终对照为准，脚本不会隐去失败或重置。

直接运行自适应模式时，用 `--lowlevel-checkpoint` 指定冻结的底层检查点；省略该项仍会加载原上游权重。`adapt-play --video-dir` 可录制高层回放，`--selector-baseline trot` 或 `random` 用于对照。单机器人粗糙地形演示应指定 `--terrain-column 5 --terrain-level 1`，否则默认可能位于混合地形中的平地列。

| 索引 | 步态 | 步频 | 支撑占比 | `[phase, offset, bound]` | 参考接触规律 |
|---:|---|---:|---:|---|---|
| 0 | Trot | 3.0 Hz | 0.50 | `[0.5, 0, 0]` | 对角腿成对交替 |
| 1 | Run | 4.0 Hz | 0.40 | `[0.5, 0, 0]` | 对角腿成对交替，周期内有腾空区间 |
| 2 | Bound | 3.0 Hz | 0.50 | `[0, 0.5, 0]` | 前腿一组、后腿一组 |
| 3 | Pronk | 3.0 Hz | 0.50 | `[0, 0, 0]` | 四足同步 |
| 4 | Limp | 2.5 Hz | 0.50 | `[0.75, 0.25, 0.25]` | 左前、右前、左后同相，右后错开半周期 |
| 5 | Hop | 4.0 Hz | 0.50 | `[0, 0, 0]` | 更短周期的四足同步 |

## 训练与回放

在项目根目录执行：

```bash
conda activate isaaclab

python isaaclab_port/run.py --mode adapt-train --adapt-terrain rough \
  --lowlevel-checkpoint <已验收底层检查点> --device cuda:0 --viz none --collision-only \
  --num-envs 128 --iterations 2000 --output runs/isaaclab/go2_adapt_six

python isaaclab_port/run.py --mode adapt-play --adapt-terrain rough \
  --selector-checkpoint runs/isaaclab/go2_adapt_six/latest.pt --lowlevel-checkpoint <同一底层检查点> \
  --device cuda:0 --viz none --collision-only \
  --num-envs 4 --vx 1.0 --steps 100 --output runs/isaaclab/go2_adapt_replay.csv
```

训练可用 `--selector-checkpoint` 续训。旧四分类以及旧 44 维观测检查点需要重新训练。普通固定步态回放仍可使用 Pace。自适应模式的 `--gait` 设置初始步态，步频和支撑占比随所选档案变化。默认地形是平地，`--adapt-terrain rough` 使用平面和随机高度场。训练默认在回合重置和约每四秒采样速度命令，回放使用指定的 `--vx`、`--vy` 和 `--yaw-rate`。回放模式的 `--steps` 指高层决策次数。航向奖励使用真实世界朝向误差；粗糙地形视频包含地块边界重置，并在画面标注 resets。每次决策的时长由 `--gait-hold-steps` 控制，默认是 10 个低层步（0.2 秒）。续训和评估时可保持与训练相同的地形和决策间隔。

### 变速 Demo

在 `adapt-play` 命令中添加 `--vx-schedule 0.5 0.8 1.2 0.5 --speed-segment-seconds 4 --steps 80 --video-dir <视频目录>`，录制 16 秒的分段变速回放。速度在高层决策边界更新，并同步进入高层观测；每段保持 4 秒，最后一个速度保持至回放结束。速度限定在训练的 0.5～1.2 m/s 范围，侧向与转向仍由 `--vy`、`--yaw-rate` 指定。地块重置不重启视频时间轴，下一次决策恢复当前分段速度。

训练流水线现默认录制上述变速视频，固定 1.0 m/s 的量化评估保持原设置。本次变速视频及逐段统计位于 `runs/isaaclab_archive/go2_grounded_validated_20261202/highlevel/evaluation/variable_speed_demos/`。

### 七动作高层的论文奖励

在 `run.py` 和 `train_selector_pipeline.py` 中，`--enable-stand` 默认启用 `--selector-reward paper`。回放此前按 `physical` 训练的检查点时显式传入 `--selector-reward physical`，以匹配其观测中的四项指标。

论文模式按公式 (7)、(10)–(15) 计算速度跟踪、运输成本、各关节平均力矩饱和率、足端接触误差和每个步态周期的外部功。外部功以仿真机身的平移、转动及重力势能计算，窗口长度按当前步频取最接近的低层步数。零指令（前向、横向、转向均为零）和 Stand 选择失配时，效用项扣 10。当高层请求的步态发生变化时，按四项指标之和计算切换惩罚。效用项权重为 0.4，每次高层决策对 50 Hz 奖励取平均。[论文公式](https://arxiv.org/html/2412.09440v3)

## 实现

- 高层接收 **45 维观测**，包括真实航向误差、机身速度和投影重力、速度命令及其变化量、机身高度、足端接触、归一化关节力矩、当前相位、当前步态和四个指标。策略通过 Categorical 分布训练，回放取概率最高的步态。
- 单次决策期间保持目标步态。切换时最多用 5 个低层控制步插值步频、相位偏移和支撑占比，保留相位计数和 WTW 的 30 帧历史。
- 相位偏移按模 1 的最短方向插值，避免 0.75→0 时绕过其余三个四分之一周期。高层继承底层的真实地面接触测量，并在倾斜超过 60° 时终止；终止前数据用于评估，避免把自动重置后的姿态当成成功。
- 本节的六动作旧版奖励优先考虑速度跟踪，并加入运输成本、峰值力矩饱和率、足端接触误差和单步外部功代理。连续奖励按控制时间积分，另计切换和摔倒惩罚。训练使用 Isaac Lab 的仿真状态与接触传感器。
- 前进训练速度范围为 0.5～1.2 m/s，侧移 ±0.1 m/s、转向 ±0.2 rad/s，与底层训练范围一致。
- RSL-RL 每轮为每个环境采集 24 次高层决策。回放 CSV 记录每个环境的步态、速度、奖励和终止信息，可用于与固定步态回放对照。

这套分层实现参考 *Learning to Adapt* 的高层步态选择。恢复步态是通过 WTW 命令生成的参考规律。WTW 冻结权重对新增参数的跟踪能力，以及各步态在扰动后是否能帮助恢复，需用实际接触和对照实验验证。 [论文 Methods](https://www.nature.com/articles/s42256-025-01065-z)

## 六步态版本验证记录

2026-12-01，在本机 `isaaclab` Conda 环境、RTX 4090（物理 GPU 1，使用 `CUDA_VISIBLE_DEVICES=1`）上完成短训与回放。训练使用混合粗糙地形、8 个并行环境，每个环境采集 24 次高层决策，共 192 条高层转移，完成一次 PPO 更新。日志确认观测维度为 44，策略输出为 6 类，检查点成功保存并重新加载。

随后在平地上用 2 个环境各回放 40 次决策，即每个环境 8 秒仿真时间。累计 80 次选择分别为 Trot 28、Run 7、Bound 23、Pronk 11、Limp 1、Hop 10，未触发摔倒判定，观测和奖励均为有限数值。此次验证覆盖六个命令档案及训练、保存、加载流程；粗糙地形恢复能力、抗扰动能力和训练收敛仍需单独评估。

这批旧 44 维流程测试的检查点、临时日志和 CSV 已按要求清理，不适用于当前 45 维实现。使用本文前面的训练与回放命令，以及当前完整实验中的 `highlevel/best.pt` 和配套 `lowlevel.pt`。
