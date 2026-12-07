# Unitree Go2 自适应步态控制

本项目基于 Walk These Ways（WTW）的 Go2 移植，在 Isaac Lab 3.0 中训练和评估四足运动控制。底层学习如何执行指定步态，TFGait 负责平滑切换，高层根据速度指令和机器人状态选择步态。项目目标是让 Go2 能稳定起步和停车，在低速优先使用 Trot、高速在有实际收益时使用 Run，并在地形或扰动改变时选择合适的恢复步态。 [原始 WTW](https://github.com/Improbable-AI/walk-these-ways) · [上游 Go2 移植](https://github.com/Teddy-Liao/walk-these-ways-go2)

## 控制架构

```mermaid
flowchart LR
    A["速度指令与机器人状态"] --> B["高层步态选择"]
    B -->|运动步态| C["TFGait 调度"]
    C -->|周期、支撑比例、四腿相位| D["重新训练的 WTW 底层"]
    B -->|Stand| E["规则 PD 站立"]
    D --> F["Go2 关节控制"]
    E --> F
```

- **底层策略**以 50 Hz 运行。WTW 的标准输入为每帧 70 维、共 30 帧的历史观测，包含机身重力方向、关节状态、历史动作、速度及步态指令和步态时钟。策略输出 12 个关节目标偏移，由仿真电机网络执行。当前从零训练的七种运动步态是 Trot、Run、Bound、Pronk、Limp、Hop 和 Pace。 [底层策略](isaaclab_port/wtw_actor.py) · [Go2 环境](isaaclab_port/go2_env.py)
- **TFGait 调度器**根据机身速度和腿长计算弗劳德数，用它调整过渡时长，再混合周期、支撑比例和相位。切换沿用已有步态时钟和底层观测历史。工程使用 TFGait 的过渡调度部分，目标步态由高层决定。 [TFGait 论文](https://ieeexplore.ieee.org/document/10766928/) · [调度实现](isaaclab_port/gait_transition.py)
- **高层步态选择**支持冻结底层后训练独立的 PPO 策略，也支持 66 维观测和规则 PD Stand。当前已有的高层入口支持 Trot/Run 对照和六种运动步态加 Stand 的配置。Pace 已纳入七步态底层，接入高层属于后续工作。 [高层实现](isaaclab_port/gait_adaptation.py) · [高层配置与回放](isaaclab_port/GAIT_ADAPTATION.md)

## 之前的训练思路与结果

| 阶段 | 做法 | 对下一步的影响 |
|---|---|---|
| 底层移植与起步修正 | 将上游 WTW 权重和电机网络接入 Isaac Lab，先在平地独立检查固定步态，再逐步加入变速和热切换。对照固定时长、BGS 和 TFGait，并检查起步下沉和触地误差。 | 起步、稳态和热切换需要分别验收。1200 轮底层作为早期对照保留。 [平地底层记录](isaaclab_port/FLAT_STAGE1.md) |
| 早期高层实验 | 冻结底层训练步态选择，尝试 66 维输入、论文形式的奖励、提高前向速度跟踪权重、增加高速样本以及规则 PD Stand。用同一条速度指令分别强制 Trot 和 Run，检查实际运动和奖励。 | 高层的选择取决于当时底层的闭环表现。固定 Run 能跑好时，从 Trot 切入 Run 仍可能出现更大的跟踪误差，单看稳态结果不足以判断高层会怎样选。 [高层实验说明](isaaclab_port/GAIT_ADAPTATION.md) |
| 强化低速 Trot 和高速 Run | 从上游 WTW 权重微调，训练时在 1.5 m/s 两侧分别采样 Trot 和 Run，并练习双向过渡。逐个评估 200、400、600 轮，又从 400 轮续训至 2000 轮。 | 400 轮在一组固定步态测试中将 2.0 m/s Run 的前向 RMSE 降到 0.059 m/s。继续训练后，在跨过 1.5 m/s 再切入 Run 的同条件回放中，2.0 m/s 指令下的实际均速从约 2.01 降到 1.80 m/s。训练分界并未形成稳定的奖励分界，检查点应按独立回放挑选。 |
| 七步态底层从零重训 | 用随机初始化的 WTW 网络训练七种固定步态，按步态分别扩展速度课程，并使用足端力、足端速度接触奖励和适配网络监督。每回合只选一种步态，回合内可以重采样速度。 | 当前正式底层实验采用 4096 个并行环境、每环境每轮 21 步，目标 30,000 轮，每 3000 轮保存。固定步态结果将用于筛选下一阶段底层。 [WTW 论文附录](https://arxiv.org/pdf/2212.03238#page=14) |

实验日志、检查点和逐步回放保存在本机 `runs/isaaclab/`，其中 `training_config.json` 记录有效配置，`run.log` 记录训练过程。上述历史数字为对应协议下的仿真结果。

## 下一阶段训练方案

### 1. 先验证重新训练的底层

按固定步态评测七种运动方式，分别记录速度误差、跌倒、触地和姿态。Trot 和 Run 需要在相同的速度指令下对照，包含低速、目标高速、冷启动和加速后的稳态。根据这些指标选择底层检查点，再将其冻结接入 TFGait。对同一速度变化测试不同切入时刻，同时检查切换后第一秒和后续稳态。如果问题集中在切换段，再针对这些条件短训，并复测固定步态以确认原有能力。

### 2. 用 TFGait 执行切换，训练高层决策

高层先在平地验证 Stand、Trot 和 Run 的选择，再视底层验收结果加入恢复步态和混合地形。前向指令计划覆盖 **0–2 m/s**，分别采样精确零速、低速、高速、连续加减速、转向和停车，混合地形阶段增加扰动和地形变化。高层的训练场景、采样比例、决策频率、训练预算和奖励权重由本项目根据 Go2 的回放结果设定。低速和高速的期望步态用于评估效果，训练时由状态和奖励引导选择。

### 3. 参考 Learning to Adapt，按 Go2 表现设计奖励

参考论文的速度跟踪、能效、力矩饱和、足端接触误差、步态周期外功及切换代价等指标。第一轮高层奖励以**速度跟踪、能耗和机身稳定性**为主，加入跌倒与实际切换成本。先用固定系数对各速度档计算同一套奖励，通过同状态的 Stand/Trot/Run 回放检查各项贡献，再决定是否加入接触、力矩饱和或外功项。现有 `fixed-power-v8` 可以作为初始对照，后续按实际效果校准。 [Learning to Adapt 论文](https://www.nature.com/articles/s42256-025-01065-z) · [现有奖励实现](isaaclab_port/gait_adaptation.py)

验收重点是零速时能稳定站住，低速 Trot 能准确跟踪，高速 Run 的跟踪或稳定性确有优势，起停和切换时少跌倒、少抖动。在未参与调参的速度序列、地形和初始状态上，将高层与固定 Trot、固定 Run 和简单速度规则比较。评测同时记录**请求步态、实际执行步态、各速度档误差、功耗、切换次数和跌倒次数**，并录制含变速、停车和再次起步的 Demo。

## 在 Isaac Lab 运行

在仓库根目录使用已安装 Isaac Lab 3.0、RSL-RL 和 CUDA PyTorch 的 `isaaclab` 环境。先用上游权重进行平地回放。 [环境与运行说明](isaaclab_port/README.md)

```bash
conda activate isaaclab
export OMNI_KIT_ACCEPT_EULA=YES

python -B isaaclab_port/run.py --mode play --device cuda:0 --viz none \
  --terrain flat --collision-only --gait trotting --vx 0.8 --steps 350
```

下面记录了七步态实验工作区的从零训练命令，执行需要带有 `wtw-fixed` 和 `--wtw-paper-config` 的训练入口。复现实验时将输出目录指向新的位置。

```bash
python -B isaaclab_port/run.py --mode train --training-stage wtw-fixed \
  --train-gaits wtw-seven --wtw-paper-config --lowlevel-init random \
  --device cuda:0 --viz none --terrain flat --collision-only \
  --domain-randomization train --lowlevel-hz 50 --actuator network \
  --gait trotting --spawn-height 0.34 --num-envs 4096 \
  --lowlevel-rollout-steps 21 --iterations 30000 --lowlevel-save-interval 3000 \
  --output runs/isaaclab/go2_wtw_seven_new
```

对训练产生的检查点，可用 `--mode play --checkpoint 路径 --gait-suite` 逐个回放固定步态。高层通过 `--lowlevel-checkpoint` 指定已验收的底层，通过 `--transition-method tfgait` 使用同一调度器训练和回放。 [高层运行命令](isaaclab_port/GAIT_ADAPTATION.md) · [实现细节](ISAACLAB_IMPLEMENTATION.md) · [Demo 网格地板](resources/isaaclab_grid/README.md)

## 仓库目录

| 路径 | 内容 |
|---|---|
| [isaaclab_port](isaaclab_port/) | Isaac Lab 环境、底层与高层 PPO、步态调度、评测和录制 |
| [go2_gym](go2_gym/) · [go2_gym_learn](go2_gym_learn/) | 上游 Isaac Gym 环境和原始 PPO/CSE 训练实现 |
| [go2_gym_deploy](go2_gym_deploy/) | 上游 Go2 真机接口，使用 Unitree SDK2 和 LCM |
| [resources](resources/) | Go2 URDF、电机网络和仿真资源 |
| [上游 Go2 权重](runs/gait-conditioned-agility/pretrain-go2/) | 上游发布的动作网络和适配网络 |

本项目当前报告的训练结果来自 Isaac Lab 仿真。上游 Isaac Gym 的训练、PC 和 Jetson 部署步骤见原仓库文档。 [上游 Go2 训练与部署](https://github.com/Teddy-Liao/walk-these-ways-go2#readme)

## 致谢与许可

感谢 WTW 作者 Gabriel B. Margolis 和 Pulkit Agrawal，以及 Teddy-Liao 和 Go2 移植的贡献者 Leolar、Jony、Peter 和 Simonforyou。项目许可见 [LICENSE](LICENSE) 与 [第三方许可](LICENSES/)。
