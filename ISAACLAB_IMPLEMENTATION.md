# Walk These Ways Go2 的 Isaac Lab 实现

这个工程将上游 Go2 的步态条件策略接入 Isaac Lab 3.0 PhysX。回放入口直接加载上游发布的策略和电机网络。训练入口使用相同的仿真环境、历史观测和执行器接口，通过 RSL-RL 训练一个新的 PPO 基线。本文对应上游提交 `d003207` 和工作区中的 Isaac Lab 移植。

## Learning to Adapt 底层观测

训练时用 `--lowlevel-observation paper69` 选择单帧 69 维输入。字段依次为机身竖直方向、关节位置、机身角速度、关节速度、机身线速度、速度指令、关节力矩、实测接触、机身高度、期望接触、足端参考 Z、X、Y。四足顺序为 FL、FR、RL、RR。X 和 Y 使用世界坐标轴下相对机身的位置，Z 使用相对地形块的高度。Go2 由现有步态时钟提供接触相位，根据自身髋部几何生成足端参考。 [论文](https://www.nature.com/articles/s42256-025-01065-z)

`paper69` 使用带归一化的单帧 MLP，训练从随机权重或同类型检查点开始。回放及高层接入时根据底层检查点自动恢复观测类型。当前 Isaac Lab 版从仿真读取机身速度和高度，实机使用需要接入状态估计器。Go2 的执行器和 TFGait 调度仍使用本工程实现。 [观测代码](isaaclab_port/paper_locomotion.py)

`--lowlevel-observation wtw-paper69 --lowlevel-init pretrained` 使用上游 WTW 网络处理原有 2100 维历史，同时将单帧 69 维观测送入额外的关节动作分支。新分支的输出层初始化为零，从指定的历史观测得到的初始关节动作与上游 WTW 一致。之后 PPO 联合更新原网络和新分支。两类输入随检查点自动恢复。 [策略代码](isaaclab_port/wtw_actor.py)

`--lowlevel-observation wtw73 --lowlevel-init pretrained` 在 WTW 每帧 70 维观测末尾追加机身坐标系下三轴线速度，30 帧组成 2190 维历史。适应网络和动作网络的第一层按帧复制原权重，新速度列从零初始化。当前仿真从 Isaac Lab 读取机身速度。 [策略代码](isaaclab_port/wtw_actor.py)

最新底层训练采用上游 WTW 结构与权重初始化，在平地微调，并定期检查策略行走稳定性。已定位旧模型动作幅度失控、足端净接触力混入自碰撞与倒置漏判问题，详见 [故障定位与平地第一阶段训练](isaaclab_port/FLAT_STAGE1.md)。

起步下沉与六个运动步态的切换测试见 [专项记录](runs/isaaclab_archive/go2_robust_20261203/README.md)。同条件对照确认上游 WTW 权重在本 Isaac Lab 移植中也会起步下沉。之后两套底层各完成 600 次联合训练。TFGait 与 BGS 在原条件下分别跌倒 4 次和 3 次，在保留条件下分别跌倒 1 次和 5 次，两套平地 Trot 起步均零跌倒。根据保留条件的结果，本次七动作高层仿真训练使用冻结的 TFGait 底层。[完整对照](runs/isaaclab_archive/go2_transition_training_20261203/REPORT.md)

新高层以 `--enable-stand` 开启第七个动作，保留现有 70 维底层观测和原六动作模型的回放入口。Stand 通过 Trot 减速，在 0.6 秒减速后用 0.6 秒将关节控制平滑交给站立 PD；退出时接回 Trot 并逐渐恢复速度。控制器将真实速度命令与底层减速命令分开，训练奖励仍按用户目标速度计算。高层训练包含约 20% 停车命令、10% 原地转向命令和 70% 行走命令。[平地预检](runs/isaaclab_archive/go2_stand_preflight_20261203/replay.summary.json)

早期七动作高层使用冻结的 TFGait 底层与 PD 站立控制。第 400 轮检查点在平地和粗糙地形采用 0.5 → 0 → 0.8 → 1.2 m/s 的速度序列独立评估。评估结束后暂停该高层任务，转入底层学习 Stand 的实验。[第 400 轮评估](runs/isaaclab_archive/go2_stand_selector_20261203/evaluation_0400/results.json) · [旧高层状态](runs/isaaclab_archive/go2_stand_selector_20261203/status.json)

底层学习 Stand 使用 `--training-stage flat-stand`，从已评估的 TFGait 底层开始。训练在平地保留六种运动步态、变速和随机切换，并加入零速站立、行进后停车及再起步回合。当前 70 维底层观测中原恒为零的命令通道承载 Stand 进度，四个足端参考在站立阶段表示支撑。启动接管完成后，站立与运动始终执行 actor 的关节输出。奖励在站立阶段增加四足接触、静止和名义姿态目标，同时沿用原运动奖励。底层检查点通过 `learned_stand` 元数据选择该控制方式，旧检查点依旧执行对应的原有控制策略。[底层训练状态](runs/isaaclab_archive/go2_learned_stand_lowlevel_20261203/status.json)

2026-12-03 已核对用户提供的 TFGait 全文，并将两种过渡调度器接入 WTW。原固定时间实现保持为默认选项。冻结同一底层的正式比较结果保存在 [切换调度器对照](runs/isaaclab_archive/go2_transition_compare_20261203/matched_entry/REPORT.md)，运行进度见 [对照状态](runs/isaaclab_archive/go2_transition_compare_20261203/matched_entry/status.json)。以下记录论文依据与移植边界。

2026-12-03 已将第一阶段扩展为稳定步态、随机热切换和变速联合训练，并启动两种调度器各自的等预算底层训练。见 [训练与评估报告](runs/isaaclab_archive/go2_transition_training_20261203/REPORT.md)、[当前后台状态](runs/isaaclab_archive/go2_transition_training_20261203/status.json)。这里的新训练不能与先前冻结底层的对照结果混为一谈。

根据用户要求，本轮已改为两分支并行调度，均使用物理 GPU 1。切换调度时 BGS 已完成 600 轮，因此保留其训练结果和进行中的冷启动检查，同时启动 TFGait 正式训练；随后 BGS 的评估与 TFGait 的训练/评估并行。接管脚本为 [parallel_transition_jobs.py](isaaclab_port/parallel_transition_jobs.py)，原串行调度器状态保存在实验目录的 `serial_supervisor_state.json`，接管信息见 `parallel_execution.json`。只终止了本实验旧调度器，未中断其仿真子进程，也未重复启动 BGS 训练。

### 平地底层联合训练

`--training-stage flat-transition` 采用每回合 16 秒的平地训练。所有回合从 Trot 起步，沿用 0.6 秒站立 PD 与 0.6 秒平滑接管，第一次目标步态请求安排在 2.6–3.6 秒，以覆盖完整起步过程。25% 回合在首次请求后持续执行同一步态，其余回合每隔 2–4 秒随机请求不同步态；过渡未完成时不接收下一次请求。稳定回合同样会变速，它们保持的是步态类别。

前向速度在 0.5–1.2 m/s，侧向在 ±0.1 m/s，偏航角速度在 ±0.2 rad/s；速度命令每 3–5 秒重采样，并在 0.02–0.5 秒内线性变化。通过随机请求时间自然改变进入相位，切换时不重置公共相位、四腿时钟或策略历史。以上比例、时长和范围是本工程的训练设计，并非声称全部照搬论文超参数。

实现位于 [transition_curriculum.py](isaaclab_port/transition_curriculum.py)。`transition_sampling.json` 记录调度器接受的切换次数和 6×6 有向步态对矩阵；对角线为零。该统计表示训练采样覆盖，不表示每次过渡都成功完成。正式训练要求覆盖全部 30 对，之后仍需要通过独立闭环测试。

本轮 BGS 与 TFGait 都从同一原始检查点和 critic 开始，新训练阶段重置优化器与迭代计数。各自使用 512 环境、600 次 PPO 更新，即每分支 7,372,800 个环境步；actor 学习率为 3e-6。先完成实际跨过首次切换时刻的短训练、保存和加载检查，再开始正式训练。脚本依次使用物理 GPU 1，保留源码快照、命令和 SHA256。

```bash
conda activate isaaclab
python -B isaaclab_port/train_transition_policies.py \
  --checkpoint runs/isaaclab_archive/go2_robust_20261203/transition_refine_02/latest.pt \
  --physical-gpu 1 --num-envs 512 --iterations 600 \
  --output runs/isaaclab/go2_transition_training_repeat
```

每个分支训练后自动执行 Trot 冷启动检查，以及原速度/进入时刻和保留速度/进入时刻各 270 组的切换测试。保留测试使用 0.6/0.9/1.1 m/s 与 3.8/4.2/4.6 秒首次切换时间。两个新策略权重不同，评估时第一次切换前状态不要求完全相同；它们的差异属于训练结果。训练中跌倒重置也会造成两分支实际采样轨迹不同，因此比较使用相同分布和总训练步数，不宣称逐帧相同。底层通过验收前不启动新高层训练。

### TFGait 全文核对与两种过渡方案

论文：[TFGait 本地 PDF](../TFGaitStable_and_Efficient_Adaptive_Gait_Planning_With_Terrain_Recognition_and_Froude_Number_for_Quadruped_Robot.pdf)，第 III-D 节，印刷页 9222–9223，公式（4）–（6）。

TFGait 定义 `Fr(v) = v² / (g * l_leg)`，其中 `v` 是当前机身速度，`l_leg` 是大腿和小腿长度之和。该长度不是瞬时站立高度。过渡时长为：

```text
T_trans = (T1 + T2) / 2 * (1 - Fr(v) / (Fr(v_max) + 1))
w2 = clamp(t_elapsed / T_trans, 0, 1)
w1 = 1 - w2
T = w1 * T1 + w2 * T2
r = w1 * r1 + w2 * r2
p = w1 * p1 + w2 * p2
```

这里 `T` 为步态周期，`r` 为支撑比例，`p` 为各腿相位偏移；权重仅在过渡阶段变化。论文原型使用 `v_max = 2.5 m/s`，这是原型设定，移植到 Go2 时需要显式配置、验证，不能直接视为当前底层策略已验证的速度上限。计算时还需要处理测量速度超出所设上限的情况，防止负过渡时长；限速、限幅均应作为移植中的工程处理注明。

当前 Go2 URDF 的大腿和小腿长度各为 0.213 m，所以 `l_leg = 0.426 m`。当前 Trot 为 3 Hz，Run 为 4 Hz。仅以论文的 `v_max = 2.5 m/s` 作算例，Trot→Run 的 `T_trans` 分别为：

| 当前速度（m/s） | 计算过渡时长（s） |
|---|---:|
| 0.5 | 0.2847 |
| 0.8 | 0.2738 |
| 1.0 | 0.2637 |
| 1.2 | 0.2514 |

这些数值是公式计算结果，不是仿真稳定性结果。TFGait 调整的是周期，接入 WTW 时应使用 `frequency = 1 / T`，不能把步频直接做线性插值后称为同一个公式。论文的相位偏移采用相对参考腿的延迟定义，WTW 的 `phase/offset/bound` 是相加偏移，需要统一四腿顺序、相位正负和公共相位基准；相位跨周、重置和过渡完成也需单独验证。

方案 A 是借鉴 Learning to Adapt 的 BGS：管理逐腿相位，混合周期与支撑比例，依据 Fr 和前后步态的稳定性指标调整过渡进度。该方法本身也使用 Fr。现有 `learning_to_adapt` C++ 中的 `BIOSYNCSTATIC` 分支可以作为实现参考，但其 Fr 使用名义机身高度，不能与 TFGait 的最大腿长混用。若引入完整 BGS 的接触和足端位置参考，需修改底层观测并重新训练；保持 70 维 WTW 观测的版本只能称为兼容移植。

方案 B 是将上面的 TFGait 公式（4）–（6）接入 WTW，先独立比较过渡机制。TFGait 完整框架还包含地形识别、地形相关步态限制、CoT 选择及 MPC/WBC；仅移植 Fr 调度器不等于完整复现。其平地 CoT 实验中 0.8 m/s 的换步点也不能直接当作本工程 Trot/Run 的阈值。

两种调度器应先使用相同底层检查点、速度序列、目标步态和随机种子，与现有固定时长插值比较。当前六类步态需覆盖 30 对有向切换；记录切换后 1 秒的滚转/俯仰 RMSE、跌倒、最低高度、接触状态、速度误差和力矩峰值。进一步微调时使用相同训练预算，并用未参与调参的种子复验。Stand/起步接管单列测试，不能用运动中的过渡公式取代站立训练和接管验证。

实际入口为 `--transition-method fixed|bgs|tfgait`。`fixed` 保留既有插值；`bgs` 按原 C++ 的 `BIOSYNCSTATIC` 分支实现，以 `C=exp(-2*Fr)` 计算帧数，按前后支撑时长平方之比决定离散推进量；`tfgait` 按上述式（4）–（6）计算。BGS 的时钟推进按原代码混合频率，而输入策略的周期按原代码混合周期；TFGait 的时钟频率为混合周期的倒数。两者都锁定未完成的过渡，并对完成进度限幅，防止数值超调。

四腿时钟使用显式映射：从 WTW 三参数还原 FL/FR/RL/RR 四腿偏移后，BGS 在 FL 参考系插值 `[0,1)` 的相位超前，TFGait 在该参考系插值 `[0,1)` 的相位延迟，再转为时钟相位。FL 的公共相位锚点保持连续，过渡不会重置振荡器或策略历史。策略仍接收 WTW 三个组合参数，以兼容现有 actor，但四腿物理时钟不再直接从过渡中的三参数推导。半周期的相位超前和相位延迟有不同插值方向；只对 WTW 三参数插值会丢失这个区别。旧 fixed 保留原有最短圆弧 smoothstep，作为明确的工程基线。

实现位于 [gait_transition.py](isaaclab_port/gait_transition.py)，可用于高层选择器，也可配合低层训练的 `--train-switches`。它保留 70 维 WTW 输入和同一神经网络，不生成足端 Cartesian 参考。无仿真单元检查覆盖论文数值算例、周期/频率区别、BGS 方向不对称、过渡锁定、局部重置及全部 30 对步态端点。`--transition-trace` 在选择器回放旁写出 50 Hz `.steps.csv`，终止帧姿态和力矩在自动重置前采集。

重复完整冻结底层对照：

```bash
conda activate isaaclab
python -B isaaclab_port/compare_transitions.py \
  --checkpoint runs/isaaclab_archive/go2_robust_20261203/transition_refine_02/latest.pt \
  --physical-gpu 1 --speeds 0.5 1.0 1.2 \
  --output runs/isaaclab/go2_transition_compare_repeat
```

脚本依次运行三种方法，全部使用物理 GPU 1。每种方法每个速度运行 90 环境，覆盖 30 个有向步态对与 3.6/4.0/4.4 秒首次切换时间，后者改变进入相位；每环境执行源→目标→源，共 13.2 秒。该三组时间不是三个独立随机种子。前 2.6 秒统一用 fixed 调度器，避免进入源步态的方法不同影响热切换比较；`--transition-warmup-seconds` 控制此选项，普通回放默认 0。比较脚本校验各环境第一次热切换前的全段姿态、速度和参考相位，与基线最大差值超过 1e-5 则直接停止，不输出混合进入状态的排名。第二次切换会包含第一次切换产生的真实后续影响。

脚本保存原始命令、检查点和源码 SHA256、源码快照、逐决策与逐低层步数据，并在运行中检测源码变化，防止不同代码的结果混入同一对照。完成后运行 `python -B isaaclab_port/summarize_transitions.py --input <比较目录>`，汇总三方法共同满足进入条件的首次切换并导出 PNG/PDF 图及失败明细。根实验目录中的三参数插值预实验保留为诊断记录，最终比较以 `matched_entry` 为准。

2026-12-03 的 Demo 复查已完成：修复手动重置时的历史缓存、悬空起步及真实航向跟踪；多组底层短训未优于原第 400 轮权重，最终保留该权重配合修正的控制器。六步态均完成平地 8 环境×10 秒测试和各 8 秒网格视频，无失稳终止。Limp 的周期摆动更大，仅作为恢复候选单列验收，不等同于常规精确行走。见 [最新报告与视频](runs/isaaclab_archive/go2_grounded_validated_20261202/lowlevel/REPORT.md) 和 [故障定位记录](runs/isaaclab_archive/go2_grounded_validated_20261202/lowlevel/audit/AUDIT.md)。

高层已在物理 GPU 1 完成从头训练：混合地形、128 环境、2000 次 PPO 更新、45 维观测和六类动作。独立评估与固定 Trot 对照已完成，选中第 500 轮模型；平地和粗糙地形各 10 秒网格 Demo 已录制。见 [高层结果与视频](runs/isaaclab_archive/go2_grounded_validated_20261202/highlevel/REPORT.md)、[最终状态](runs/isaaclab_archive/go2_grounded_validated_20261202/highlevel/status.json) 和 [训练日志](runs/isaaclab_archive/go2_grounded_validated_20261202/highlevel/train.log)。此前底层的 2000 次更新目标尚未完成，不能将高层训练进度计入该目标。

2026-12-03 已按要求清理旧测试、失败候选和过期 Demo，关键诊断证据归档至最新实验的 `lowlevel/audit/`，保留原始最佳模型、必要资源与最新完整训练结果。删除清单见 [清理记录](runs/isaaclab_archive/go2_grounded_validated_20261202/cleanup_20261203.json)。

高层新增 [16 秒变速 Demo](runs/isaaclab_archive/go2_grounded_validated_20261202/highlevel/evaluation/variable_speed_demos/REPORT.md)，速度为 0.5 → 0.8 → 1.2 → 0.5 m/s，每段 4 秒。采用同一已训练模型，保留原固定速度评估作为对照。

## 从哪里读代码

| 文件 | 职责 |
|---|---|
| [isaaclab_port/run.py](isaaclab_port/run.py) | 解析参数、启动 Isaac Sim、加载模型、运行回放或训练 |
| [isaaclab_port/go2_env.py](isaaclab_port/go2_env.py) | Go2 资产导入、并行场景、步态时钟、历史观测、执行器、奖励和环境重置 |
| [isaaclab_port/README.md](isaaclab_port/README.md) | 运行参数、CPU 和 GPU 验证结果 |
| [原版 play.py](scripts/play.py) | 上游的预训练模型加载方式和演示命令 |
| [原版 legged_robot.py](go2_gym/envs/base/legged_robot.py) | 观测字段顺序、步态时钟和电机网络的移植参考 |

```mermaid
flowchart LR
    SIM["Go2 PhysX 状态"] --> OBS["每步 70 维观测"]
    CMD["速度与步态命令"] --> OBS
    OBS --> HIST["最近 30 帧，展开为 2100 维"]
    HIST --> ADAPT["预训练适应模块"]
    HIST --> BODY["预训练动作网络"]
    ADAPT --> BODY
    BODY --> TARGET["12 个关节目标"]
    TARGET --> MOTOR["电机网络与力矩限幅"]
    MOTOR --> SIM
```

## 仿真与动作

`use_urdf()` 把上游 Go2 URDF 的网格引用解析为本地绝对路径，再由 Isaac Sim 导入临时 USD。环境使用程序生成的平地，回放和训练均可在无界面模式下运行。`--collision-only` 跳过外观网格导入，保留碰撞几何和惯性。机身和四个足端的接触传感器按 USD 中的实际刚体路径绑定。

策略的关节顺序为 **FL、FR、RL、RR**，每腿依次为 hip、thigh、calf。环境按关节名称建立索引，适配 PhysX 内部的关节排列。物理步长为 **5 ms**，每 **4 个物理步**刷新一次策略动作，因此策略频率为 **50 Hz**。

网络输出的动作先裁剪到 `[-10, 10]`，髋关节乘以 `0.125`，大腿和小腿关节乘以 `0.25`。缩放后的偏移经过延时队列，再加上名义站姿得到目标关节角。默认延时为 **6 个物理步，即 30 ms**。

电机网络 `resources/actuator_nets/unitree_go1.pt` 每个物理步运行一次。每个关节输入当前和前两步的位置误差，以及当前和前两步的关节速度，输出经模型力矩上限裁剪后交给 PhysX。`--actuator pd` 可改用显式 PD 控制。

## 预训练策略与步态观测

每个策略步按以下顺序拼接观测：

| 字段 | 维数 | 处理方式 |
|---|---:|---|
| 投影重力 | 3 | 在机器人机身坐标系表达 |
| 速度和步态命令 | 15 | 每个字段按上游配置缩放 |
| 关节位置偏差 | 12 | 实际关节角减去名义站姿 |
| 关节速度 | 12 | 乘以 `0.05` |
| 当前和上一帧动作 | 24 | 各 12 维 |
| 步态时钟 | 4 | 四足按相位和支撑占比生成正弦时钟 |

相位随步频和控制时间步推进，`phase / offset / bound` 决定四足的相位偏移，`duty` 决定支撑占比。回放可选择 pronking、trotting、bounding 或 pacing。环境在每个仿真控制步只写入一次观测历史，单个并行环境重置时会清除该环境的历史和执行器缓存。

最近 **30 帧 × 70 维**展平后送入 `adaptation_module_latest.jit`。其输出与同一份历史拼接，再传入 `body_latest.jit` 得到 12 维动作。两个模型位于 `runs/gait-conditioned-agility/pretrain-go2/train/142238.667503/checkpoints/`。

## PPO 训练与检查点

训练时，各并行环境在重置时采样前向速度、侧向速度、偏航速度、步频和步态类别。奖励鼓励速度跟踪和足端接触与参考相位一致，同时惩罚力矩平方、动作变化、机身倾斜和终止。机身接触力超过 1 N 或高度低于 0.05 m 会触发终止，单回合最长 20 秒。

RSL-RL 的 actor 和 critic 都使用 2100 维历史。actor 隐藏层为 `[512, 256, 128]`，critic 为 `[256, 128]`。每轮从每个环境采集 24 步，执行 4 个优化 epoch，每个 epoch 分 4 个 minibatch。训练目录保存 TensorBoard 日志和 `latest.pt`，用 `--checkpoint` 可加载该格式继续训练或回放。

该训练入口实现的是基于历史观测的 PPO 基线。上游 PPO-CSE 使用特权观测、域随机化和命令课程，这些组件尚未移植。上游 TorchScript 权重和此训练入口生成的检查点有各自的加载路径。

## 运行与验证

从项目根目录执行：

```bash
conda activate isaaclab
python isaaclab_port/run.py --device cuda:0 --viz none --collision-only \
  --gait pronking --num-envs 2 --steps 400
python isaaclab_port/run.py --mode train --device cuda:0 --viz none --collision-only \
  --num-envs 32 --iterations 1 --output runs/isaaclab/go2_gpu_smoke
```

| 验证项目 | 结果 |
|---|---|
| CPU 上游 pronking 回放 | 1 个环境运行 8 秒，平均前向速度 1.301 m/s，0 次终止重置 |
| CPU 上游 trotting 回放 | 2 个环境各运行 8 秒，平均前向速度 1.389 m/s，0 次终止重置 |
| RTX 4090 上游 pronking 回放 | 2 个环境各运行 8 秒，平均前向速度 1.306 m/s，0 次终止重置 |
| RTX 4090 PPO 测试 | 32 个环境共采集 768 步，完成 1 次参数更新并保存检查点 |

回放目标前向速度均为 **1.5 m/s**。上述为早期接口验证记录，其临时 CSV 已清理；当前保留的逐步数据见最新底层报告。[更多运行参数](isaaclab_port/README.md)

这些结果验证了平地闭环回放和 GPU 训练管线，不能替代训练后策略的效果评估。GUI 和实机表现尚待验证。

## 5000 轮底层基线评估与六步态视频

2026-12-01 对本工程训练得到的最终底层 PPO 检查点完成六步态评估：平地和混合地形各 8 个并行环境，每种步态每个环境 10 秒，目标前向速度统一为 1.0 m/s。平地实际平均前向速度仅约 0.045～0.099 m/s，混合地形上接近零，并存在翻倒、异常姿态与频繁终止，尚未达到稳定行走要求。

另为六个步态命令各录制了一段 8 秒、25 FPS 的平地视频，保留失败和重置过程。原环境的机身接触/高度终止条件会漏判部分侧翻、倒置，因此评估新增直立与倒置比例，不能将“没有触发终止”当作成功。此次检查点属于随机初始化的 Isaac Lab 简化 PPO 基线，评估结论不代表上游预训练 WTW 模型的能力。

该失败基线的模型和视频已清理，保留的平地/混合地形汇总见 `runs/isaaclab_archive/go2_grounded_validated_20261202/lowlevel/audit/baseline5000/`。当前可用模型和六段视频见上方最新底层报告。复现参数见 [运行说明](isaaclab_port/README.md)。
