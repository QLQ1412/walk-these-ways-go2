# 底层策略故障定位与平地第一阶段训练

2026-12-03 的最新修正、分级验收及视频见 [底层结果](../runs/isaaclab_archive/go2_grounded_validated_20261202/lowlevel/REPORT.md)；高层已完成从头训练与 Demo 录制，见 [高层结果](../runs/isaaclab_archive/go2_grounded_validated_20261202/highlevel/REPORT.md)。底层保留第 400 轮原权重，并修复观测重置、初始高度与航向闭环；多组微调候选未被选用。详细对照见 [复查记录](../runs/isaaclab_archive/go2_grounded_validated_20261202/lowlevel/audit/AUDIT.md)。

## 已确认的问题

之前约 5000 轮的训练使用随机初始化的 `2100 → 512 → 256 → 128 → 12` 普通 MLP。它接收 WTW 历史观测，但没有继承上游适应网络、动作网络的结构与权重。运行管线通过短测，不等于该策略能够从头学到稳定运动。

对同一份全零启动历史进行 CPU 对照，上游 WTW 最大动作绝对值约为 **1.049**，旧训练模型为 **55.451**。旧环境会将动作裁剪至 ±10，再分别乘以 hip 0.125、其他关节 0.25 的目标角偏移尺度。动作持续饱和会带来最高 2.5 rad 的目标偏移，能解释刚启动时的异常动作。

使用上游策略在真实仿真中采集的 150 帧历史输入，旧模型最大输出约为 **4113.87**，约 **77.2%** 的关节动作超过 ±10；上游模型和短训后的新模型均没有超过 ±10。该对照用于定位策略输出异常，不将这些输入视为旧模型自己的稳态观测分布。

另有两个接口/约束问题：

- 旧代码使用包含自碰撞影响的足端总净接触力，并按 `Fz > 1` 判断支撑。总净力的竖直分量在测试中主要为负，直接取绝对值又会使四足几乎一直被判为接地。最终修正是：在传感器配置中精确过滤 `/World/Ground/terrain/mesh`，使用 `force_matrix_w` 的地面接触力判断支撑。过滤必须使用碰撞网格的完整路径，宽泛的 Xform 路径测试未返回正确数据。Trot 诊断中，过滤后四足平均地面竖直力约为 34.5、40.9、31.3、34.1 N，接地占比约为 49%、48%、47%、48%。低层奖励、回放统计和高层接触观测都改为读取过滤后的地面力。
- 旧姿态代价仅包含投影重力的 x/y 分量，完全倒置时为零，且没有角度终止条件。新阶段加入投影重力 z 分量，机身偏离直立超过 60° 会终止。原接触/最低高度终止条件保留。测试中将机器人旋转 180° 后，确认会终止且奖励为负。

旧训练还出现探索标准差从 0.5 增长到约 7.14 的情况。它与大幅动作输出一起表明策略已失控，但仅凭这条日志不能确定唯一根因。

## 新策略与训练配置

`wtw_actor.py` 使用可训练的 PyTorch 网络重建上游两部分结构：

```text
2100 维历史 → adaptation [256, 128, 2] → 2 维潜变量
历史拼接潜变量 → body [512, 256, 128, 12] → 12 个关节动作
```

初始化严格加载上游两份 JIT 的 state_dict。随机输入上的输出一致性检查通过，且两个网络均能反向传播。适应网络和动作网络均参与 PPO 更新。这仍然是 Isaac Lab 下的 PPO 微调，没有完整重现原版 PPO-CSE 的特权教师和适应模块监督训练。

第一阶段配置：

| 配置项 | 设置 |
|---|---|
| 物理显卡 | GPU 1，子进程中映射为 `cuda:0` |
| 地形 | 仅平地 |
| 并行环境 | 512 |
| 训练目标 | 2000 次 PPO 更新，分段执行 |
| 步态命令 | 每次重置均匀采样六个固定档案 |
| 运动命令 | 前进 0.5～1.2 m/s，侧移 ±0.1 m/s，转向 ±0.2 rad/s |
| 策略学习率 | 1e-5 |
| 价值网络学习率 | 3e-4 |
| 探索标准差 | 固定 0.1，熵奖励为 0 |
| 初始权重 | 上游 WTW，不从失败的 5000 轮模型续训 |

辅助修正包括：正向运动奖励受正常朝向约束，姿态/高度/垂向速度/平滑等代价，奖励按实际控制步长积分，失稳有独立惩罚。回放和训练的关节顺序、命令缩放、电机网络与动作延时保持一致。

## 训练前验证

关键验证 JSON 已归档至 `runs/isaaclab_archive/go2_grounded_validated_20261202/lowlevel/audit/stage1_checks/`，旧测试目录及大体积临时输入已清理：

- `control/policy_comparison.json`：三种策略在相同启动历史、相同行走历史上的动作范围。
- `control/physics_check.json`：实时传感器与直接 PhysX 接触视图对照，以及倒置终止验证。
- `ground_contact_exact/physics_check.json`：精确地面过滤后的支撑力、接地占比、碰撞网格路径，以及倒置终止验证。
- 动作对照曾使用 `control/released_rollout_histories.pt` 的真实历史观测；该临时张量文件已清理。
- `evaluation_corrected/summary.json`：10 次小规模 PPO 更新后，六个步态命令各 4 个环境、每环境 6 秒、目标前进 1.0 m/s 的固定命令测试。此次测试在地面接触过滤修正前运行，其接触指标不用于验收；速度、姿态与终止结果有效。

| 步态命令 | 稳态平均 vx | 速度 RMSE | 终止次数 | 直立比例 |
|---|---:|---:|---:|---:|
| Trot | 1.036 m/s | 0.053 m/s | 0 | 100% |
| Run | 1.170 m/s | 0.177 m/s | 0 | 100% |
| Bound | 1.007 m/s | 0.123 m/s | 0 | 100% |
| Pronk | 0.958 m/s | 0.070 m/s | 0 | 100% |
| Limp | 0.840 m/s | 0.180 m/s | 0 | 100% |
| Hop | 0.971 m/s | 0.056 m/s | 0 | 100% |

这些结果验证了初始化和短时行走稳定性，不能替代各步态实际接触规律、切换效果或长期训练的评估。

早期短训模型曾录制 4 秒启动回放，目标 1.0 m/s，稳态约 1.034 m/s、0 次终止。该过期测试视频已清理，当前视频见本文开头的底层结果。

第 200 轮模型又完成了使用正确地面接触过滤的六步态独立回放：各 4 个环境、每环境 6 秒，均无失稳终止、直立比例 100%，速度 RMSE 为 0.084～0.146 m/s，参考地面接触匹配率为 91.3%～95.0%。详见 [第 200 轮验证记录](../runs/isaaclab_archive/go2_flat_stage1_20261201_195216/VALIDATION_0200.md)。训练随后继续。

## 带验证的后台训练

在项目根目录运行，输出目录须为新的实验目录：

```bash
CUDA_VISIBLE_DEVICES=1 OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=1 \
  /home/server/miniconda3/envs/isaaclab/bin/python -u isaaclab_port/train_stage1.py \
  --output runs/isaaclab/go2_flat_stage1_new --num-envs 512 --iterations 2000 --chunk 200
```

监督脚本每训练 200 轮，启动独立回放进程测试六个固定步态命令，各 4 个环境、每环境 6 秒。每个步态均需满足：无失稳终止、直立比例至少 98%、稳态前进速度 RMSE 不超过 0.35 m/s。这是稳定行走检查，不是完整的步态协调验收。实际足端接触数据也会保存，用于后续逐腿分析。

### 从最近通过验证的模型恢复

2026-12-01 的实验通过了累计 400 次更新的检查；600 次更新候选的 Pronk 出现一次明显倾斜（直立余弦降至约 0.395），触发保护停止。通过验证的 `latest.pt` 和 `best.pt` 保留在第 400 次更新，没有被失败候选覆盖。

2026-12-02 已从该模型恢复，策略学习率降低为 3e-6，改为每 100 次更新检查一次，总目标仍为累计 2000 次更新：

```bash
CUDA_VISIBLE_DEVICES=1 OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=1 \
  /home/server/miniconda3/envs/isaaclab/bin/python -u isaaclab_port/train_stage1.py \
  --resume-from runs/isaaclab_archive/go2_flat_stage1_20261201_195216 \
  --output runs/isaaclab/go2_flat_stage1_resume_new \
  --num-envs 512 --iterations 2000 --chunk 100 --actor-learning-rate 3e-6
```

恢复脚本检查旧监督进程已退出，从旧实验的已验证 `latest.pt` 恢复模型与优化器状态，继承已完成更新次数及最佳模型，使用新目录保存后续训练。显式策略学习率在加载优化器之后覆盖，防止被检查点中的旧学习率恢复。实际后台实验目录为 `runs/isaaclab_archive/go2_flat_stage1_resume_20261202_003946/`。如再次被验证拒绝，仍保留此前通过验证的模型。

本次续训通过了累计 500 次更新的检查，但 600 次更新候选的 Pronk 再次出现一次失稳，监督脚本已停止后续训练。第 500 次更新模型的六步态平均速度 RMSE 约为 0.1211 m/s，未优于第 400 次更新模型的 0.1034 m/s，因此 `best.pt` 仍为第 400 次更新模型，`latest.pt` 为通过检查的第 500 次更新模型。尚未完成目标 2000 次更新。

最新最佳模型配合修正控制器的评估和六段 Demo 见 [训练结果与网格背景视频](../runs/isaaclab_archive/go2_grounded_validated_20261202/lowlevel/REPORT.md)。视频已采用 Isaac Lab 官方默认网格地板；旧控制器版本的视频已清理。

任何一次检查未通过即停止后续分段，不覆盖此前通过检查的模型。顶层 `latest.pt` 为最近一次通过检查的模型，`best.pt` 为通过检查的模型中平均速度 RMSE 最小者，`initial.pt` 为上游初始化。历史 `block_*/` 保留日志和验证结果，其中重复及失败的中间训练检查点目录已清理。

`status.json` 记录当前阶段、训练子进程 PID、日志路径、已完成更新次数和评估结果；`supervisor.log` 保存监督过程。每段训练内部还每 100 轮保存检查点。分段恢复时 RSL-RL 的迭代标签可能重复一个边界索引，监督记录中的更新次数按实际完成的 PPO 更新累计。

本机实验 `go2_flat_stage1_20261201_195216` 的首段 0～200 次更新在地面接触过滤诊断完成前运行，使用净力绝对值。过滤修正随后用于后续训练段。修改时间与两版源码快照保存在实验目录的 `contact_filter_update.json`、`source/` 和 `source_contact_filter_fix/`，便于区分结果。

回放新模型时使用相同阶段配置：

```bash
python isaaclab_port/run.py --mode play --checkpoint <实验目录>/best.pt \
  --training-stage flat-stage1 --terrain flat --gait-suite \
  --device cuda:0 --viz none --collision-only --num-envs 4 --steps 400 --vx 1.0 \
  --output <新的评估目录>
```

先前失败模型报告中的接触匹配率使用了旧净力/符号判定，应作废。其速度、机身姿态与视频所显示的异常仍然成立。
## 500 Hz 域随机化底层

`--lowlevel-hz 500 --lowlevel-init pretrained --actuator network --lag 30` 直接加载上游 WTW 的适应网络与动作网络，PPO 从第 0 轮开始。物理步长为 1 ms，策略每 2 ms 更新一次关节目标，电机网络每 5 ms 更新一次力矩及自身历史。目标延迟为 30 ms，保留原电机网络的采样周期和目标延迟。策略历史帧按 20 ms 间隔保存，每轮 PPO 采集 240 次决策，仿真时长为 0.48 s。

上一版采用 `--training-stage flat-transition --train-switches --train-gaits six --transition-method tfgait --lowlevel-vx-max 2.2 --domain-randomization train --num-envs 256 --iterations 10000 --lowlevel-save-interval 2000`。前向指令覆盖 0.5–2.2 m/s，Trot 步频为 2.5 Hz，Run 为 3.33 Hz。域随机化覆盖基座质量、足端摩擦、力矩比例、初始关节状态与观测噪声。

0–2 m/s 版本使用 `--lowlevel-vx-min 0 --lowlevel-vx-max 2 --training-stage flat-stand`。重置和换速时均匀抽取前向移动目标，另用站立课程提供精确零速、停车和再起步。`--lowlevel-rollout-steps 120 --num-envs 512` 每轮采集 61,440 个样本，每个环境的连续片段为 0.24 s。同一轮内的并行环境数量增加，策略、电机和物理时钟维持原频率。 [本次训练命令](../runs/isaaclab/go2_lowlevel_wtw_10000_500hz_vx0_2_dr/command.json)

用 `--mode play --lowlevel-hz 500 --actuator network --checkpoint` 回放低层权重。接入高层时使用 `--lowlevel-hz 500 --actuator network --selector-hz 100 --lowlevel-checkpoint`，每次高层选择对应五次底层更新。训练参数记录在 [command.json](../runs/isaaclab/go2_lowlevel_wtw_10000_500hz_dr/command.json)。
