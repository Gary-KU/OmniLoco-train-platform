# 命令速查

全部常用操作统一通过根目录的 `./manage.sh` 调用。默认解释器为 `wheelleg_mujoco_gpu`，显式 `--backend isaacgym` 时选择 `isaacgym`；其他安装路径用 `PYTHON_BIN=/path/to/python ./manage.sh ...` 指定。

## MuJoCo Warp GPU 安装与范围

当前验证环境为 Linux、Python 3.10 和 NVIDIA CUDA GPU。安装独立环境：

```bash
conda create -n wheelleg_mujoco_gpu python=3.10 -y
conda activate wheelleg_mujoco_gpu
python -m pip install -r requirements/mujoco.txt
python -m pip install -e . --no-deps
```

[requirements/mujoco.txt](../requirements/mujoco.txt) 固定 `mujoco==3.17.0`、`mujoco-warp==3.17.0`、`warp-lang==1.15.0`、`torch==2.11.0+cu128`。`--backend mujoco` 是 `mujoco_warp` 的别名，两者均要求 `cuda:0`，没有 CPU 回退。原生 MuJoCo 只做模型编译和重置时常量计算，步进使用 Warp CUDA 与原生 CONNECT 闭环。

当前 GPU 环境支持平地 Rainforce，旧 CPU viewer/demo 已移除；其他地形、飞行夹具、`direct_pd` 和 LQR 执行链尚未接入此环境。其他执行链使用 Isaac Gym。短时后端检查只验证集成，控制效果需另外验收。

## 从零训练：100Hz策略、500Hz控制

从工程根目录执行：

```bash
./scripts/retrain_gpu.sh
```

启动器使用 [fudan_reference_100hz.json](../configs/experiments/fudan_reference_100hz.json)，拒绝加载旧检查点。每次方案改变均从随机初始化训练Actor、Critic和历史速度估计器，不恢复旧权重或优化器。它先检查NVIDIA驱动恢复状态，对该配方执行短时CUDA集成检查，通过后开始训练，并在运行期间阻止系统自动挂起。驱动报告 `Reboot` 时会退出，不会创建新训练。

该阶段为64环境、8000轮、35秒回合、前进±0.12m/s、40%零指令，转向指令暂为零。Actor使用三轴陀螺、重力方向及关节编码器，5帧历史学习3维速度估计；Critic单独使用仿真特权信息。扩展摩擦、惯量、执行增益、电机强度和编码器零位随机化，加入动作一阶变化及腿部二阶平滑成本，开启PPO value clipping。原512环境在16GiB主机上初始化触发系统OOM；现64环境保持原总采样预算65536000步。主配方无额外CAN错峰；1kHz传感测量供500Hz控制及100Hz策略读取。短时集成通过不代表停车或80秒保持达标。具体范围、与复旦的差异及验证记录见 [FUDAN_REFERENCE_V1.md](FUDAN_REFERENCE_V1.md)。

## 双后端训练与验收（`position_velocity_v1`）

```bash
# 检查后端时序、执行器限幅与部分重置隔离
./manage.sh check-backend --backend mujoco_warp --device cuda:0 --report logs/check_mujoco_gpu.json
./manage.sh check-backend --backend isaacgym --device cuda:0 --report logs/check_gym.json

# Isaac Gym GPU 并行训练
./manage.sh train --backend isaacgym --num-envs 512 --iterations 200 --rollout-steps 256

# 按声明式实验配方训练 + 临时点号参数覆盖
./manage.sh train --backend isaacgym --experiment balance_direct_pd --num-envs 32
./manage.sh train --backend isaacgym --experiment balance_rainforce \
  --override env.control.leg_kd=0.04 --override train.algorithm.learning_rate=0.0001

# 1:1 复现历史实验（加载历史日志的 resolved_config.json）
./manage.sh train --backend mujoco_warp --device cuda:0 \
  --experiment logs/balance_training/<gpu-run>/resolved_config.json

# 兼容的 Rainforce Actor 跨后端迁移，重建 Critic 与优化器，保留原检查点
./manage.sh train --backend mujoco_warp --device cuda:0 --experiment balance_rainforce \
  --checkpoint <checkpoint.pt> --actor-only --num-envs 32 --iterations 100 --rollout-steps 128

# 严格连续站立验收
./manage.sh eval --backend mujoco_warp --device cuda:0 \
  --checkpoint <checkpoint.pt> \
  --heights 0.08 0.09 0.10 --seeds 17 42 --seconds 80 --num-envs 4 \
  --report logs/acceptance_mujoco.json
```

旧 CPU MuJoCo 日志不属于新的 `mujoco_warp` 训练后端，不能直接恢复其 Critic/优化器；迁移 Actor 请显式使用 `--actor-only`。统一 `eval` 是连续站立评估，使用复数 `--seeds`，不接受旧回放命令的 `--seed` 或 `--yaw-rate`。

MuJoCo Warp 训练可通过点号覆盖启用每回合摩擦随机化。左右轮的轮轴干摩擦力矩独立采样，轮地接触系数按环境采样，重置后上传 GPU 模型参数。

```bash
./manage.sh train --backend mujoco_warp --device cuda:0 --experiment <resolved_config.json> \
  --checkpoint <checkpoint.pt> --actor-only \
  --override 'env.friction_randomization.wheel_frictionloss_nm=[0.0,0.006]' \
  --override 'env.friction_randomization.wheel_ground_friction=[0.8,1.2]'
```

上述区间用于仿真探索，实车标定后可替换为实测区间。训练快照记录采样区间；修改随机化时使用 Actor-only 转移。

## 100 Hz 原地转向训练：先验收站立

先用 `eval --backend isaacgym` 在 9 cm、多个种子下验证零指令站立；只用通过的站立 Actor 作为转向初始化。不建议继续恢复旧 `locomotion_100hz` 运行的 Critic/优化器：旧 Isaac Gym 指令刷新曾写入错误的观测列，补丁不会改变已有权重。

```bash
./manage.sh train --backend isaacgym --experiment yaw_100hz_stage1 \
  --checkpoint <通过站立验收的100Hz检查点.pt> --actor-only --critic-warmup 10 \
  --num-envs 512 --iterations 200 --log-root logs/balance_training/yaw_100hz_stage1

# 转向后再次检查零指令连续站立
./manage.sh eval --backend isaacgym --device cuda:0 --checkpoint <候选检查点.pt> \
  --heights 0.09 --seeds 17 42 --seconds 80 --num-envs 4 --report logs/yaw_standing.json
```

此阶段固定腿长 9 cm、前后速度为零，保留配方中的轮速保护；启动接管结束后才混合零指令和低速转向。双方向 yaw 跟踪需要单独的带指令轨迹诊断，统一 `eval` 的站立通过不能代替这项检查。当前 `train` CLI 的随机 locomotion 指令课程仍限定 Isaac Gym。

## GPU 检查、站立评估与经典控制

```bash
# GPU 短测：原生闭环、时钟、CUDA 张量与部分重置隔离
./manage.sh mujoco-check

# mujoco-eval 是 GPU eval 的别名，参数与统一 eval 相同，结果报告必填
./manage.sh mujoco-eval --checkpoint <checkpoint.pt> --device cuda:0 \
  --heights 0.09 --seeds 17 42 --seconds 80 --num-envs 4 \
  --report logs/acceptance_mujoco_gpu.json

# 非 RL：MyLegwheel 六状态 LQR + VMC，目前使用 Isaac Gym，无需权重
./manage.sh sim --backend isaacgym --controller lqr --num-envs 16 --seconds 10 --report logs/lqr/gym.json
```

旧 `demo`、MuJoCo `--viewer` 与 CPU 仿真入口已移除。保留在其他历史文档或脚本中的 CPU 参数不适用于新 GPU 后端。

## 部署导出与质量检查

```bash
# 静态 CAD URDF / 网格 / 闭环初始位姿检查（无需仿真器）
./manage.sh check-model

# 运行全部单元测试与架构边界检查
./manage.sh test

# 导出 TorchScript 与 ONNX 推理模型
./manage.sh export-policy --checkpoint <checkpoint.pt> --output exports/my_policy --require-onnx

# 导出无堆分配 float32 C 推理代码（actor.c / actor.h）
./manage.sh export-c --checkpoint <checkpoint.pt> --output exports/my_policy_c

# 运行任意包内模块（例如一阶电流环校验）
./manage.sh run -m wheelleg.workflows.check_current_loop
```

### 实测电流阶跃与 CAN 时序

500 Hz 是 2 ms 的发送周期，而不是 2 ms 的总线延迟。
如果实测的 5 ms 包含从主控下发到电流到位的整个过程，不应再将其全部计入电流环。
以上校验同时输出一阶电流环的本地响应以及包含仿真 CAN 分组时序的响应：
在当前 2/3 ms 分组偏移下，时间常数 0.67 ms 对应约 4.5/5.5 ms 的下发至 95% 电流响应，
1.67 ms 则对应约 7/8 ms。这里尚不含电流目标斜率限制、反馈采样或启动预热，
所以这些是用于仿真对照的估计，而非已标定的电机参数。应依据实机同一时间基准下的目标与实测 Iq 曲线确定最终参数。

用于诊断的 `eval --ideal-can` 只移除 CAN 命令组下发偏移，保留 500 Hz 下发频率、1 kHz 反馈和保护。
结合 `--hip-current-tau-s 0 --wheel-current-tau-s 0` 可对照理想电流跟踪和理想 CAN 下发。
含 `--ideal-can` 的报告只用于仿真消融，不能作为部署导出的验收依据。

站立评估报告另记录启动阶段和评分阶段各自的峰值轮速、评分阶段控制周期内峰值速度的 RMS，
以及任一轮超过 2 rad/s 的评分周期比例。这些诊断指标用于定位启动冲击与停车振荡，
不改变原有的轮速保护或部署验收门槛。
