# 命令速查

全部常用操作统一通过根目录的 `./manage.sh` 调用。你可以先激活对应的 conda 环境（`wheelleg_mujoco` 或 `isaacgym`），也可以直接用 `PYTHON_BIN=/path/to/python ./manage.sh ...` 指定解释器。

## 双后端训练与验收（`position_velocity_v1`）

```bash
# 检查后端时序、执行器限幅与部分重置隔离
./manage.sh check-backend --backend mujoco --report logs/check_mujoco.json
./manage.sh check-backend --backend isaacgym --device cuda:0 --report logs/check_gym.json

# Isaac Gym GPU 并行训练
./manage.sh train --backend isaacgym --num-envs 512 --iterations 200 --rollout-steps 256

# 按声明式实验配方训练 + 临时点号参数覆盖
./manage.sh train --backend mujoco --experiment balance_direct_pd --num-envs 8
./manage.sh train --backend isaacgym --experiment balance_rainforce \
  --override env.control.leg_kd=0.04 --override train.algorithm.learning_rate=0.0001

# 1:1 复现历史实验（加载历史日志的 resolved_config.json）
./manage.sh train --backend mujoco --experiment logs/balance_training/<run>/resolved_config.json

# 跨后端微调（自动保留 Actor，重建 Critic 与优化器）
./manage.sh train --backend mujoco --checkpoint <checkpoint.pt> --num-envs 8 --iterations 100

# 严格连续站立验收
./manage.sh eval --backend mujoco \
  --checkpoint <checkpoint.pt> \
  --heights 0.08 0.09 0.10 --seeds 17 42 --seconds 80 --num-envs 4 \
  --report logs/acceptance_mujoco.json
```

MuJoCo 训练可通过点号覆盖启用每回合摩擦随机化。左右轮的轮轴干摩擦力矩独立采样，轮地接触系数按环境采样。接触仿真会在回合重置后使用新值。

```bash
./manage.sh train --backend mujoco --experiment <resolved_config.json> \
  --checkpoint <checkpoint.pt> --actor-only \
  --override 'env.friction_randomization.wheel_frictionloss_nm=[0.0,0.006]' \
  --override 'env.friction_randomization.wheel_ground_friction=[0.8,1.2]'
```

上述区间用于仿真探索。实车标定后可替换为实测区间。训练快照记录采样区间，`eval` 从检查点恢复区间并输出每个环境的采样值。

## MuJoCo 可视化演示与物理审计

```bash
# URDF → MJCF 转换与质量/惯量/闭环/IMU 一致性审计
./manage.sh mujoco-check

# 键盘可视化演示（方向键驾驶，Q/E 调腿长，空格停车，R 重置）
./manage.sh demo --terrain flat --seconds 300
./manage.sh demo --terrain wave --seconds 300
./manage.sh demo --terrain ramp --ramp-height 0.01 --seconds 300

# 非 RL：MyLegwheel 六状态 LQR + VMC 经典控制仿真（共用同一套 URDF，无需权重）
./manage.sh sim --controller lqr --viewer --terrain flat --seconds 300
./manage.sh sim --backend mujoco --controller lqr --speed 0.3 --seconds 10 --report logs/lqr/drive.json
./manage.sh sim --backend isaacgym --controller lqr --num-envs 16 --seconds 10 --report logs/lqr/gym.json

# 确定性多种子回放评估
./manage.sh mujoco-eval --checkpoint exports/h723_small/checkpoint.pt --seconds 10
```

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
