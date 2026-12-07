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

## MuJoCo 可视化演示与物理审计

```bash
# URDF → MJCF 转换与质量/惯量/闭环/IMU 一致性审计
./manage.sh mujoco-check

# 键盘可视化演示（方向键驾驶，Q/E 调腿长，空格停车，R 重置）
./manage.sh demo --terrain flat --seconds 300
./manage.sh demo --terrain wave --seconds 300
./manage.sh demo --terrain ramp --ramp-height 0.01 --seconds 300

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
