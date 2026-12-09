# 架构与代码导读

本项目采用标准 Python `src/` 布局，以单一源码包 `src/wheelleg/` 为中心，按**“纯核心 → 学习器 → 隔离的双物理后端 → 统一工作流与部署”**四层组织，并通过单元测试 [tests/test_architecture_boundaries.py](../tests/test_architecture_boundaries.py) 自动守卫模块边界。

## 1. 分层与模块边界

```text
src/wheelleg/
├── __init__.py                  REPO_ROOT 与 third_party/rsl_rl 路径注入
├── config.py                    JSON 基础配置 + 实验配方 + 点号覆盖解析
├── core/                        【纯逻辑层】严禁 import isaacgym 或 mujoco
│   ├── constants.py             关节顺序、单位与共享常量
│   ├── model/
│   │   ├── robot_spec.py        声明式机器人规范 RobotSpec
│   │   ├── geometry.py          默认机器人几何常量与资产指纹
│   │   ├── kinematics.py        五连杆正逆运动学与雅可比
│   │   ├── initial_pose.py      闭环初始姿态与落地高度求解
│   │   ├── constraints.py       闭环约束力与四元数工具
│   │   └── current_loop.py      一阶电流环动力学模型
│   ├── observations/
│   │   ├── sensors.py           132 维历史观测构造、噪声与延迟队列
│   │   └── odometry.py          轮编码器里程计与静止航向标定
│   ├── control/
│   │   ├── base_execution.py    ExecutionChain 基类、DirectPDExecution、注册表
│   │   ├── execution.py         RainForceExecution（500 Hz / 1 kHz 执行链）
│   │   ├── lqr/                 非 RL MyLegwheel LQR + VMC 子包（gains / vmc / dob / controller / execution）
│   │   ├── rainforce.py         RainForceConfig、电流限幅与动作契约校验
│   │   ├── leg_control.py       髋 PD 与径向支撑前馈
│   │   ├── wheel_control.py     轮速/力矩与航向控制
│   │   ├── commands.py          指令斜坡限幅
│   │   ├── encoder_hold.py      静止驻停位置与航向保持外环
│   │   └── startup_balance.py   启动平衡响应模块
│   └── rewards/
│       ├── standing.py          双后端共享站立奖励
│       ├── startup.py           启动瞬态奖励
│       ├── precision.py         高精度驻停奖励与漂移指标
│       └── model_response.py    电机延迟与阻尼试验配置工具
├── learning/                    【算法层】不依赖具体物理引擎
│   ├── policy.py                ActorCritic 策略工厂
│   ├── ppo_trainer.py           PPO 训练循环、TensorBoard 日志与原子保存
│   ├── checkpoints.py           检查点模型指纹校验
│   └── helpers.py               配置字典转换与随机种子工具
├── backends/                    【物理后端层】MuJoCo 与 Isaac Gym 彼此严格隔离
│   ├── __init__.py              延迟工厂 make_environment(backend, ...)
│   ├── mujoco/                  仅依赖 mujoco
│   │   ├── build_model.py       URDF → MJCF 转换与原生闭环等式约束生成
│   │   ├── environment.py       MujocoWheelLeg 向量化环境
│   │   ├── viewer.py            MuJoCo 键盘可视化演示
│   │   ├── keyboard.py          GLFW 键盘指令控制
│   │   ├── flight.py            腾空与落地柔顺辅助
│   │   ├── check_model.py       URDF / MJCF 物理一致性审计
│   │   ├── check_interface.py   部分重置与力矩边界集成检查
│   │   └── evaluate.py          确定性多种子 MuJoCo 回放评估
│   └── isaacgym/                仅依赖 isaacgym
│       ├── environment.py       IsaacGymBalance 共享接口适配层
│       ├── robot.py             PhysX 并行物理环境核心
│       ├── base_task.py         任务生命周期封装
│       ├── sensor_task.py       132 维传感器状态构造
│       ├── base_config.py       配置基类
│       ├── config_base.py       默认仿真参数
│       ├── config_sensors.py    传感器站立配置
│       ├── terrain.py           地形网格与高度查询
│       ├── rewards_flat.py      平地辅助奖励项
│       ├── rewards_stairs.py    阶梯辅助奖励项
│       └── metrics.py           训练统计指标
├── workflows/                   【应用工作流层】双后端统一 CLI
│   ├── train.py                 共享平衡训练（自动保存 resolved_config.json）
│   ├── evaluate.py              严格连续站立验收
│   ├── simulate.py              非 RL 经典控制器通用仿真（MuJoCo 键盘可视化 / 双后端无头评估）
│   ├── check_backend.py         双后端时序/限幅/隔离契约检查
│   └── check_current_loop.py    一阶电流环与 CAN 执行顺序校验
└── deployment/                  【部署与静态检查层】
    ├── check_model.py           无仿真器 CAD URDF/网格/闭环静态审计
    ├── export_policy.py         TorchScript / ONNX 导出与数值核对
    └── export_actor_c.py        无堆分配 float32 C 推理代码导出
```

## 2. 强制架构不变量

由 [tests/test_architecture_boundaries.py](../tests/test_architecture_boundaries.py) 在每次 `./manage.sh test` 时静态强制检查：

1. **核心零仿真器耦合**：`src/wheelleg/core/` 绝不导入 `isaacgym` 或 `mujoco`。
2. **双后端完全隔离**：`src/wheelleg/backends/mujoco/` 绝不导入 `isaacgym` 或 `wheelleg.backends.isaacgym`；反之亦然。
3. **配置真源唯一**：`configs/` 是唯一配置来源，训练与仿真代码不反向依赖 `exports/`。
4. **延迟后端导入**：`src/wheelleg/backends/__init__.py` 仅在调用 `make_environment()` 时按需导入目标后端，确保 MuJoCo 环境无须安装 Isaac Gym。

## 3. 数据约定与控制时序

- **坐标系**：X 前、Y 左、Z 上。
- **观测（132 维）**：6 帧历史 × 22 维（13 维带噪延迟传感器状态 + 3 维指令 + 6 维上一拍动作），定义于 [src/wheelleg/core/observations/sensors.py](../src/wheelleg/core/observations/sensors.py)。
- **动作（6 维，`position_velocity_v1`）**：顺序为 `[左前髋, 左后髋, 右前髋, 右后髋, 左轮, 右轮]`（[src/wheelleg/core/constants.py](../src/wheelleg/core/constants.py)）；前 4 维为相对逆解髋角偏移（`±0.2 rad`），后 2 维为左右轮前向目标角速度（`±10 rad/s`）。
- **控制频率**：物理步长 `0.0005 s`（2 kHz），执行链更新 500 Hz / 反馈采样 1 kHz，RL 策略默认按配置周期更新。
- **电机约束**：髋峰值 `±0.68 N·m`（超连续值 `±0.32 N·m` 累计 2 s 后回合内降额），轮电机 `±0.10 N·m`，超速保护与力矩限幅在两个后端保持一致。
