# WheelLeg RL · Isaac Gym & MuJoCo

五连杆轮腿机器人（Five-bar Wheel-Legged Robot）强化学习与 Sim2Sim 工程，围绕单一 `wheelleg/` 包组织：**纯 PyTorch 核心（无仿真器依赖）+ Isaac Gym / MuJoCo 双物理后端 + 统一训练/验收/导出工作流**，内置完整的 CAD URDF、碰撞网格、闭环运动学与传感器延迟/噪声仿真。

- **仅用 MuJoCo（推荐新用户）**：无需 NVIDIA Isaac Gym SDK，Python 3.10+ 几条命令即可运行键盘演示、物理审计和双后端平衡训练/验收。
- **Isaac Gym + MuJoCo 双后端**：在 Isaac Gym 中 GPU 高速并行训练共享的 `position_velocity_v1` 策略，再零修改迁移到 MuJoCo 做原生闭环约束验证、微调或导出 TorchScript / ONNX / C 推理代码。

---

## 目录结构

```text
src/wheelleg/                唯一主 Python 源码包（PyPA src/ 布局）
├── __init__.py              仓库根路径与 third_party/rsl_rl 注入
├── config.py                组合式 JSON 配置加载与实验配方解析
├── core/                    纯 PyTorch 核心（零仿真器耦合，不 import isaacgym / mujoco）
│   ├── constants.py         关节顺序、单位与共享常量
│   ├── model/               RobotSpec、CAD 几何、五连杆运动学、闭环约束与一阶电流环
│   ├── observations/        IMU / 编码器观测、里程计、噪声与延迟队列
│   ├── control/             可插拔执行链（ExecutionChain / rainforce / direct_pd / mylegwheel_lqr）与外环控制
│   └── rewards/             站立平衡、启动响应与精度奖励
├── learning/                共享 PPO 训练器、策略工厂与检查点校验
├── backends/                严格隔离的双物理仿真后端
│   ├── __init__.py          延迟后端工厂 make_environment()
│   ├── mujoco/              MuJoCo 环境、URDF→MJCF 转换、物理审计与键盘演示
│   └── isaacgym/            Isaac Gym 并行物理环境封装
├── workflows/               双后端共享训练、验收、非 RL 经典控制仿真与后端契约检查入口
└── deployment/              静态 CAD 审计与 TorchScript / ONNX / C 导出

configs/                     唯一配置真源（<robot>/ + common/ + experiments/）
assets/wheelleg/             CAD URDF、视觉/碰撞网格与闭环锚点元数据
requirements/                双环境依赖清单（mujoco.txt / isaacgym.txt）
exports/h723_small/          随仓库提供的轻量 H723 演示权重与部署包（MuJoCo 开箱可跑）
third_party/rsl_rl/          上游 PPO 与 ActorCritic 组件（BSD-3-Clause）
tests/                       单元测试、配置契约与架构边界检查
docs/                        架构说明、命令速查、扩展指南与 STM32 部署说明
manage.sh                    统一 CLI 入口
```

---

## Quick Start 1：MuJoCo 开箱体验（无需 Isaac Gym）

适用于 Linux / macOS / Windows（Python 3.10+）。仓库自带轻量策略 `exports/h723_small/checkpoint.pt`，可直接启动键盘演示：

```bash
conda create -n wheelleg_mujoco python=3.10 -y
conda activate wheelleg_mujoco
python -m pip install -r requirements/mujoco.txt
python -m pip install -e . --no-deps

# 1. 运行物理审计（自动将 URDF 转为 MJCF 并核对质量、惯量、闭环和 IMU 方向）
./manage.sh mujoco-check

# 2. 启动 MuJoCo 可视化键盘演示（方向键驾驶，Q/E 调腿长，空格停车，R 重置）
./manage.sh demo --terrain flat --seconds 300
# 或直接启动非 RL 的 MyLegwheel LQR + VMC 经典控制仿真（共用同一套 URDF，无需任何权重文件）：
./manage.sh sim --controller lqr --viewer --terrain flat --seconds 300
# 也可以试波浪路或 1 cm 跳台：
./manage.sh demo --terrain wave --seconds 300
./manage.sh demo --terrain ramp --ramp-height 0.01 --seconds 300
```

---

## Quick Start 2：双后端共享平衡训练（`position_velocity_v1`）

`src/wheelleg/workflows/` 提供 **Isaac Gym 与 MuJoCo 共用同一套观测、动作、传感器噪声/延迟、控制器和电机保护** 的训练与验收流水线：

- **输入（132 维）**：6 帧历史 × 22 维（13 维带噪延迟 IMU/编码器状态 + 3 维速度/腿长指令 + 6 维上一拍动作）。
- **输出（6 维）**：前 4 路为相对逆解的髋角偏移（`±0.2 rad`），后 2 路为左右轮前向目标角速度（`±10 rad/s`）。
- **配置真源**：全部定义在 [configs/](configs/)，每次训练自动落盘 `resolved_config.json` 以便 1:1 复现。

### 1. 安装 Isaac Gym 环境（仅在需要 GPU 大规模训练时）

Isaac Gym Preview 4 要求 **Linux + Python 3.8 + NVIDIA GPU**：

```bash
conda create -n isaacgym python=3.8 -y
conda activate isaacgym
# 安装与你 CUDA 匹配的 PyTorch 1.13.1（示例为 cu117）
python -m pip install torch==1.13.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
# 从 NVIDIA 官网下载 Isaac Gym Preview 4 SDK 后本地安装：
python -m pip install -e /path/to/isaacgym/python
python -m pip install -r requirements/isaacgym.txt
python -m pip install -e . --no-deps
```

### 2. 训练、跨后端迁移与严格验收

```bash
# 在 isaacgym 环境中：GPU 512 环境并行训练
conda activate isaacgym
./manage.sh check-backend --backend isaacgym --device cuda:0 --report logs/check_gym.json
./manage.sh train --backend isaacgym --num-envs 512 --iterations 200 --rollout-steps 256

# 切换到 wheelleg_mujoco 环境：零修改加载同一检查点做 MuJoCo 验收或继续微调
conda activate wheelleg_mujoco
./manage.sh check-backend --backend mujoco --report logs/check_mujoco.json
./manage.sh eval --backend mujoco \
  --checkpoint <checkpoint.pt> \
  --heights 0.08 0.09 0.10 --seeds 17 42 --seconds 80 --num-envs 4 \
  --report logs/acceptance_mujoco.json

# 如需在 MuJoCo 中继续微调（跨后端自动保留 Actor 并重建 Critic/优化器）：
./manage.sh train --backend mujoco --checkpoint <checkpoint.pt> --num-envs 8 --iterations 100
```

> 也可以不切换 shell 环境，直接用 `PYTHON_BIN=/path/to/env/bin/python ./manage.sh ...` 指定解释器。

---

## 自定义机器人与可插拔控制器

机器人几何/关节定义与控制器执行链已完全从仿真后端解耦，支持在 **Isaac Gym 和 MuJoCo 两个后端**无缝替换：

- **替换五连杆轮腿机器人（`RobotSpec`）**：
  每台机器人的资产路径、关节名、传感器与电机参数自包含在 `configs/<robot>/`（默认见 [configs/wheelleg/](configs/wheelleg/robot.json) 与 [src/wheelleg/core/model/robot_spec.py](src/wheelleg/core/model/robot_spec.py)）。复制目录新建 `configs/<my_robot>/` 后，传入 `--robot <my_robot>` 即可切换。
- **替换控制器/执行链（`ExecutionChain` 注册表）**：
  - `--controller rainforce`（默认）：模拟 500 Hz 控制 / 1 kHz 反馈、启动斜坡、电流限幅与保护逻辑（[configs/wheelleg/rainforce.json](configs/wheelleg/rainforce.json)）。
  - `--controller direct_pd`：简洁通用的髋 PD + 支撑前馈 + 轮速控制执行链（[configs/wheelleg/direct_pd.json](configs/wheelleg/direct_pd.json)）。
  - `--controller lqr`（非 RL 经典控制）：完整移植自 `Gary-KU/mylegwheel` 的六状态 LQR + 五连杆 VMC + 腿高 PI + 差动同步 + Yaw PI 执行链（[configs/wheelleg/lqr.json](configs/wheelleg/lqr.json)，注册名 `mylegwheel_lqr`），无需强化学习权重即可直接在 MuJoCo / Isaac Gym 中运行。
  - 自定义控制器：继承 [ExecutionChain](src/wheelleg/core/control/base_execution.py) 并调用 `register_execution("my_ctrl", MyExecution)`。

```bash
# 按声明式实验配方启动训练（自动落盘 resolved_config.json）
./manage.sh train --backend mujoco --experiment balance_direct_pd --num-envs 8
./manage.sh train --backend isaacgym --experiment balance_rainforce \
  --override env.control.leg_kd=0.04 --override train.algorithm.learning_rate=0.0001
```

---

## 模型参数与电机约束

当前机器人模型位于 [assets/wheelleg/](assets/wheelleg/README.md)（闭环参数见 `assets/wheelleg/loop_constraints.json`）：

| 参数 | 数值 |
| --- | --- |
| 上连杆 / 下连杆 | 50 mm / 105 mm |
| 轮半径 / 轮距 | 32.5 mm / 218.7 mm |
| 有效腿长范围 | 8–13 cm（站立平衡默认 8–10 cm） |
| URDF 总质量 | ~1.454 kg |
| 髋关节力矩限制 | 峰值 ±0.68 N·m（累计超连续值 2 s 后降额至 ±0.32 N·m）；电流控制器默认 ±2.30 A |
| 轮电机力矩限制 | 每轮 ±0.10 N·m |

> 注意：Isaac Gym 使用弹簧-阻尼闭环近似（`K=50000 N/m, D=2 N·s/m`），MuJoCo 使用原生双点等式闭环约束；跨后端轨迹存在求解器差异，请始终在目标后端独立运行验收。

---

## 策略导出与测试

```bash
# 静态 CAD 资产与闭环位姿检查（无需模拟器）
./manage.sh check-model

# 运行单元测试与架构边界检查
./manage.sh test

# 导出 TorchScript / ONNX 或无堆分配 float32 C 代码
./manage.sh export-policy --checkpoint <checkpoint.pt> --output exports/my_policy --require-onnx
./manage.sh export-c --checkpoint <checkpoint.pt> --output exports/my_policy_c
```

更多文档：
- [架构与模块边界](docs/ARCHITECTURE.md) · [命令速查](docs/USAGE.md)
- [扩展新机器人与控制器](docs/EXTENDING.md) · [配置与实验配方](configs/README.md) · [STM32 轻量化策略说明](docs/STM32_SMALL_POLICY.md)

---

## License & Acknowledgements

本项目原创代码采用 [MIT License](LICENSE) 开源；引用的第三方组件（`rsl_rl`、`legged_gym` / `Wheel-Legged-Gym`、`Isaac Lab` 等）遵循各自上游协议，详见 [NOTICE.md](NOTICE.md)。
