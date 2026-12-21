# WheelLeg RL · Sim2Real Five-Bar Wheel-Legged Robot

[![CI](https://github.com/Gary-KU/wheelleg-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/Gary-KU/wheelleg-rl/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

五连杆轮腿机器人（Five-Bar Wheel-Legged Robot）强化学习训练、临界阻尼蒸馏、3D 实时试驾与 STM32H723 C99 部署一体化开源工程。围绕单一 `wheelleg/` 包组织：**纯 PyTorch 硬件对齐核心（零仿真器耦合）+ MuJoCo Warp CUDA / Isaac Gym 双物理后端 + 一键训练/蒸馏/验收/C99 导出/3D 试驾流水线**，内置完整 1.454 kg CAD URDF、碰撞网格、原生闭环约束与 1 kHz 传感器/执行器延迟仿真。

---

## 核心亮点（`wheelleg_v3`）

- **1 kHz 硬件闭环精准对齐**：100 Hz 空间序列策略（Encoder `125→128→64→3` + Actor `28→128→64→32→6`，ELU，FP32，38,825 参数）+ 1 kHz 内环（髋 `Kp=1.6, Kd=0.015, F=6.35 N, 200 A/s`；轮 `Kv=0.0104, 0.140 Nm, 30→36 rad/s` 软限速、`40 rad/s` 保护）+ 85 Hz 陀螺仪抗混叠滤波 + 150 Hz 髋 PLL + 25 Hz 轮速观测低通 + 1.5 ms FOC/CAN-FD 延迟。
- **临界阻尼无晃动巡航（Dead-Beat Distillation）**：将速度门控洛伦兹俯仰刚度直接蒸馏进纯 MLP 权重（零外挂、零 ABI 改动），巡航受扰回晃从 `13.1°` 压至 **`1.21°`**（**11× 改善**），`0.56 s` 收敛；平地 `0.30/0.50/0.65 m/s` 稳态速度纹波低至 **`0.0003 m/s`（净）/ `0.0074 m/s`（含噪）**。
- **严格左右镜像对称**：双向可微镜像对称约束（Encoder + Actor），开环/闭环静站左右腿长差 **`< 0.07 mm`**、腿角差 **`< 0.03°`**。
- **高腿安全包络与地形穿越**：内置 `HeightAdaptiveSlew`（`cmd_slew.c` 与 PyTorch 6,000 拍误差 `< 1.5e-6`），`L = 0.105 m` 急刹 **`12/12` 全通**（含 `±10 mm` 偏心与 `1.35–1.65 kg` 变质量）；标称 116 场地形上 `5/10 mm` 坎 `12/12`、下 `20/30 mm` 台阶 `12/12`、±15° 冷启动 `8/8`、热降额 `0`。
- **开箱即用开源包**：随仓库附带已验收的 [`exports/wheelleg_v3/policy.pt`](exports/wheelleg_v3/policy.pt)（392 KB）与零堆分配 STM32H723 FP32 C99 部署包 [`exports/wheelleg_v3/wheelleg_v3_h7_fp32.zip`](exports/wheelleg_v3/wheelleg_v3_h7_fp32.zip)（含 host C / ARM Cortex-M7 `-Werror` 一键验证脚本，总调用栈 `2,440 B`）。

详细技术规格、实测指标与硬件接入契约见 **[docs/WHEELLEG_V3.md](docs/WHEELLEG_V3.md)**。

---

## 目录结构

```text
src/wheelleg/                唯一主 Python 源码包（PyPA src/ 布局）
├── config.py                组合式 JSON 配置加载与实验配方解析
├── core/                    纯 PyTorch 核心（零仿真器耦合，不 import isaacgym / mujoco）
│   ├── model/               RobotSpec、CAD 几何、五连杆运动学、闭环约束与一阶电流环
│   ├── observations/        1 kHz IMU/编码器观测、85 Hz 陀螺仪滤波、空间 5 帧历史与延迟队列
│   ├── control/             RainForce 1 kHz 执行链、HeightAdaptiveSlew、DriveLocks、Direct PD / LQR
│   └── rewards/             站立平衡、平滑巡航、动作正则化与高斯跟踪奖励
├── learning/                PPO 训练器、镜像对称约束（mirror_symmetry）、Critic 预热（guarded_resume）
├── backends/                严格隔离的双物理仿真后端
│   ├── spatial_task.py      共享 CUDA 空间平衡与运动任务基类
│   ├── mujoco/              MuJoCo Warp CUDA 后端、原生闭环与混合坎/台阶地形（mixed_terrain）
│   └── isaacgym/            Isaac Gym 并行物理后端封装
├── workflows/
│   ├── v3/                  WheelLeg V3 完整流水线（train / distill / evaluate / export_h7 / drive）
│   └── ...                  通用双后端训练、站立评估、经典 LQR 仿真与后端契约检查
└── deployment/              C99 导出器、V3 指令斜坡模板（v3/）、DriveLocks 与安全监控（safety.c）

configs/                     唯一配置真源（wheelleg/ + common/ + experiments/wheelleg_v3.json）
assets/wheelleg/             1.454 kg CAD URDF、视觉/碰撞网格与闭环锚点元数据
exports/wheelleg_v3/         已验收预训练权重 policy.pt + STM32H723 FP32 C99 部署源码与压缩包
scripts/                     原生 3D MuJoCo 试驾驱动器与预检脚本
tests/                       357+ 项单元测试、架构边界、五连杆镜像与 C99 一致性校验
docs/                        WheelLeg V3 技术文档、架构边界、扩展指南与 STM32 部署说明
manage.sh                    统一 CLI 入口
```

---

## Quick Start 1：安装与 3D 键盘试驾（MuJoCo Warp CUDA）

运行环境要求 Linux + NVIDIA CUDA GPU（固定依赖见 [requirements/mujoco.txt](requirements/mujoco.txt)：`mujoco==3.17.0`、`mujoco-warp==3.17.0`、`warp-lang==1.15.0`、`torch==2.11.0+cu128`）：

```bash
conda create -n wheelleg_mujoco_gpu python=3.10 -y
conda activate wheelleg_mujoco_gpu
python -m pip install -r requirements/mujoco.txt
python -m pip install -e . --no-deps

# 1. 运行静态 CAD 校验与全部单元测试（357+ 项，含 C99 核对与架构边界检查）
./manage.sh check-model
./manage.sh test

# 2. 启动 3D 实时键盘试驾（默认加载 exports/wheelleg_v3/policy.pt，上 10 mm 坎 -> 下 20 mm 台阶）
#    按键：W/S 前后、A/D 转向、Q/E 调腿高、1-4 换挡、R 复位
./manage.sh drive --mass-kg 1.45 --up-mm 10 --down-mm 20 --edge-angle 0
```

---

## Quick Start 2：WheelLeg V3 训练、蒸馏、验收与 STM32 导出

```bash
# 运行 V3 四大核心验收基准（镜像对称 / 匀速巡航纹波 / 冲击抗晃动 / 0.105 m 高腿急刹）
./manage.sh eval-v3 --checkpoint exports/wheelleg_v3/policy.pt --report logs/eval_v3.json

# 基于 configs/experiments/wheelleg_v3.json 继续微调或从零训练
./manage.sh train-v3 --checkpoint exports/wheelleg_v3/policy.pt --iterations 150 --num-envs 256

# 将临界阻尼俯仰刚度蒸馏进纯 MLP 权重（不改网络结构与 C99 ABI）
./manage.sh distill-v3 --checkpoint <base_model.pt> --output logs/wheelleg_v3/model_deadbeat.pt

# 一键导出并验证 STM32H723 FP32 C99 部署包（1,281 样本宿主机核对 + ARM Cortex-M7 -Werror 编译）
./manage.sh export-v3 --checkpoint exports/wheelleg_v3/policy.pt

# 独立验证随仓库发布的 C99 部署源码
cd exports/wheelleg_v3/h7_c99 && ./build.sh && python3 test_slew.py
```

---

## Quick Start 3：双后端（Isaac Gym & 经典 LQR / Direct PD）

本仓库同时兼容 Isaac Gym（Python 3.8 + NVIDIA Isaac Gym Preview 4）以及纯 PyTorch 可插拔执行链（`rainforce` / `direct_pd` / `mylegwheel_lqr`）：

```bash
# MuJoCo Warp 后端契约检查与长时站立评估
./manage.sh mujoco-check
./manage.sh eval --backend mujoco_warp --device cuda:0 --checkpoint <checkpoint.pt> --heights 0.09 --seeds 17 42 --seconds 80

# Isaac Gym 经典 LQR/VMC 仿真或 512 环境并行训练
./manage.sh sim --backend isaacgym --controller lqr --num-envs 16 --seconds 10
./manage.sh train --backend isaacgym --experiment balance_direct_pd --num-envs 512 --iterations 200
```

> `manage.sh` 默认自动选择 `wheelleg_mujoco_gpu` 环境（`--backend isaacgym` 时自动切至 `isaacgym`），也可以通过 `PYTHON_BIN=/path/to/python ./manage.sh ...` 显式指定解释器。

---

## 机器人物理参数（`assets/wheelleg/`）

| 参数 | 数值 |
| --- | --- |
| 机构构型 | 对称五连杆并联轮腿（上连杆 `50 mm` / 下连杆 `105 mm`） |
| 轮半径 / 轮距 | `32.5 mm` / `218.7 mm` |
| 有效运行腿长（V3） | `85–105 mm`（物理范围 `80–130 mm`，预留 `≥ 5 mm` 主动缓冲余量） |
| URDF 总质量 | `1.454 kg`（含 272 g 电池，标称刚体平衡倾角 `+0.98°`） |
| 髋关节约束（4× 直驱） | 峰值 `±0.68 N·m`（`2.3 A` 电流限幅实效 `0.529 N·m`，`200 A/s` 斜率，累计超 `0.32 N·m` 达 2 s 降额） |
| 驱动轮约束（2× 直驱） | 扭矩上限 `±0.140 N·m`（`common_first`），`30→36 rad/s` 线性软限速，`40 rad/s` 保护 |

---

## 更多文档

- **[WheelLeg V3 完整技术与 STM32 部署指南](docs/WHEELLEG_V3.md)**
- [架构与模块边界](docs/ARCHITECTURE.md) · [命令速查](docs/USAGE.md) · [扩展新机器人与控制器](docs/EXTENDING.md)
- [配置与实验配方说明](configs/README.md) · [开源对照审计](docs/OPEN_SOURCE_AUDIT.md) · [STM32 轻量化策略说明](docs/STM32_SMALL_POLICY.md)

---

## License & Acknowledgements

本项目原创代码采用 [MIT License](LICENSE) 开源；引用的第三方组件（`rsl_rl`、`legged_gym` / `Wheel-Legged-Gym`、`Isaac Lab` 等）遵循各自上游协议，详见 [NOTICE.md](NOTICE.md)。
