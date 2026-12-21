# OmniLoco · Sim2Real Multi-Morphology Locomotion RL & Embedded C99 Framework

[![CI](https://github.com/Gary-KU/wheelleg-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/Gary-KU/wheelleg-rl/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**OmniLoco**（Python 包名 `omniloco`）是一套面向**多形态足式与轮腿机器人（五连杆轮腿 + 12-DOF 机械狗 + 16-DOF 轮足四足）**的 Sim2Real 强化学习训练、临界阻尼蒸馏、3D 实时键盘试驾与嵌入式 FP32 C99 部署一体化开源框架。围绕单一 `omniloco/` 包组织：**零仿真器耦合的声明式 PyTorch 核心 + MuJoCo Warp CUDA / Isaac Gym 极速并行后端 + 参数化 C99 自动代码生成与 Cortex-M7 验证流水线**。

随仓库开箱附带两套完整可运行参考平台：
1. **五连杆轮腿平台（`wheelleg_v3`，1.454 kg 实车对齐）**：完整 CAD URDF、已验收无摇摆权重 [`exports/wheelleg_v3/policy.pt`](exports/wheelleg_v3/policy.pt) 与 STM32H723 FP32 C99 部署包 [`exports/wheelleg_v3/wheelleg_v3_h7_fp32.zip`](exports/wheelleg_v3/wheelleg_v3_h7_fp32.zip)；
2. **12-DOF 机械狗平台（`quadruped_dog12`，Unitree Go2 / Mini Cheetah 级构型）**：MIT 协议原生 MJCF 模型 [`assets/quadruped/dog12.xml`](assets/quadruped/dog12.xml)、MuJoCo Warp GPU 实训可行走/横移/转向权重 [`exports/quadruped_dog12/policy.pt`](exports/quadruped_dog12/policy.pt) 与零堆分配通用 N 关节 C99 部署包 [`exports/quadruped_dog12/quadruped_dog12_mcu_fp32.zip`](exports/quadruped_dog12/quadruped_dog12_mcu_fp32.zip)。

---

## 核心亮点（`wheelleg_v3` 参考平台）

- **1 kHz 硬件闭环精准对齐**：100 Hz 空间序列策略（Encoder `125→128→64→3` + Actor `28→128→64→32→6`，ELU，FP32，38,825 参数）+ 1 kHz 内环（髋 `Kp=1.6, Kd=0.015, F=6.35 N, 200 A/s`；轮 `Kv=0.0104, 0.140 Nm, 30→36 rad/s` 软限速、`40 rad/s` 保护）+ 85 Hz 陀螺仪抗混叠滤波 + 150 Hz 髋 PLL + 25 Hz 轮速观测低通 + 1.5 ms FOC/CAN-FD 延迟。
- **临界阻尼无晃动巡航（Dead-Beat Distillation）**：将速度门控洛伦兹俯仰刚度直接蒸馏进纯 MLP 权重（零外挂、零 ABI 改动），巡航受扰回晃从 `13.1°` 压至 **`1.21°`**（**11× 改善**），`0.56 s` 收敛；平地 `0.30/0.50/0.65 m/s` 稳态速度纹波低至 **`0.0003 m/s`（净）/ `0.0074 m/s`（含噪）**。
- **严格左右镜像对称**：双向可微镜像对称约束（Encoder + Actor），开环/闭环静站左右腿长差 **`< 0.07 mm`**、腿角差 **`< 0.03°`**。
- **高腿安全包络与地形穿越**：内置参数化 `HeightAdaptiveSlew`（`cmd_slew.c` 与 PyTorch 6,000 拍误差 `< 1.5e-6`），`L = 0.105 m` 急刹 **`12/12` 全通**（含 `±10 mm` 偏心与 `1.35–1.65 kg` 变质量）；标称 116 场地形上 `5/10 mm` 坎 `12/12`、下 `20/30 mm` 台阶 `12/12`、±15° 冷启动 `8/8`、热降额 `0`。
- **多机器人声明式适配与自动 C99 导出**：`RobotSpec` + `RainForce` + `export-v3` 均按配置自动生成五连杆逆解 `ik()`、轮速软限速、高度安全包络 `drive_lock_config.h`、`wl_selftest` 与宿主机/ARM Cortex-M7 `-Werror` 编译验收（单元测试已通过 4.2 kg 大尺寸自定义轮腿全链路导出验证）。

---

## 多机器人适配能力与边界（如何接入你的机器人）

本仓库**不是只写死给某一台样机用的**，但也明确划清构型边界，避免踩坑：

| 机器人类型 | 支持状态 | 需要做的事情 |
| --- | --- | --- |
| **任意尺寸/重量/电机的五连杆轮腿机器人**（6 主动 DOF：4 髋 + 2 轮，1 kg 直驱到 20 kg 减速机） | **开箱即用（零改 Python / C 代码）** | 准备 `assets/<name>/`（URDF + 网格 + `loop_constraints.json`）与 `configs/<name>/robot.json` + 配方 JSON，直接执行 `train-v3` → `distill-v3` → `eval-v3` → `export-v3`（自动生成该机型的 C99 五连杆 IK、软限速、指令斜坡与验证用例）。 |
| **任意 12-DOF 机械狗 / 四足机器人（及 16-DOF 轮足四足）**（如 Unitree Go2 / A1 / Lite3 / Mini Cheetah / 自研四足） | **开箱即用（零改 Python / C 代码）** | 准备你的 MJCF（`.xml`）或 URDF（`.urdf`）及 30 行 `configs/<my_dog>/robot.json`（声明关节名、默认站姿、`Kp/Kd`、力矩上限、镜像置换/符号表与可选 `wheel_joint_indices`），直接执行 `train-quadruped` → `drive-quadruped` → `export-quadruped`（512 环境 RTX 4060 约 3 分钟起走，自动导出零堆分配 N 关节 FP32 C99 MCU 部署包）。 |
| **串联两连杆双轮腿**（每侧 1 髋 + 1 膝 + 1 轮，6 DOF） | **需少量扩展（可复用后端与 PPO）** | 保持 `ExecutionChain`、MuJoCo Warp / Isaac Gym 后端与序列架构不变，仅需替换 `kinematics.py` / `leg_control.py` 中的五连杆正逆解与 C99 `ik()` 模板。 |
| **双足人形 / 灵巧手 / 机械臂**（20+ DOF 跨构型） | **不在本仓默认范围** | 可直接复用本仓的通用 `JointMITExecution`、配置驱动 `GenericJointMirror` 与 `generic_c.py` 嵌入式 C99 导出器。 |

详细的新机器人接入步骤与完整 JSON 模板见 **[docs/EXTENDING.md](docs/EXTENDING.md)**。

---

## 实战踩坑与排障全景记录（Sim2Real Training Field Notes）

在将强化学习从仿真真正推到实车稳定跑通的过程中，我们踩过几乎所有轮腿 Sim2Real 的经典大坑。下表汇总了 **8 类最高频问题、根因与验证有效的解法**，完整分析、公式推导、探针数据与排障自查表见 **[docs/TRAINING_TROUBLESHOOTING.md](docs/TRAINING_TROUBLESHOOTING.md)**：

| # | 实战遇到的典型难题 | 排查出的真正根因 | 经过实车/仿真验证的最终解法 |
| --- | --- | --- | --- |
| **1** | **前进巡航“冲一下、顿一下”**（`~1.38 Hz` 低阻尼前后摇晃，过坎后连晃 `3~4 s`） | 速度跟踪核过窄导致 Actor 见 `0.2 m/s` 误差就打满 `-140 mNm` 猛反踢低头；闭环俯仰阻尼比仅 $\zeta \approx 0.08$；纯加 PPO 惩罚难以根除。 | 放柔指令斜坡（`0.38 m/s²`, `tau=0.20 s`）+ **速度门控洛伦兹俯仰刚度蒸馏**（[`distill.py`](src/omniloco/workflows/v3/distill.py)）进纯 MLP 权重，冲击回晃 **`13.11° → 1.21°`（11×）**，且零站立偏置。 |
| **2** | **网络权重自带左右不对称**（静站左高右低 `6.4 mm`、劈叉 `7.3°`、走歪） | 奖励函数里的对称惩罚是软约束，破不了对称性破缺；手动镜像极易搞错左右髋取反与轮动作不取反的符号约定。 | 对 Encoder（3D 潜变量）与 Actor（6D 动作）施加**双向可微镜像对称损失**（[`mirror_symmetry.py`](src/omniloco/learning/mirror_symmetry.py)）+ 五连杆 FK 单测校验 + 保存对称投影，误差压至 **`< 0.07 mm / < 0.03°`**。 |
| **3** | **高腿长（`0.105–0.110 m`）高速松杆急刹前扑翻车** | 接近五连杆伸展硬限位无撑地余量；高重心急刹猛推轮子瞬间冲过 `30 rad/s` 撞入软限速区，抬头力矩被砍断。 | 运行上限保留 `≥ 5 mm` 伸展余量 + 引入**分段高度-速度-减速度安全包络**（`HeightAdaptiveSlew` / `cmd_slew.c`），`0.105 m` 急刹 **`12/12` 全通**（峰值 `9.38° / 17.89 rad/s`）。 |
| **4** | **实车高频抖动、相位滞后与静态溜车**（仿真 `+6.8°` vs 实车 `+1.2°`） | 仿真漏建 `200 A/s` 髋斜率限幅、85 Hz 陀螺低通（`1.87 ms`）、150 Hz PLL、25 Hz 轮速低通及 CAN-FD+FOC 总延迟；实车电池质心比初版 CAD 偏前 `5~7 mm`。 | 在仿真管线逐项对齐 `1 kHz` 滤波器与执行延迟队列，更新实测 1.454 kg CAD 惯量/质心（刚体平衡角 `+0.98°`），叠加 `±12 mm` CoM X 与延迟/摩擦域随机化。 |
| **5** | **外环航向/驻车锁反噬**：高速倒车偏 `200°`、急刹减速度失效、斜台卡死 | 仅靠 `\|yaw - ref\| > 10°` 放飞把平地慢漂误判成撞台阶；松杆时航向锁微小输出屏蔽了 `stop_decel`；过硬航向锁顶死单轮上台偏转。 | 改为**角度 + 冲击（`\|roll\| > 3.5°` 或 `\|gyro_z\| > 0.45`）双条件**才滑移参考角；停车减速度仅按线速度目标独立判定（[`drive_locks.py`](src/omniloco/core/control/drive_locks.py)）。 |
| **6** | **下台阶不屈膝 & 强练 8 cm 高台导致平地“一直跳”** | 落地瞬间普通腿长跟踪/变化惩罚抵消了屈膝奖励；直驱电机功重比不足以硬扛 8 cm 跌落，强训导致策略过拟合高频弹跳。 | 按电机功重比界定日常地形边界（`5–12 mm` 上坎 + `20–30 mm` 下台阶），高落差动作需在落地 `0.25 s` 内豁免腿长跟踪惩罚并独立技能解耦。 |
| **7** | **±15° 大倾角冷启动翻车与续训“失忆崩塌”** | 没见过大倾角初始态直接失稳；救车瞬时超 `40 rad/s` 被硬切断；换奖励/地形续训时旧 Critic 估值失真打飞 Actor。 | 用 **`30→36 rad/s` 同向软衰减**替代硬切断（保留全额反向刹车）；续训前先运行 **Critic 预热**（[`guarded_resume.py`](src/omniloco/learning/guarded_resume.py)）并控 `KL <= 0.005`。 |
| **8** | **跨机器人迁移常见“一开训就炸”** | 左右轮/髋电机正负号填反、沿用小车 `0.14 Nm / 2.3 A` 上限或错误的 `F_support`、未核对 C99 宿主机一致性直接上真机。 | 上电前严格执行 `check-model` → `test`（FK 镜像校验）→ `export-v3`（1,281 样本 + 512 拍 + 6,000 拍自动核对）→ 架空限流 `wl_selftest`。 |

> 👉 **强烈建议在开始自己训练前通读完整排障手册：[docs/TRAINING_TROUBLESHOOTING.md](docs/TRAINING_TROUBLESHOOTING.md)**

---

## 目录结构

```text
src/omniloco/                唯一主 Python 源码包（PyPA src/ 布局）
├── config.py                组合式 JSON 配置加载与实验配方解析
├── core/                    纯 PyTorch 核心（零仿真器耦合，不 import isaacgym / mujoco）
│   ├── model/               RobotSpec（五连杆）、ArticulatedRobotSpec（任意 N 关节）、运动学与电流环
│   ├── observations/        1 kHz IMU/编码器观测、85 Hz 陀螺仪滤波、空间 5 帧历史与延迟队列
│   ├── control/             RainForce（轮腿）、JointMITExecution（机械狗/轮足）、HeightAdaptiveSlew、DriveLocks、LQR
│   └── rewards/             轮腿平衡/巡航、四足步态跟踪/腾空、动作正则化
├── learning/                PPO 训练器、镜像对称（mirror_symmetry / generic_mirror）、Critic 预热（guarded_resume）
├── backends/                严格隔离的双物理仿真后端
│   ├── spatial_task.py      共享 CUDA 空间平衡与运动任务基类
│   ├── mujoco/              MuJoCo Warp CUDA 后端（五连杆闭环/混合地形 + 通用 N 关节四足 QuadrupedWarpEnv）
│   └── isaacgym/            Isaac Gym 并行物理后端封装
├── workflows/
│   ├── v3/                  五连杆轮腿 V3 完整流水线（train / distill / evaluate / export_h7 / drive）
│   ├── quadruped/           12-DOF 机械狗 / N 关节四足流水线（train / drive / export_c）
│   └── ...                  通用双后端训练、站立评估、经典 LQR 仿真与后端契约检查
└── deployment/              参数化 C99 导出器（轮腿 V3 + 通用 N 关节 generic_c.py）、DriveLocks 与安全监控

configs/                     唯一配置真源（wheelleg/ + quadruped/ + common/ + experiments/）
assets/                      模型资产（wheelleg/ 1.454 kg CAD URDF + quadruped/ 12-DOF MJCF）
exports/                     开箱预训练权重与验证通过的 FP32 C99 部署包（wheelleg_v3/ + quadruped_dog12/）
scripts/                     原生 3D MuJoCo 试驾驱动器与预检脚本
tests/                       363+ 项单元测试、架构边界、五连杆镜像、自定义大机器人、机械狗与 C99 一致性校验
docs/                        排障复盘手册、WheelLeg V3 规格、新机器人扩展指南与架构边界说明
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

# 1. 运行静态 CAD 校验与全部单元测试（358+ 项，含多机器人 C99 导出与架构边界检查）
./manage.sh check-model
./manage.sh test

# 2. 启动 3D 实时键盘试驾（默认加载 exports/wheelleg_v3/policy.pt，上 10 mm 坎 -> 下 20 mm 台阶）
#    按键：W/S 前后、A/D 转向、Q/E 调腿高、1-4 换挡、R 复位
./manage.sh drive --mass-kg 1.45 --up-mm 10 --down-mm 20 --edge-angle 0
```

---

## Quick Start 2：训练、蒸馏、验收与 C99 导出（支持 `--robot` 切换机型）

```bash
# 运行 V3 四大核心验收基准（镜像对称 / 匀速巡航纹波 / 冲击抗晃动 / 高腿急刹）
./manage.sh eval-v3 --checkpoint exports/wheelleg_v3/policy.pt --report logs/eval_v3.json

# 基于参考配方微调，或接入你的新机器人（configs/<my_robot>/robot.json）从零训练
./manage.sh train-v3 --checkpoint exports/wheelleg_v3/policy.pt --iterations 150 --num-envs 256
./manage.sh train-v3 --robot my_robot --recipe configs/experiments/my_robot.json --iterations 1500 --lr 3e-4

# 将临界阻尼俯仰刚度蒸馏进纯 MLP 权重（不改网络结构与 C99 ABI）
./manage.sh distill-v3 --checkpoint <base_model.pt> --output logs/wheelleg_v3/model_deadbeat.pt

# 一键导出并验证 FP32 C99 部署包（自动生成该机型的 IK/软限速/斜坡 + 宿主机与 ARM Cortex-M7 -Werror 验证）
./manage.sh export-v3 --checkpoint exports/wheelleg_v3/policy.pt

# 独立验证随仓库发布的 C99 部署源码
cd exports/wheelleg_v3/h7_c99 && ./build.sh && python3 test_slew.py
```

---

## Quick Start 3：12-DOF 机械狗 / 四足机器人（训练、3D 键盘试驾与 C99 导出）

内置 MIT 协议开源 12-DOF 机械狗参考模型（[`assets/quadruped/dog12.xml`](assets/quadruped/dog12.xml)，13.84 kg，Unitree Go2 级几何/力矩）与 500 轮实训权重（前进 `+0.74 m/s`、倒退 `-0.35 m/s`、横移 `+0.23 m/s`、原位自旋 `+0.89 rad/s`、`0.31 m` 稳态站高）：

```bash
# 1. 启动 12-DOF 机械狗 3D 实时键盘试驾（W/S 前后、A/D 横移、Q/E 转向、Space 停、R 复位）
./manage.sh drive-quadruped

# 2. 在 GPU 上从零训练 12-DOF 机械狗（512 环境，含 FOC 延迟/CAN 滞后/域随机化/镜像对称；约 3 分钟起走）
./manage.sh train-quadruped --num-envs 512 --iterations 500

# 3. 换用你自己的机械狗（Unitree Go2 / A1 / Lite3 / 自研 URDF 或 MJCF）
./manage.sh train-quadruped --robot configs/<my_dog>/robot.json --num-envs 512 --iterations 1000

# 4. 导出任意 N 关节机械狗的零堆分配 FP32 C99 MCU 部署包（自动执行 1,024 样本 + 256 拍 + Cortex-M7 验证）
./manage.sh export-quadruped --checkpoint exports/quadruped_dog12/policy.pt
cd exports/quadruped_dog12/mcu_c99 && ./build.sh
```

---

## Quick Start 4：双后端（Isaac Gym & 经典 LQR / Direct PD）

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

## 参考平台物理参数（`assets/wheelleg/`）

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

- **[实战踩坑与排障记录（强烈推荐必读）](docs/TRAINING_TROUBLESHOOTING.md)**
- **[扩展指南：接入你自己的轮腿机器人与控制器](docs/EXTENDING.md)**
- **[WheelLeg V3 技术规格与 STM32H723 部署契约](docs/WHEELLEG_V3.md)**
- [架构与模块边界](docs/ARCHITECTURE.md) · [命令速查](docs/USAGE.md) · [配置说明](configs/README.md) · [开源对照审计](docs/OPEN_SOURCE_AUDIT.md)

---

## License & Acknowledgements

本项目原创代码采用 [MIT License](LICENSE) 开源；引用的第三方组件（`rsl_rl`、`legged_gym` / `Wheel-Legged-Gym`、`Isaac Lab` 等）遵循各自上游协议，详见 [NOTICE.md](NOTICE.md)。
