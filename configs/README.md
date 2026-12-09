# Configs & Per-Robot Organization

`configs/` 按**每台机器人专属目录 + 跨机器人公共配置 + 实验配方**组织，避免把带硬件电机参数的控制器与通用配置混在一起；训练时会自动落盘完整快照 `resolved_config.json`。

```text
configs/
├── wheelleg/                        wheelleg 机器人专属配置（完全自包含）
│   ├── robot.json                   资产路径、关节顺序与运动学零偏（RobotSpec）
│   ├── env.json                     站立环境、传感器噪声/延迟与外环控制参数
│   ├── rainforce.json               该机器人的 500 Hz / 1 kHz 固件执行链（含电机 Kt/电流限幅）
│   ├── direct_pd.json               该机器人的通用 DirectPD 执行链
│   └── lqr.json                     该机器人的非 RL MyLegwheel 六状态 LQR + VMC 经典控制器
├── common/                          跨机器人通用的训练与验收默认配置
│   ├── ppo.json                     PPO 网络结构与优化器超参数
│   └── acceptance.json              严格站立验收门槛
└── experiments/                     声明式实验配方（只写与默认配置的差异）
    ├── balance_rainforce.json       默认 RainForce 双后端平衡实验
    ├── balance_direct_pd.json       通用 DirectPD 双后端平衡实验
    └── balance_startup_ablation.json  5 ms 电流滞后 + 低髋阻尼对照实验
```

## 新增一台机器人

只需复制一份 `configs/wheelleg/` 为 `configs/<new_robot>/` 并填入新机器人的资产路径、传感器与电机参数，即可直接通过短名调用：

```bash
./manage.sh train --backend mujoco --robot <new_robot> --controller direct_pd --num-envs 8
```

加载器会自动在 `configs/<new_robot>/` 下解析 `robot.json`、`env.json` 与 `<controller>.json`。

训练配置中 `run.learning_rate` 与 `train.algorithm.learning_rate`、`run.rollout_steps` 与
`train.num_steps_per_env` 为同一参数的别名，按覆盖顺序最后一项生效。显式 CLI 参数优先于
点号覆盖。恢复同后端的 `resolved_config.json` 默认沿用保存的环境数量和设备。

## 常用实验命令

```bash
# 按实验配方启动训练（自动落盘 resolved_config.json）
./manage.sh train --backend mujoco --experiment balance_direct_pd --num-envs 8

# 叠加点号覆盖（临时调参无需改 JSON）
./manage.sh train --backend isaacgym --experiment balance_rainforce \
  --override env.control.leg_kd=0.04 \
  --override train.algorithm.learning_rate=0.0001

# 1:1 复现历史实验
./manage.sh train --backend mujoco --experiment logs/balance_training/<run>/resolved_config.json

# 验收时传入自定义门槛
./manage.sh eval --backend mujoco --checkpoint <model.pt> \
  --acceptance-config configs/common/acceptance.json --report logs/eval.json
```
