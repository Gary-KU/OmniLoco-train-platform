# 复旦参考方案第一版

日期：2026-12-11。按用户要求，改方案后只允许随机初始化重新训练，禁止用旧Actor、Critic、编码器或优化器微调。旧训练产物在提取基线指标与控制评估后删除，提取的对比数据放在 `outputs/fudan_reference_v1/`。

参考源码固定在复旦训练仓库 `8204e853dfd2ed06d85a322e1a998c3d20a3be2c` 的 plane 路径。这是公开源码配置参考，不能当成全部成功权重的训练记录。新配方 `configs/experiments/fudan_reference_100hz.json` 可用 `./scripts/retrain_gpu.sh` 从零启动。

## 实际改动

| 项目 | 新方案 | 与复旦的关系 |
|---|---|---|
| Actor测量 | 25维当前帧：三轴gyro、由roll/pitch形成的重力方向、3个指令、4髋角、6关节速度、6上拍动作；5帧125维历史 | 参考其25维+5帧结构；本机四髋仍是实际五连杆主动关节，未改成别机串联坐标。绝对yaw不进入Actor，yaw角速度进入；控制为转向角速度任务。 |
| 速度编码器 | 125维历史→128/64隐藏层→3维body线速度估计；由仿真速度监督，估计值detach后给Actor | 参考历史监督估计器；部署推理只需传感历史。 |
| Critic | 58维：真实body速度3+干净当前帧25+物理参数8+执行参数22 | 使用特权Critic思想；本机平地无77维地形采样，不照搬其141维。Critic不拼接编码器latent，避免估计器更新使值函数输入额外漂移。 |
| 测量链 | 原13维与新增roll/gyro-x/髋编码器10维都在1kHz更新、10ms物理延迟；俯仰偏差同源影响停车外环和重力方向 | 俯仰、roll有持续偏差和白噪声；滤波仍是轮速反馈约25Hz假设，未声称实测标定。 |
| 物理随机化 | mass×[.92,1.08]；COM x/z±4mm、y±2mm；额外惯量×[.9,1.1]；轮/地滑动摩擦[.6,1.4] | 保留本机质量尺度。总质量约1.454kg，不能复制复旦加重−1到+2kg、COM±2cm。 |
| 执行随机化 | kp/kd/Kt比例各[.95,1.05]，四髋编码器零位±.01rad；每回合采样并实际作用于控制/物理 | Kt误差作用于有界电流后的物理力矩，电流上限不增加；编码器零位同时进入PD和Actor测量。 |
| 恢复系数 | 不启用 | PhysX restitution不等于MuJoCo solref阻尼比，不能把[.6,1]当同一参数复制。未知配置键会报错，防止只写配置却不生效。 |
| 动作变化/平滑 | 全6维一阶差分平方和，前4腿二阶差分平方和；各成本权重.001/策略拍 | [复旦差分公式](https://github.com/yly-true/fudan_rl_wheel_leg/blob/8204e853dfd2ed06d85a322e1a998c3d20a3be2c/plane/wheel_legged_gym/envs/base/legged_robot.py#L1762-L1781)。本机奖励尺度不同，该权重是实验起点，不宣称严格等效。局部reset清除各自行历史。 |
| PPO clip | policy clip .2；value clipping开启；梯度PPO裁1、编码器裁.1；观测clip100 | [复旦PPO配置](https://github.com/yly-true/fudan_rl_wheel_leg/blob/8204e853dfd2ed06d85a322e1a998c3d20a3be2c/plane/wheel_legged_gym/envs/base/legged_robot_config.py#L274-L310)。梯度记录裁剪前范数及裁剪比例，非有限值直接停止。 |
| 动作clip | 六路policy输出/history统一clip100；髋目标仍解码到±.2rad，轮目标仍10rad/s/单位；轮速停机guard关闭，电流/扭矩受限 | 参考复旦网络动作数值边界；轮动作100对应1000rad/s，仅是宽松数值边界，不是实车运行速度建议。没有把±100直接当可执行关节角。 |
| PPO其他 | γ=.99、λ=.95、value系数1、entropy .01、desiredKL .005；初始/最大LR3e−4 | 折扣与损失侧重参考复旦。小batch保留3e−4，未复制1e−3。新sequence关闭旧MLP专用硬KL回滚，仅使用标准adaptive KL与PPO clip，不宣称完整策略硬KL≤.02。 |

参考配置：[物理随机化](https://github.com/yly-true/fudan_rl_wheel_leg/blob/8204e853dfd2ed06d85a322e1a998c3d20a3be2c/plane/wheel_legged_gym/envs/base/legged_robot_config.py#L158-L181)、[速度监督](https://github.com/yly-true/fudan_rl_wheel_leg/blob/8204e853dfd2ed06d85a322e1a998c3d20a3be2c/plane/wheel_legged_gym/rsl_rl/algorithms/ppo.py#L261-L278)。

## 对比与边界

保留100Hz策略、500Hz执行、1kHz反馈、10kHz原生闭环物理积分、无额外CAN错峰、现有停车外环和5秒启动阶段。训练64环境×128步×8000次更新，总预算65536000环境步。yaw训练范围仍为0，训练回合35秒，不能宣称覆盖转向或80秒连续保持训练。

本次同时改变了用户指定的多项训练机制；新旧成绩差异不能单独归因于某一项。旧策略仅作为旧方案训练到325轮的基线，不是已收敛策略。学习曲线按相同环境采样步比较；reward/value loss因配方变化不直接横比。

控制协议使用确定性Actor，白噪声与延迟保留，物理参数统一标称值并固定俯仰偏差。每seed含正反0.04/0.08m/s×−1.5/0/+1.5°，7秒启动、10秒行驶、松杆后5秒停车窗、再80秒保持。跟速、停车最大位移、连续低速、长期漂移与首次失稳分别评分；提前失稳锁存失败，不能由自动reset后恢复覆盖。独立seed为42和2027。若全部环境提前失败，提前结束并报告未完成长保持。

复现控制评分：`./manage.sh run scripts/evaluate_motion_parking.py --checkpoint <新检查点> --output outputs/fudan_reference_v1/new_motion.json --seeds 42 2027`。该程序独占GPU时运行；新旧比较必须使用相同训练采样预算，并保留各自checkpoint迭代数，不能拿未训练新网络与325轮基线比较优劣。

纯代码检查、GPU检查、训练过程和控制评分是四种不同证据。普通 `eval` 支持新观测维度的零指令诊断，但不替代上述运动停车协议。现有C/TorchScript/ONNX导出入口明确拒绝新sequence模型，防止只导Actor遗漏历史编码器；本轮没有实车导出。

代码/短时CUDA集成通过与控制效果达标分别报告。控制效果尚未完成新策略验证时，不发布实车模型。

## 本次验证记录

- `./manage.sh test`：259项，244通过、15跳过；纯张量与控制/PPO测试，不运行CPU物理。结果在 `outputs/fudan_reference_v1/unit_checks.json`。
- 实际新配方CUDA集成：18/18通过，包含空间125维、58维Critic、随机物理参数上传、1kHz同源测量与局部reset隔离；仿真0.12秒，闭环误差最大2.701微米，不作为控制效果成绩。
- 旧325轮基线，2662400采样步：两独立种子共24组。跟速1/24、5秒停车位移24/24、停车末速度24/24、80秒保持位移24/24、保持末速度24/24、完整存活24/24；综合1/24。跟速RMSE0.907–6.441cm/s，停车最大位移2.762cm，80秒最大位移3.235cm。基线不是收敛策略。
- `outputs/fudan_reference_v1/baseline_motion.json`保存两份原始NPZ轨迹、完整评分、权重SHA及配置。旧训练日志和权重目录已按用户要求删除，没有复制旧权重。可用 `--rescore`复算评分，但不能重新推理已删除的权重。
- 新运行：`logs/fudan_reference_100hz/20261211_151843_mujoco_warp`，训练PID14060，保护挂起的launcher PID14054。model_0的Actor/Critic/encoder随机初始化，两个优化器state均为空，来源checkpoint为空，26个训练源码SHA全部匹配；证据见 `outputs/fudan_reference_v1/fresh_initialization.json`。

新策略尚处于训练初期，未完成与旧325轮同采样预算的控制对比，不宣称跟速或停车效果已改善。训练实时数据每轮写入 `progress.json`和`metrics.jsonl`；可用 `scripts/summarize_training_comparison.py <metrics.jsonl> --config <resolved_config.json> --output <摘要.json>`按相同采样步提取学习窗口。
