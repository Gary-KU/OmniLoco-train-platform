# 轮足训练链路与开源源码核对

核对日期：2026-12-11。对象是 `retrain_mujoco_warp_100hz` 从零训练配方、MuJoCo Warp 执行路径及共享控制代码。公开源码对照只证明实现与配置事实；不能据此认定某个差异导致实车失败，也不能代替独立种子的控制效果验收。

固定参考版本：

- [复旦训练](https://github.com/yly-true/fudan_rl_wheel_leg/tree/8204e853dfd2ed06d85a322e1a998c3d20a3be2c)：`8204e853`。
- [复旦部署源码快照](https://github.com/chushanxiaodaoshi/XYEGA_RM2026_WheelLeg_Infatry_RLdeploy/tree/fcfdd3959be5c9b00893ec0701a591ddbf55b830)：`fcfdd395`；作者说明不是可独立编译的完整固件。
- [华南虎训练](https://github.com/scutrobotlab/wheeled-legged_RL/tree/1a26356d6f591734d4f6f666f5cead1a6925da67)：`1a26356d`。
- [华南虎部署](https://github.com/scutrobotlab/wheelbipe_ros2_sim2sim/tree/dd367bf78c7e393d811595edeb4affe253156c95)：`dd367bf7`。

| 核对项 | 公开源码事实 | 本工程实际情况与处理 |
|---|---|---|
| 策略与控制分频 | 复旦训练100/200Hz，部署快照100/500Hz；华南虎训练50/200Hz，部署50/500Hz | 保留策略100Hz、执行500Hz、反馈1kHz。MuJoCo Warp物理积分10kHz；积分频率不是策略或电机控制频率。|
| CAN时序 | 两份已核对训练链路均未见逐帧CAN分组调度；复旦实车代码明确使用CAN，华南虎上位机公开边界为串口到H7 | 主训练配方设 `simulation_can_sync_delay_s=0.0`：每个500Hz控制拍同时提交六路目标，不附加总线错峰。基础执行器模型保留，便于以后用实测时间戳对照。|
| 延迟与误差传播 | 华南虎启用观测/动作延迟；复旦有动作延迟实现，当前开关关闭 | 修复每10ms内第一次控制用带误差IMU、后四次用理想IMU的混合路径。统一1kHz测量模型，500Hz执行及100Hz Actor读取同一带偏差/噪声/延迟的测量。|
| 延迟单位 | 各项目延迟步数必须结合实际推进时钟解释 | 本工程 `sensors.delay_steps` 仍以策略周期计；100Hz下1步是10ms。1kHz测量队列换算为10个采样间隔，避免修复时误改成1ms。|
| 模型版本与续训 | 相同观测维度不等于相同测量语义 | 新训练快照明确保存 `feedback_shared_v1`、采样/策略周期及噪声抽样时序；旧检查点缺版本或语义不同，禁止完整恢复优化器，显式Actor-only转移才允许并记录差异。|
| 动作语义与单位 | 复旦腿为角度目标、轮为速度目标，PD后限扭矩；华南虎也有轮速模式 | 本工程四腿是本机IK相对角度目标，两轮是前进方向角速度目标。保留本机几何、符号和力矩/电流边界，不能照搬别机PD数值或关节映射。|
| 轮目标限制 | 华南虎轮速模式存在目标限制；这不证明适合本机的限制数值 | 按用户授权，新配方取消轮Actor目标限幅和轮速停机阈值；电流/扭矩限制仍保留。该配置仅用于仿真训练，尚无实车效果资格。|
| 训练覆盖 | 复旦实际重采样运动指令；华南虎有运动、站立与特殊模式采样 | 新配方随机前进±0.12m/s、40%零指令、3s重采样。前5s为接管阶段；需检查Actor存活到5s后的实际运动样本，不能仅以配置非零断言学到了运动。|
| 停车切换 | 华南虎有站立死区与零速惩罚，但阈值服务于其自己的速度范围 | 本机停车奖励按用户目标为零且斜坡接近零判定；低速非零目标不会直接当停车。编码器外环与俯仰补偿仍保留，需要独立消融判断相互作用。|
| 奖励与课程 | 华南虎有速度跟踪、零速、动作变化、轮速/功率等项；复旦有运动指令与课程实现 | 本机当前locomotion奖励确实接入，包含跟速、姿态、腿长、停车位置和失败项；没有动作变化率/能耗项。本次不同时改奖励权重。第一阶段yaw=0、回合35s，没有自动转向课程，也未覆盖80s连续保持。|
| 观测与Critic | 华南虎提供policy/critic分开的观测，critic可含仿真线速度等信息 | 本机Actor/Critic当前共用132维传感历史，Actor不读取车体真值速度。非对称Critic尚未实现，属于可研究差异，并非已证实失败原因。|
| 测速与安装杆运动 | 别机的串/并联映射不能替代本机CAD运动学 | 本机已有车轮相对转角、俯仰、安装杆转动及轮心移动补偿。128组纯运动学差分核对未发现符号/Jacobian错误；结论限于平面无滑模型，不证明实车里程准确。|
| 滤波位置 | 轮速反馈滤波与策略动作滤波是不同环节 | 保留1kHz轮速反馈上的一阶约25Hz假设。阶次/实机位置未确认；其他几何补偿项未做相同低通，动态相位仍待验证。此前去滤波没有改善完整跟速+停车评分，不能据此直接去滤波。|
| PPO终止/重置 | 超时应使用重置前的terminal observation bootstrap | 修复全批terminal observation与稀疏terminal IDs混用，防止部分环境超时时PPO报错或误读重置状态。|
| GPU训练前检查 | 仿真错误与机械跌倒需要区分 | 启动器先用实际配方做短时CUDA检查，逐拍累计非有限值、overflow和invalid，避免前面报错后自动重置、最后一拍恢复就误通过。只允许预算参数覆盖，控制器/模型改动必须进入被检查的配方。|
| 策略周期元数据 | 训练和部署必须知道实际策略周期 | 修复旧action contract把policy周期写成执行器2ms的问题；100Hz新训练应明确写10ms，执行器仍2ms。|
| 配方入口 | 显式配方覆盖必须真正作用到执行配置 | 修复冗余 `--controller rainforce` 重新加载默认控制器并抹掉配方滤波/限幅设置的问题。训练保存关键观测、里程、外环与执行文件哈希。|
| 热保护重置 | 实车热/过载状态可以跨控制接管保留；独立新训练回合不必等于冷机 | `hip_overload_ms`继续按现有固件语义跨回合保留。训练后期可能处于连续扭矩降额，新评估实例则从冷机起步；不能将两者混称相同峰值能力。|

执行模型中仍未标定的参数包括电流时间常数0.67ms、轮Kt估计值、200A/s腿电流目标斜率、4ms腿阻尼滤波、`differential_first`分配器，以及实车25Hz轮速滤波的准确实现。它们是当前模拟设置，不是本次源码对照得到的实测事实。已保留用户现有PD及外环修改。

统一测量修复覆盖IMU及13维传感帧。原始关节PD仍按现有执行合约使用 `feedback_q/v`（1kHz编码器及轮速低通），没有额外施加这套13维白噪声与10ms延迟；不能声称所有关节反馈误差都已经标定。不同回合重置分支也会影响共享随机源后续抽样，不能宣称不同失稳轨迹仍有完全相同的噪声序列。

CAN分组模型的原语义也已核对：2/3ms是首次发送相位，随后各组每2ms读取最新目标；没有逐代运输FIFO。不能把它描述成每个命令固定延迟2/3ms。关闭错峰只建立简化训练条件，不证明实车通信延迟为零。

具体参考文件：

- 复旦：[训练时钟和延迟开关](https://github.com/yly-true/fudan_rl_wheel_leg/blob/8204e853dfd2ed06d85a322e1a998c3d20a3be2c/plane/wheel_legged_gym/envs/base/legged_robot_config.py)、[指令重采样与PD](https://github.com/yly-true/fudan_rl_wheel_leg/blob/8204e853dfd2ed06d85a322e1a998c3d20a3be2c/plane/wheel_legged_gym/envs/base/legged_robot.py#L684-L763)、[部署2ms任务](https://github.com/chushanxiaodaoshi/XYEGA_RM2026_WheelLeg_Infatry_RLdeploy/blob/fcfdd3959be5c9b00893ec0701a591ddbf55b830/source_code/User/Task/robot_task/robot_task.cpp#L15-L35)、[每5拍推理及每拍PD](https://github.com/chushanxiaodaoshi/XYEGA_RM2026_WheelLeg_Infatry_RLdeploy/blob/fcfdd3959be5c9b00893ec0701a591ddbf55b830/source_code/User/Application/chassis/chassis.cpp#L501-L567)、[CAN电机配置](https://github.com/chushanxiaodaoshi/XYEGA_RM2026_WheelLeg_Infatry_RLdeploy/blob/fcfdd3959be5c9b00893ec0701a591ddbf55b830/source_code/User/Application/chassis/chassis.h#L218-L281)。
- 华南虎：[V14实际配置、延迟、奖励及命令](https://github.com/scutrobotlab/wheeled-legged_RL/blob/1a26356d6f591734d4f6f666f5cead1a6925da67/source/agent_tasks/agent_tasks/direct/wheelbipe/wheelbipe_V14/env_cfg.py)、[动作/观测/奖励执行](https://github.com/scutrobotlab/wheeled-legged_RL/blob/1a26356d6f591734d4f6f666f5cead1a6925da67/source/agent_tasks/agent_tasks/direct/wheelbipe/wheelbipe25_v3/env.py)、[轮速模式与目标限制](https://github.com/scutrobotlab/wheeled-legged_RL/blob/1a26356d6f591734d4f6f666f5cead1a6925da67/source/agent_tasks/agent_tasks/direct/wheelbipe/wheelbipe25_v3/env_cfg.py#L405-L415)、[部署分频](https://github.com/scutrobotlab/wheelbipe_ros2_sim2sim/blob/dd367bf78c7e393d811595edeb4affe253156c95/src/controllers/template_ros2_controller/config/template_ros2_controller_parameters.yaml#L1-L16)。

新路径已有纯CPU张量、运动学和控制钩子复现；这些检查不运行CPU物理，不能代替CUDA graph及控制效果验证。初次静态审计时GPU驱动报告 `gpu_recovery_action=Reboot`。2026-12-11恢复后，实际配方的14项CUDA集成检查全部通过，包含新1kHz测量、CUDA graph复播、原生闭环和部分重置隔离；检查仅0.12秒，不代表控制效果达标。

当天14:20，512环境初始化触发主机OOM，内核终止Python；单份CAD模型缓冲约63.38MiB，512份超过31GiB。训练改为64环境、8000轮、每轮128步，保持65536000总采样步；14:21启动的新运行已保存随机初始化Actor/Critic并完成PPO更新。运行目录为 `logs/retrain_mujoco_warp_100hz/20261211_142158_mujoco_warp`，该结论仅证明训练已启动。`scripts/retrain_gpu.sh`先检查设备与实际配方的CUDA集成，再进入从零训练。

后续控制验收仍须使用相同目标、时长及独立种子，同时检查松杆前跟速、停车5秒内位移≤5cm、末0.5秒持续速度<2cm/s、提前失稳和80秒保持，并覆盖−1.5°/0°/+1.5°俯仰偏差。原model_80及旧日志已按用户要求删除，不能再重跑原权重基线；新结果需要以保存的代码、配置和新权重建立可复现对照。

现有统一 `eval` 入口仅做零指令站立评估，不能替代松杆停车协议；旧导出资格检查仍要求 `backend=mujoco`，尚未迁移为新的Warp控制验收协议，会拒绝新GPU报告。本次没有发布或导出实车策略。正式控制验收工作流与长期停车/转向训练覆盖仍未完成。
