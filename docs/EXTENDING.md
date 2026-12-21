# 扩展指南：接入新机器人、新控制器与新实验配方

得益于 `src/omniloco/core/` 的声明式 `RobotSpec` 与参数化 C99 代码生成，**任意尺寸、重量、连杆长度和电机参数的五连杆并联轮腿机器人**均可无需修改 Python / C 源码，直接跑通 **校验 → 训练 → 死区蒸馏 → 评测 → 嵌入式 C99 部署导出** 全链路。

---

## 1. 接入新的五连杆轮腿机器人（零改代码全流程）

### 步骤 1：准备 CAD 资产（`assets/<my_robot>/`）
在 `assets/<my_robot>/` 下放置你的机器人模型：
- `urdf/Robot_Model.urdf` 与视觉/碰撞网格（`meshes/*.obj` 或 `.stl`）
- `loop_constraints.json`（参考 [assets/wheelleg/loop_constraints.json](../assets/wheelleg/loop_constraints.json)），声明：
  - `active_joints`（顺序固定为 `[左前髋, 左后髋, 右前髋, 右后髋, 左轮, 右轮]`）与 `passive_joints`
  - `constraints`（左右两侧五连杆闭环铰链锚点坐标）
  - `cad_geometry`（`upper_m`、`lower_m`、`hip_span_m`、`hip4_down_m`、`tire_radius_m`、`wheel_track_m`、`recommended_validation_command_range_m`）
  - `actuator_limits`（`hip_peak_nm`、`hip_continuous_nm`、`hip_peak_duration_s`、`wheel_peak_nm`）

### 步骤 2：编写机器人描述文件（`configs/<my_robot>/robot.json`）
复制 `configs/wheelleg/robot.json` 为 `configs/<my_robot>/robot.json`，按你的电机坐标约定填写：

```json
{
  "name": "my_5kg_wheelleg",
  "asset_root": "assets/my_5kg_wheelleg",
  "loop_constraints": "loop_constraints.json",
  "model_info": "model_info.json",
  "wheel_bodies": ["left_wheel", "right_wheel"],
  "wheel_forward_signs": [-1.0, 1.0],
  "hip_zero_offsets_rad": [2.356194490192345, 0.7853981633974483],
  "hip_left_right_indices": {
    "phi1": [0, 3],
    "phi4": [1, 2]
  },
  "sensor_leg_angle_signs": [1.0, -1.0]
}
```

### 步骤 3：定制你的训练配方（`configs/experiments/<my_robot>.json`）
复制 [configs/experiments/wheelleg_v3.json](../configs/experiments/wheelleg_v3.json)，重点修改这 5 组参数（均已解除小车写死上限，支持大扭矩/大电流电机）：
1. `env.robot`: `"configs/<my_robot>/robot.json"`
2. `env.env.initial_leg_length` 与 `env.commands.leg_length_range`：按你的机械行程留出 `≥ 5%` 伸展缓冲余量；
3. `env.commands.height_envelope`：配置 3 个腿高节点对应的最大车速、加速度、急刹减速度与转向限幅（不填也会自动按 `leg_length_range` 比例生成）：
   ```json
   "height_envelope": {
     "leg_knots_m": [0.16, 0.20, 0.24],
     "vx_max_m_s": [1.40, 1.15, 0.85],
     "accel_m_s2": [0.90, 0.75, 0.55],
     "stop_decel_m_s2": [1.10, 0.85, 0.60],
     "yaw_cap_max_rad_s": 2.5
   }
   ```
4. `env.control`：`leg_kp`、`leg_kd`、`leg_differential_kd`、单腿支撑前馈 `leg_feedforward_force ≈ (总质量 - 两轮质量) * 9.81 / 2`；
5. `env.rainforce` & `env.sensors` & `env.motor_model`：填入你实测的 `hip_kt_nm_a`、`hip_iq_limit_a`、`hip_iq_slew_a_s`、`wheel_velocity_kd_nm_s_rad`、`wheel_budget_end_nm`、`wheel_soft_limit_start_rad_s`、`wheel_soft_limit_end_rad_s`、`wheel_guard_rad_s`、`gyro_lpf_tau_s` 和 FOC/CAN 延迟。

### 步骤 4：一键校验、训练、蒸馏、验收与 C99 导出
```bash
# 1. 静态闭环与质量/质心校验
./manage.sh check-model --robot my_5kg_wheelleg

# 2. GPU 并行训练（自动读取新机器人几何、电机限幅、高度安全包络与镜像对称）
./manage.sh train-v3 --robot my_5kg_wheelleg --recipe configs/experiments/my_5kg_wheelleg.json --iterations 1500 --lr 3e-4

# 3. 临界阻尼抗晃动蒸馏
./manage.sh distill-v3 --robot my_5kg_wheelleg --recipe configs/experiments/my_5kg_wheelleg.json \
  --checkpoint logs/wheelleg_v3/<run>/model_1500.pt --output logs/wheelleg_v3/my_robot_deadbeat.pt

# 4. 运行四大核心验收基准（镜像 / 巡航纹波 / 冲击阻尼 / 高腿急刹）
./manage.sh eval-v3 --robot my_5kg_wheelleg --recipe configs/experiments/my_5kg_wheelleg.json \
  --checkpoint logs/wheelleg_v3/my_robot_deadbeat.pt

# 5. 一键导出该机器人专属 FP32 C99 部署包（自动生成专属五连杆 ik()、软限速、cmd_slew、selftest 与验证）
./manage.sh export-v3 --robot my_5kg_wheelleg --model-name my_5kg_wheelleg \
  --checkpoint logs/wheelleg_v3/my_robot_deadbeat.pt --output exports/my_5kg_wheelleg/h7_c99
```

> 完整的 4.2 kg 自定义大尺寸五连杆轮腿端到端测试（`RainForce` 大电流/大扭矩 + 自定义高度包络 + 自动 C99 代码生成 + 1,281/512/6,000 拍校验）见 [tests/test_wheelleg_v3_contracts.py](../tests/test_wheelleg_v3_contracts.py)。

---

## 2. 接入任意 12-DOF 机械狗 / 16-DOF 轮足四足（零改代码全流程）

依托 [ArticulatedRobotSpec](../src/omniloco/core/model/articulated_spec.py)、[JointMITExecution](../src/omniloco/core/control/joint_mit.py)、[GenericJointMirror](../src/omniloco/learning/generic_mirror.py) 与 [generic_c.py](../src/omniloco/deployment/generic_c.py)，你可以直接接入任意开源或自研四足（Unitree Go2 / A1 / Aliengo / Lite3 / Mini Cheetah / 16-DOF 轮足狗）：

1. 将你的 MJCF（`.xml`）或 URDF（`.urdf`）放到 `assets/<my_dog>/`；
2. 复制 [configs/quadruped/robot.json](../configs/quadruped/robot.json) 为 `configs/<my_dog>/robot.json`，按你的模型填写：
   - `active_joints`（任意 `N` 个驱动关节）、`foot_bodies`（足端刚体名）
   - `default_joint_pos`、`kp`、`kd`、`action_scale`、`torque_limits_nm`、`nominal_base_height_m`
   - `mirror_joint_perm` 与 `mirror_joint_sign`（XZ 平面镜像置换与符号表，加载时自动校验 `M(M(x)) == x` 严格对合）
   - 若为 **16-DOF 轮足四足**，额外填入 `wheel_joint_indices: [12, 13, 14, 15]`，执行链与 C99 导出器会自动对腿关节做位置 MIT-PD、对轮关节做速度控制。
3. 一键训练、3D 试驾与嵌入式 C99 导出：
   ```bash
   ./manage.sh train-quadruped --robot configs/<my_dog>/robot.json --num-envs 512 --iterations 800
   ./manage.sh drive-quadruped --checkpoint logs/quadruped/<run>/model_800.pt
   ./manage.sh export-quadruped --checkpoint logs/quadruped/<run>/model_800.pt --model-name my_dog
   ```

---

## 3. 扩展到非五连杆双轮腿（如串联两连杆轮腿）

如果你的轮腿不是五连杆闭环，而是**串联两连杆（每腿 1 髋 + 1 膝 + 1 轮，同为 6 主动 DOF）**：
- `SpatialTask`、`MujocoWarpWheelLeg`、1 kHz 延迟/滤波模型、125D 空间序列观测、PPO 训练与死区蒸馏流水线均可以直接复用；
- 需要替换以下 3 处运动学绑定：
  1. [src/omniloco/core/model/kinematics.py](../src/omniloco/core/model/kinematics.py) 中的 `fivebar()` 与 `inverse_symmetric()`；
  2. [src/omniloco/core/control/leg_control.py](../src/omniloco/core/control/leg_control.py) 中的 `_radial_leg_jacobian()`（用于径向重力前馈）；
  3. [src/omniloco/workflows/v3/export_h7.py](../src/omniloco/workflows/v3/export_h7.py) 中 `emit_h7_policy_c()` 生成的 C99 `ik()` 函数。

---

## 3. 接入自定义控制器执行链（`ExecutionChain`）

1. 继承 [src/omniloco/core/control/base_execution.py](../src/omniloco/core/control/base_execution.py) 中的 `ExecutionChain`，实现 `reset`、`prepare`、`apply_substep`。
2. 注册你的执行链：
   ```python
   from omniloco.core.control.base_execution import ExecutionChain, register_execution

   class MyExecution(ExecutionChain):
       ...

   register_execution("my_ctrl", MyExecution)
   ```
3. 提供对应的 JSON 控制器配置（包含 `"type": "my_ctrl"`）并在训练时通过 `--controller configs/my_ctrl.json` 加载。

---

## 4. 新增声明式实验配方（通用双后端接口）

在 `configs/experiments/` 下新建 JSON 文件，只需声明与默认配置的差异：

```json
{
  "name": "my_experiment",
  "description": "Custom direct_pd experiment with lower hip damping.",
  "controller": "direct_pd",
  "overrides": {
    "env": { "control": { "leg_kd": 0.04 } },
    "train": { "algorithm": { "learning_rate": 0.0001 } }
  }
}
```

运行：`./manage.sh train --backend isaacgym --experiment my_experiment --num-envs 256`。详细字段见 [configs/README.md](../configs/README.md)。
