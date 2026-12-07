# 扩展指南：接入新机器人、新控制器与新实验配方

得益于 `src/wheelleg/core/` 的声明式抽象，扩展新机器人、新控制器或新实验无需复制仿真后端代码。

## 1. 接入新的五连杆轮腿机器人（`RobotSpec`）

1. 在 `assets/<my_robot>/` 下放置你的 CAD 资产：
   - URDF 文件与视觉/碰撞网格（`.obj` / `.stl`）
   - `loop_constraints.json`（闭环锚点、主动/被动关节列表、几何尺寸和执行器力矩限制）
2. 复制 `configs/wheelleg/` 为 `configs/<my_robot>/`，按你的机器人修改其中的 `robot.json`（资产路径、关节顺序与运动学零偏）、`env.json` 与控制器 JSON（如 `direct_pd.json` / `rainforce.json`）。
3. 直接通过 `--robot <my_robot>` 在两个后端使用（加载器会自动优先读取 `configs/<my_robot>/` 下的 `robot.json`、`env.json` 与控制器配置）：
   ```bash
   ./manage.sh train --backend mujoco --robot <my_robot> --num-envs 8
   ./manage.sh train --backend isaacgym --robot <my_robot> --num-envs 256
   ```

核心实现见 [src/wheelleg/core/model/robot_spec.py](../src/wheelleg/core/model/robot_spec.py)。

## 2. 接入自定义控制器执行链（`ExecutionChain`）

1. 继承 [src/wheelleg/core/control/base_execution.py](../src/wheelleg/core/control/base_execution.py) 中的 `ExecutionChain`，实现：
   - `reset(ids, q, v, sensors)`
   - `prepare(actions, commands, height_targets)`
   - `step_substep(substep, q, v, sensors)` → 返回 6 维关节力矩张量
2. 注册你的执行链：
   ```python
   from wheelleg.core.control.base_execution import ExecutionChain, register_execution

   class MyExecution(ExecutionChain):
       ...

   register_execution("my_ctrl", MyExecution)
   ```
3. 提供对应的 JSON 控制器配置（包含 `"type": "my_ctrl"`）并在训练时通过 `--controller configs/my_ctrl.json` 加载，即可同时运行于 MuJoCo 和 Isaac Gym。

内置参考实现：
- `direct_pd`：[src/wheelleg/core/control/base_execution.py](../src/wheelleg/core/control/base_execution.py)
- `rainforce`：[src/wheelleg/core/control/execution.py](../src/wheelleg/core/control/execution.py)

## 3. 新增声明式实验配方

在 `configs/experiments/` 下新建 JSON 文件，只需声明与默认配置（`configs/wheelleg/` + `configs/common/`）的差异：

```json
{
  "name": "my_experiment",
  "description": "Custom direct_pd experiment with lower hip damping.",
  "controller": "direct_pd",
  "overrides": {
    "env": {
      "control": {
        "leg_kd": 0.04
      }
    },
    "train": {
      "algorithm": {
        "learning_rate": 0.0001
      }
    }
  }
}
```

运行方式：

```bash
./manage.sh train --backend mujoco --experiment my_experiment --num-envs 8
```

详细配置字段见 [configs/README.md](../configs/README.md)。
