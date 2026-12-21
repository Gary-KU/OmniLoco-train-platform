"""Thin ExecutionChain adapter wrapping MyLegwheelLMPCController."""

from __future__ import annotations

from omniloco.core.control.lmpc.controller import MyLegwheelLMPCConfig, MyLegwheelLMPCController
from omniloco.core.control.lqr.execution import MyLegwheelLQRExecution
from omniloco.core.model.robot_spec import RobotSpec


class MyLegwheelLMPCExecution(MyLegwheelLQRExecution):
    """Adapts `MyLegwheelLMPCController` to the shared `ExecutionChain` + `CurrentLoop` contract."""

    def __init__(
        self,
        count: int,
        physics_dt: float,
        config: dict | MyLegwheelLMPCConfig | None = None,
        device: str = "cpu",
        motor_model: dict | None = None,
        robot: RobotSpec | None = None,
    ):
        if isinstance(config, MyLegwheelLMPCConfig):
            lmpc_cfg = config
        else:
            raw = {
                k: v
                for k, v in (config or {}).items()
                if k in MyLegwheelLMPCConfig.__dataclass_fields__
            }
            lmpc_cfg = MyLegwheelLMPCConfig(**raw)
        super().__init__(
            count,
            physics_dt,
            config=lmpc_cfg,
            device=device,
            motor_model=motor_model,
            robot=robot,
        )
        self.controller = MyLegwheelLMPCController(count, lmpc_cfg, self.robot, device=device)
