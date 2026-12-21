"""Composable, simulator-independent configuration loader for WheelLeg experiments.

Configs are organized per robot (`configs/<robot>/{robot,env,rainforce,direct_pd}.json`),
with cross-robot defaults under `configs/common/{ppo,acceptance}.json` and declarative
experiment recipes under `configs/experiments/*.json`. Every training run snapshots a
standalone `resolved_config.json` into its log directory.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from wheelleg import REPO_ROOT as ROOT
from wheelleg.core.model.robot_spec import (
    DEFAULT_ROBOT_CONFIG,
    RobotSpec,
    resolve_robot_spec,
)

CONFIG_DIR = ROOT / "configs"
DEFAULT_ROBOT_NAME = "wheelleg"
DEFAULT_ROBOT_DIR = CONFIG_DIR / DEFAULT_ROBOT_NAME
COMMON_DIR = CONFIG_DIR / "common"
EXPERIMENTS_DIR = CONFIG_DIR / "experiments"

DEFAULT_ENV_CONFIG = DEFAULT_ROBOT_DIR / "env.json"
DEFAULT_PPO_CONFIG = COMMON_DIR / "ppo.json"
DEFAULT_ACCEPTANCE_CONFIG = COMMON_DIR / "acceptance.json"


def deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict obtained by recursively merging `override` into `base`."""
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def parse_override_value(raw: str):
    """Parse a CLI override value using JSON rules, falling back to string."""
    text = raw.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def apply_dotted_overrides(config: dict, overrides: list[str] | tuple[str, ...]) -> dict:
    """Apply `section.subkey=value` overrides onto a copy of `config`."""
    updated = deepcopy(config)
    for item in overrides or ():
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'; expected 'dotted.key=value'")
        key_path, raw_value = item.split("=", 1)
        parts = [part.strip() for part in key_path.split(".") if part.strip()]
        if not parts:
            raise ValueError(f"Invalid empty key path in override '{item}'")
        cursor = updated
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = parse_override_value(raw_value)
    return updated


# The public run conveniences and their executable configuration aliases must
# agree; a value in a resolved snapshot must never be silently discarded.
_RUN_ALIASES = {
    "env.env.initial_leg_length": "height",
    "env.env.episode_length_s": "episode_seconds",
    "train.num_steps_per_env": "rollout_steps",
    "train.algorithm.learning_rate": "learning_rate",
}


def synchronize_run_config(config: dict) -> dict:
    run, env, train = config["run"], config["env"], config["train"]
    height = float(run["height"])
    env["env"]["initial_leg_length"] = height
    env["env"]["episode_length_s"] = float(run["episode_seconds"])
    if not env["commands"].get("random_commands"):
        env["commands"]["command"] = [0., 0., 0., height]
        env["commands"]["leg_length_range"] = [height, height]
    train["num_steps_per_env"] = int(run["rollout_steps"])
    lr = float(run["learning_rate"])
    algorithm = train["algorithm"]
    previous_lr = float(algorithm["learning_rate"])
    previous_max = float(algorithm.get("max_learning_rate", previous_lr))
    algorithm["learning_rate"] = lr
    algorithm["max_learning_rate"] = lr if previous_max == previous_lr else max(previous_max, lr)
    return config


def apply_run_overrides(config: dict, overrides=()) -> dict:
    """Last explicit alias wins, including run.* versus env/train.* overrides."""
    result = deepcopy(config)
    for item in overrides or ():
        previous_lr = result["train"]["algorithm"]["learning_rate"]
        previous_max = result["train"]["algorithm"].get("max_learning_rate", previous_lr)
        result = apply_dotted_overrides(result, [item])
        key, value = item.split("=", 1)
        key = ".".join(part.strip() for part in key.split(".") if part.strip())
        if key in _RUN_ALIASES:
            alias = _RUN_ALIASES[key]
            result["run"][alias] = parse_override_value(value)
            if alias == "learning_rate" and previous_max == previous_lr:
                result["train"]["algorithm"]["max_learning_rate"] = parse_override_value(value)
        # Synchronize immediately so ordering is well defined.
        synchronize_run_config(result)
    return synchronize_run_config(result)


def _resolve_json_path(path_or_rel: Path | str) -> Path:
    path = Path(path_or_rel)
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    return path


def _resolve_robot_arg(robot: RobotSpec | Path | str | dict | None):
    if isinstance(robot, str) and not robot.endswith(".json"):
        named = CONFIG_DIR / robot / "robot.json"
        if named.is_file():
            return named
    return robot


def _robot_config_dir(robot_ref) -> Path:
    if isinstance(robot_ref, (str, Path)):
        p = _resolve_json_path(robot_ref)
        if p.is_file():
            return p.parent
    return DEFAULT_ROBOT_DIR


def _load_controller_config(
    controller: str | Path, robot_dir: Path | None = None
) -> tuple[str, dict]:
    if isinstance(controller, Path) or str(controller).endswith(".json"):
        data = json.loads(_resolve_json_path(controller).read_text())
    else:
        search_dirs = [d for d in (robot_dir, DEFAULT_ROBOT_DIR) if d is not None]
        found = None
        for d in search_dirs:
            candidate = d / f"{controller}.json"
            if candidate.is_file():
                found = candidate
                break
        if found is None:
            available = tuple(
                sorted(
                    p.stem
                    for p in (robot_dir or DEFAULT_ROBOT_DIR).glob("*.json")
                    if p.stem not in ("robot", "env")
                )
            )
            raise ValueError(
                f"Unknown controller '{controller}'. Available: {available}, or pass a JSON file path."
            )
        data = json.loads(found.read_text())

    ctrl_type = data.get("type")
    if ctrl_type is None or ctrl_type == "rainforce":
        params = {k: v for k, v in data.items() if k != "type"}
        return "rainforce", params
    return "execution", data


def list_experiments() -> tuple[str, ...]:
    """Return available built-in experiment recipe names under configs/experiments/."""
    if not EXPERIMENTS_DIR.is_dir():
        return ()
    return tuple(sorted(path.stem for path in EXPERIMENTS_DIR.glob("*.json")))


def load_acceptance_config(path: Path | str | None = None) -> dict:
    """Load acceptance thresholds from configs/common/acceptance.json or a custom file."""
    target = DEFAULT_ACCEPTANCE_CONFIG if path is None else _resolve_json_path(path)
    return deepcopy(json.loads(target.read_text()))


def standing_config(
    height: float = 0.09,
    robot: RobotSpec | Path | str | dict | None = None,
    controller: str | Path = "rainforce",
    env_base: Path | str | None = None,
) -> dict:
    """Return the shared dual-backend balance environment configuration."""
    robot_ref = _resolve_robot_arg(robot)
    robot_dir = _robot_config_dir(robot_ref)
    if env_base is not None:
        env_path = _resolve_json_path(env_base)
    elif (robot_dir / "env.json").is_file():
        env_path = robot_dir / "env.json"
    else:
        env_path = DEFAULT_ENV_CONFIG

    config = deepcopy(json.loads(env_path.read_text()))
    section, controller_cfg = _load_controller_config(controller, robot_dir=robot_dir)
    config[section] = controller_cfg

    if robot_ref is not None:
        spec = resolve_robot_spec(robot_ref)
        if isinstance(robot_ref, (str, Path)):
            try:
                config["robot"] = str(Path(robot_ref).resolve().relative_to(ROOT))
            except ValueError:
                config["robot"] = str(robot_ref)
        elif isinstance(robot_ref, dict):
            config["robot"] = deepcopy(robot_ref)
        else:
            config["robot"] = str(DEFAULT_ROBOT_CONFIG.relative_to(ROOT))
        config["control"]["leg_feedforward_force"] = spec.default_support_force_n

    config["balance_training"] = "standing_v1"
    config["env"]["initial_leg_length"] = height
    config["env"]["fix_base"] = False
    config["env"]["spacing"] = 1.5
    config["env"]["balance_initial_com"] = True
    config["commands"].update(
        random_commands=False,
        command=[0.0, 0.0, 0.0, height],
        forward_speed_range=[0.0, 0.0],
        yaw_speed_range=[0.0, 0.0],
        leg_length_range=[height, height],
        command_resample_seconds=0.0,
    )
    return config


def training_config(
    steps: int = 256,
    learning_rate: float = 3e-4,
    train_base: Path | str | None = None,
) -> dict:
    """Return the shared PPO hyperparameters for balance training."""
    train_path = DEFAULT_PPO_CONFIG if train_base is None else _resolve_json_path(train_base)
    config = deepcopy(json.loads(train_path.read_text()))
    config["num_steps_per_env"] = steps
    config["algorithm"]["learning_rate"] = learning_rate
    config["algorithm"]["max_learning_rate"] = learning_rate
    return config


def _resolve_experiment_path(experiment: str | Path) -> Path:
    path = Path(experiment)
    if path.is_file():
        return path.resolve()
    rel = (ROOT / path).resolve()
    if rel.is_file():
        return rel
    named = EXPERIMENTS_DIR / f"{experiment}.json"
    if named.is_file():
        return named.resolve()
    raise FileNotFoundError(
        f"Experiment config not found: '{experiment}'. "
        f"Available recipes: {list_experiments()}"
    )


def load_experiment_config(
    experiment: str | Path,
    overrides: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Compose a full resolved experiment dict from a recipe or a saved snapshot."""
    recipe_path = _resolve_experiment_path(experiment)
    raw = json.loads(recipe_path.read_text())

    if raw.get("resolved"):
        return apply_run_overrides(raw, overrides)

    run_cfg = dict(
        height=0.09,
        episode_seconds=80.0,
        iterations=200,
        rollout_steps=256,
        learning_rate=3e-4,
        seed=42,
    )
    run_cfg.update(raw.get("run", {}))

    env_cfg = standing_config(
        height=float(run_cfg["height"]),
        robot=raw.get("robot"),
        controller=raw.get("controller", "rainforce"),
        env_base=raw.get("env_base"),
    )
    env_cfg["env"]["episode_length_s"] = float(run_cfg["episode_seconds"])

    train_cfg = training_config(
        steps=int(run_cfg["rollout_steps"]),
        learning_rate=float(run_cfg["learning_rate"]),
        train_base=raw.get("train_base"),
    )
    acceptance_cfg = load_acceptance_config(raw.get("acceptance"))

    try:
        source_recipe = str(recipe_path.relative_to(ROOT))
    except ValueError:
        source_recipe = str(recipe_path)

    resolved_robot = env_cfg.get(
        "robot", str(DEFAULT_ROBOT_CONFIG.relative_to(ROOT))
    )
    resolved = dict(
        resolved=True,
        name=raw.get("name", recipe_path.stem),
        description=raw.get("description", ""),
        source_recipe=source_recipe,
        robot=resolved_robot,
        run=run_cfg,
        env=env_cfg,
        train=train_cfg,
        acceptance=acceptance_cfg,
    )

    if raw.get("overrides"):
        additions = raw["overrides"]
        resolved = deep_merge(resolved, additions)
        for dotted, alias in _RUN_ALIASES.items():
            if alias in additions.get("run", {}):
                continue
            node = additions
            for part in dotted.split("."):
                if not isinstance(node, dict) or part not in node:
                    break
                node = node[part]
            else:
                resolved["run"][alias] = node
    return apply_run_overrides(resolved, overrides)
