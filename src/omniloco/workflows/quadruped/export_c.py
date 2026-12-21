"""Export any N-DOF quadruped checkpoint to a verified heap-free FP32 C99 MCU deployment bundle.

Usage:
    ./manage.sh export-quadruped --checkpoint <model.pt> --output exports/quadruped_12dof/mcu_c99
"""

from __future__ import annotations

import argparse
from pathlib import Path

from omniloco import REPO_ROOT
from omniloco.deployment.generic_c import export_articulated_package


def main(argv=None):
    ap = argparse.ArgumentParser(description="Export any N-DOF quadruped checkpoint to verified FP32 C99.")
    ap.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "exports/quadruped_dog12/policy.pt")
    ap.add_argument("--output", type=Path, default=REPO_ROOT / "exports/quadruped_dog12/mcu_c99")
    ap.add_argument("--zip", dest="zip_path", type=Path, default=REPO_ROOT / "exports/quadruped_dog12/quadruped_dog12_mcu_fp32.zip")
    ap.add_argument("--model-name", default="quadruped_dog12")
    ap.add_argument("--robot", type=str, default=None)
    args = ap.parse_args(argv)
    export_articulated_package(
        args.checkpoint,
        args.output,
        model_name=args.model_name,
        robot_spec=args.robot,
        zip_path=args.zip_path,
    )


if __name__ == "__main__":
    main()
