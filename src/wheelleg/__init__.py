"""Five-bar wheel-legged robot RL and dual-backend simulation package."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
_VENDOR_DIR = str(REPO_ROOT / "third_party")
if _VENDOR_DIR not in sys.path:
    sys.path.insert(0, _VENDOR_DIR)

__all__ = ["REPO_ROOT"]
