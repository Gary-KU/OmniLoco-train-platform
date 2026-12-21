"""Static architecture boundary checks (no simulator or PyTorch required)."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
PKG_ROOT = SRC_ROOT / "omniloco"


def _iter_python_files(directory: Path):
    return sorted(
        p for p in directory.rglob("*.py") if "__pycache__" not in p.parts
    )


def _extract_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports = set()
    base_root = SRC_ROOT if SRC_ROOT in path.parents else ROOT
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                rel = path.relative_to(base_root).with_suffix("")
                parts = list(rel.parts)
                if parts[-1] == "__init__":
                    parts = parts[:-1]
                base = parts[:-node.level] if node.level <= len(parts) else []
                full = ".".join(base + ([node.module] if node.module else []))
                if full:
                    imports.add(full)
            elif node.module:
                imports.add(node.module)
    return imports


def _module_exists(mod: str) -> bool:
    rel = Path(*mod.split("."))
    return (SRC_ROOT / rel).with_suffix(".py").is_file() or (
        SRC_ROOT / rel / "__init__.py"
    ).is_file()


class ArchitectureBoundaryTest(unittest.TestCase):
    def test_all_omniloco_and_test_imports_resolve(self):
        legacy_prefixes = ("legged_gym", "sim2sim", "training", "wheelleg")
        for folder in (PKG_ROOT, ROOT / "tests"):
            for path in _iter_python_files(folder):
                for imp in _extract_imports(path):
                    top = imp.split(".", 1)[0]
                    self.assertNotIn(
                        top,
                        legacy_prefixes,
                        f"Legacy import '{imp}' found in {path.relative_to(ROOT)}",
                    )
                    if top == "omniloco":
                        self.assertTrue(
                            _module_exists(imp),
                            f"Unresolved internal import '{imp}' in {path.relative_to(ROOT)}",
                        )

    def test_core_is_simulator_agnostic(self):
        for path in _iter_python_files(PKG_ROOT / "core"):
            for imp in _extract_imports(path):
                top = imp.split(".", 1)[0]
                self.assertNotIn(
                    top,
                    ("isaacgym", "mujoco"),
                    f"Simulator dependency '{imp}' leaked into core: {path.relative_to(ROOT)}",
                )

    def test_backends_are_isolated_from_each_other(self):
        for path in _iter_python_files(PKG_ROOT / "backends" / "mujoco"):
            for imp in _extract_imports(path):
                self.assertNotEqual(
                    imp.split(".", 1)[0],
                    "isaacgym",
                    f"Isaac Gym imported in MuJoCo backend: {path.relative_to(ROOT)}",
                )
                self.assertFalse(
                    imp.startswith("omniloco.backends.isaacgym"),
                    f"Cross-backend import '{imp}' in {path.relative_to(ROOT)}",
                )
        for path in _iter_python_files(PKG_ROOT / "backends" / "isaacgym"):
            for imp in _extract_imports(path):
                self.assertNotEqual(
                    imp.split(".", 1)[0],
                    "mujoco",
                    f"MuJoCo imported in Isaac Gym backend: {path.relative_to(ROOT)}",
                )
                self.assertFalse(
                    imp.startswith("omniloco.backends.mujoco"),
                    f"Cross-backend import '{imp}' in {path.relative_to(ROOT)}",
                )


if __name__ == "__main__":
    unittest.main()
