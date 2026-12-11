"""Eternal law: strict inverted L2 dependency DAG across bayesian_neural/*."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = REPO_ROOT / "bayesian_neural"
SUBPACKAGES = frozenset({"pricing", "core", "market", "engine", "cli"})


def _module_parts_for_file(rel_path: str) -> tuple[str, ...]:
    path = Path(rel_path)
    parts = list(path.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return tuple(parts)


def _resolve_imported_modules(rel_path: str, tree: ast.AST) -> set[str]:
    """Resolve all static Import and ImportFrom (including relative imports) to dotted names."""
    mod_parts = _module_parts_for_file(rel_path)
    pkg_parts = mod_parts if rel_path.endswith("/__init__.py") else mod_parts[:-1]
    imported: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module is None:
                    continue
                imported.add(node.module)
                for alias in node.names:
                    imported.add(f"{node.module}.{alias.name}")
            else:
                up = node.level - 1
                if up > len(pkg_parts):
                    raise AssertionError(
                        f"{rel_path}:{node.lineno}: relative import escapes package"
                    )
                anchor = pkg_parts[: len(pkg_parts) - up]
                if node.module is not None:
                    base = (*anchor, *node.module.split("."))
                    imported.add(".".join(base))
                    for alias in node.names:
                        imported.add(".".join((*base, alias.name)))
                else:
                    if anchor:
                        imported.add(".".join(anchor))
                    for alias in node.names:
                        imported.add(".".join((*anchor, alias.name)))
    return imported


def _imported_subpackages(modules: set[str]) -> set[str]:
    found: set[str] = set()
    for mod in modules:
        parts = mod.split(".")
        if parts[0] != "bayesian_neural":
            continue
        if len(parts) == 1:
            found.add("__root__")
        elif parts[1] in SUBPACKAGES:
            found.add(parts[1])
    return found


def _imports_torch(modules: set[str]) -> bool:
    return any(mod == "torch" or mod.startswith("torch.") for mod in modules)


def test_inverted_l2_dependency_dag() -> None:
    """Enforce strict DAG: pricing | core -> market -> engine -> cli (sole root)."""
    py_files = sorted(PACKAGE_ROOT.rglob("*.py"))
    assert len(py_files) >= 15

    violations: list[str] = []
    for path in py_files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        modules = _resolve_imported_modules(rel, tree)
        subpkgs = _imported_subpackages(modules)
        parts = path.relative_to(PACKAGE_ROOT).parts

        if len(parts) == 1:
            # Top-level __init__.py / __main__.py.
            if parts[0] == "__init__.py" and "cli" in subpkgs:
                violations.append(f"{rel}: package __init__ must not import cli")
            if parts[0] == "__main__.py":
                disallowed = subpkgs - {"cli"}
                if disallowed:
                    violations.append(
                        f"{rel}: __main__.py may only import cli, got {sorted(disallowed)}"
                    )
            continue

        layer = parts[0]
        assert layer in SUBPACKAGES, f"unexpected subpackage {layer} in {rel}"

        if layer == "pricing":
            if _imports_torch(modules):
                violations.append(f"{rel}: pricing must not import torch")
            bad = subpkgs - {"pricing"}
            if bad:
                violations.append(f"{rel}: pricing must not import {sorted(bad)}")
        elif layer == "core":
            bad = subpkgs - {"core"}
            if bad:
                violations.append(f"{rel}: core must not import {sorted(bad)}")
            if parts[1] == "config.py" and _imports_torch(modules):
                violations.append(f"{rel}: core.config must not import torch")
        elif layer == "market":
            bad = subpkgs - {"market", "core"}
            if bad:
                violations.append(f"{rel}: market may only import core, found {sorted(bad)}")
        elif layer == "engine":
            bad = subpkgs - {"engine", "core", "market", "pricing"}
            if bad:
                violations.append(
                    f"{rel}: engine may only import core/market/pricing, found {sorted(bad)}"
                )
        elif layer == "cli":
            # Composition root: allowed to import core, market, engine, pricing.
            bad = subpkgs - SUBPACKAGES
            if bad:
                violations.append(f"{rel}: cli imported unexpected {sorted(bad)}")

    assert not violations, "Architecture DAG violations:\n" + "\n".join(violations)


@pytest.mark.parametrize(
    ("rel_path", "code", "expected_subpkgs", "expected_torch"),
    [
        (
            "bayesian_neural/pricing/fair_value.py",
            "from ..core import RunConfig\nimport torch\n",
            {"core"},
            True,
        ),
        (
            "bayesian_neural/core/model.py",
            "from ..engine import train_model\n",
            {"engine"},
            False,
        ),
        (
            "bayesian_neural/market/data.py",
            "from ..pricing import fair_value\n",
            {"pricing"},
            False,
        ),
        (
            "bayesian_neural/engine/training.py",
            "from ..cli import main\n",
            {"cli"},
            False,
        ),
    ],
)
def test_architecture_import_resolver_catches_relative_violations(
    rel_path: str,
    code: str,
    expected_subpkgs: set[str],
    expected_torch: bool,
) -> None:
    """Self-test proving relative sibling imports and torch imports are detected."""
    modules = _resolve_imported_modules(rel_path, ast.parse(code))
    assert expected_subpkgs.issubset(_imported_subpackages(modules))
    assert _imports_torch(modules) is expected_torch
