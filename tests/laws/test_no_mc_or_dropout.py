"""Eternal law: zero Monte Carlo sampling and zero Dropout in bayesian_neural."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from bayesian_neural.core import BayesianReturnModel

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = REPO_ROOT / "bayesian_neural"

_FORBIDDEN_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "AlphaDropout",
        "Dropout",
        "Dropout1d",
        "Dropout2d",
        "FeatureAlphaDropout",
        "MultivariateNormal",
        "bernoulli",
        "bernoulli_",
        "dropout",
        "dropout1d",
        "dropout2d",
        "randn",
        "randn_like",
        "rsample",
    }
)
_FORBIDDEN_CALL_ATTRS: frozenset[str] = frozenset({"normal", "sample"})


class _McDropoutVisitor(ast.NodeVisitor):
    """AST visitor rejecting Dropout, MC sampling, and unapproved normal_ draws."""

    def __init__(self, rel_path: str) -> None:
        self.rel_path = rel_path
        self.violations: list[str] = []
        self._class_stack: list[str] = []
        self._func_stack: list[str] = []

    def _in_weight_init(self) -> bool:
        return (
            self.rel_path == "bayesian_neural/core/model.py"
            and self._class_stack == ["BayesianLinear"]
            and self._func_stack == ["reset_parameters"]
        )

    @staticmethod
    def _dotted_name(node: ast.AST) -> str | None:
        parts: list[str] = []
        cur = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            return ".".join(reversed(parts))
        return None

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node.name)
        self.generic_visit(node)
        self._class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._func_stack.append(node.name)
        self.generic_visit(node)
        self._func_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._func_stack.append(node.name)
        self.generic_visit(node)
        self._func_stack.pop()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name == "torch.distributions" or alias.name.startswith("torch.distributions."):
                self.violations.append(
                    f"{self.rel_path}:{node.lineno}: forbidden import {alias.name}"
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        if module == "torch.distributions" or module.startswith("torch.distributions."):
            self.violations.append(f"{self.rel_path}:{node.lineno}: forbidden import from {module}")
        for alias in node.names:
            if alias.name in _FORBIDDEN_IDENTIFIERS or alias.name in {"normal", "normal_"}:
                self.violations.append(
                    f"{self.rel_path}:{node.lineno}: forbidden imported symbol {alias.name}"
                )
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in _FORBIDDEN_IDENTIFIERS or node.id == "normal_":
            self.violations.append(f"{self.rel_path}:{node.lineno}: forbidden identifier {node.id}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in _FORBIDDEN_IDENTIFIERS:
            self.violations.append(
                f"{self.rel_path}:{node.lineno}: forbidden attribute .{node.attr}"
            )
        elif node.attr == "normal_":
            dotted = self._dotted_name(node)
            if not (self._in_weight_init() and dotted == "nn.init.normal_"):
                self.violations.append(
                    f"{self.rel_path}:{node.lineno}: forbidden attribute .normal_"
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Attribute) and node.func.attr in _FORBIDDEN_CALL_ATTRS:
            self.violations.append(
                f"{self.rel_path}:{node.lineno}: forbidden call .{node.func.attr}()"
            )
        elif isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALL_ATTRS:
            self.violations.append(
                f"{self.rel_path}:{node.lineno}: forbidden call {node.func.id}()"
            )
        self.generic_visit(node)


def _scan_source(source: str, rel_path: str) -> list[str]:
    tree = ast.parse(source, filename=rel_path)
    visitor = _McDropoutVisitor(rel_path)
    visitor.visit(tree)
    return visitor.violations


def test_package_has_zero_mc_or_dropout_ast_references() -> None:
    """Every .py module in bayesian_neural/ must contain zero Dropout or MC sampling."""
    py_files = sorted(PACKAGE_ROOT.rglob("*.py"))
    assert len(py_files) >= 15
    all_violations: list[str] = []
    for path in py_files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        source = path.read_text(encoding="utf-8")
        all_violations.extend(_scan_source(source, rel))
    assert not all_violations, "Forbidden MC/Dropout usage:\n" + "\n".join(all_violations)


@pytest.mark.parametrize(
    "bad_code",
    [
        "import torch\nx = torch.randn(4, 4)\n",
        "import torch\ny = torch.randn_like(x)\n",
        "import torch.nn as nn\nlayer = nn.Dropout(0.1)\n",
        "import torch.nn as nn\nlayer = nn.Dropout1d(0.1)\n",
        "import torch.nn as nn\nlayer = nn.Dropout2d(0.1)\n",
        "import torch.nn.functional as F\ny = F.dropout(x)\n",
        "z = torch.bernoulli(p)\n",
        "z = dist.rsample()\n",
        "z = dist.sample((10,))\n",
        "x.normal_(0.0, 1.0)\n",
        "import numpy as np\nz = np.random.normal(0.0, 1.0, size=10)\n",
        "z = rng.normal(0.0, 1.0, size=10)\n",
        "from torch.distributions import Normal\n",
    ],
)
def test_mc_dropout_ast_detector_catches_violations(bad_code: str) -> None:
    """Self-test ensuring the AST detector is not vacuous."""
    violations = _scan_source(bad_code, "bayesian_neural/synthetic.py")
    assert violations


def test_forward_passes_are_bitwise_deterministic_in_train_and_eval() -> None:
    """Sampling-free analytical forward pass must be identical across repeated calls."""
    torch.manual_seed(0)
    model = BayesianReturnModel(
        window_size=5,
        num_features=6,
        num_static_features=3,
        hidden_sizes=(16, 8),
    )
    win = torch.linspace(-1.0, 1.0, 4 * 5 * 6).reshape(4, 5, 6)
    static = torch.linspace(-0.5, 0.5, 4 * 3).reshape(4, 3)

    for train_mode in (True, False):
        model.train(train_mode)
        with torch.no_grad():
            out_a = model(win, static)
            out_b = model(win, static)
        assert torch.equal(out_a.mean, out_b.mean)
        assert torch.equal(out_a.aleatoric_variance, out_b.aleatoric_variance)
        assert torch.equal(out_a.epistemic_variance, out_b.epistemic_variance)
        assert torch.equal(out_a.total_variance, out_b.total_variance)
