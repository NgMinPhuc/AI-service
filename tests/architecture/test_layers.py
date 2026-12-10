"""Enforce Clean Architecture dependency direction: api -> application -> domain <- infrastructure.

Parses imports with `ast` (no extra dependency). `main.py` is the composition root.
"""

import ast
import sys
from pathlib import Path

import pytest

PKG = "ai_service"
ROOT = Path(__file__).resolve().parents[2] / "src" / PKG

# layer -> internal layers it must NOT import
FORBIDDEN = {
    "domain": {"application", "infrastructure", "api"},
    "application": {"infrastructure", "api"},
    "infrastructure": {"api"},
    "api": {"infrastructure"},
}
STDLIB = set(sys.stdlib_module_names)


def imported_modules(source: str) -> list[str]:
    modules: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.append(node.module)
    return modules


def violations(layer: str, source: str) -> list[str]:
    found: list[str] = []
    for module in imported_modules(source):
        parts = module.split(".")
        if parts[0] == PKG:
            if len(parts) > 1 and parts[1] in FORBIDDEN[layer]:
                found.append(module)
        elif layer == "domain" and parts[0] not in STDLIB:
            found.append(module)  # domain stays framework-free: standard library only
    return found


def layer_files():
    for layer in FORBIDDEN:
        for path in sorted((ROOT / layer).rglob("*.py")):
            yield pytest.param(layer, path, id=str(path.relative_to(ROOT)))


@pytest.mark.parametrize(("layer", "path"), list(layer_files()))
def test_layer_respects_dependency_rule(layer, path):
    assert violations(layer, path.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(
    ("layer", "source", "expected"),
    [
        ("domain", "import numpy", ["numpy"]),
        ("domain", "from ai_service.application.x import Y", ["ai_service.application.x"]),
        (
            "application",
            "from ai_service.infrastructure.llm import Z",
            ["ai_service.infrastructure.llm"],
        ),
        ("api", "import ai_service.infrastructure.auth", ["ai_service.infrastructure.auth"]),
        ("infrastructure", "from ai_service.api.grpc import S", ["ai_service.api.grpc"]),
        ("application", "from ai_service.domain.errors import DomainError", []),
        ("domain", "from dataclasses import dataclass", []),
    ],
)
def test_checker_detects_violations(layer, source, expected):
    assert violations(layer, source) == expected
