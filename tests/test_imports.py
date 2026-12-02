"""Checagem de imports (C1-C3) dentro da suite de testes."""
import sys

from src.io_utils import resolve_path

sys.path.insert(0, str(resolve_path("tools")))
from check_imports import violations  # noqa: E402


def test_no_forbidden_imports():
    assert violations() == []
