"""Stdlib-only smoke tests for the generated backend.

Run this before dependency installation to verify the project files are present,
parseable, and free of placeholder implementation markers.
"""

from __future__ import annotations

import ast
import compileall
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
PLACEHOLDER_MARKERS = ("TODO", "implement this later", "NotImplemented")
EXCLUDED_DIR_PREFIXES = (".venv", ".venv.broken", "__pycache__")


def iter_source_files() -> list[Path]:
    """Return project Python files while excluding virtual environments and caches."""
    files: list[Path] = []
    for path in PROJECT_ROOT.rglob("*.py"):
        relative_parts = path.relative_to(PROJECT_ROOT).parts
        if any(part.startswith(EXCLUDED_DIR_PREFIXES) for part in relative_parts):
            continue
        files.append(path)
    return files


def assert_required_files() -> None:
    """Verify the generated project contains the expected core files."""
    required_files = [
        "main.py",
        "config.py",
        "requirements.txt",
        ".env.example",
        "exchange/client.py",
        "exchange/data_feed.py",
        "features/engineer.py",
        "models/ml_classifier.py",
        "models/rl_agent.py",
        "models/sentiment.py",
        "models/regime_detector.py",
        "strategy/scalper.py",
        "risk/manager.py",
        "backtesting/engine.py",
        "training/train_ml.py",
        "training/train_rl.py",
        "training/scheduler.py",
        "storage/database.py",
        "api/server.py",
        "utils/logger.py",
        "utils/alerts.py",
    ]
    missing = [path for path in required_files if not (PROJECT_ROOT / path).exists()]
    if missing:
        raise AssertionError(f"Missing required files: {missing}")


def assert_python_files_compile() -> None:
    """Compile all Python files in the package."""
    ok = compileall.compile_dir(PROJECT_ROOT, quiet=1)
    if not ok:
        raise AssertionError("At least one Python file failed to compile.")


def assert_function_docstrings() -> None:
    """Verify every function and async function has a docstring."""
    missing: list[str] = []
    for path in iter_source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(node) is None:
                rel = path.relative_to(PROJECT_ROOT)
                missing.append(f"{rel}:{node.lineno}:{node.name}")
    if missing:
        raise AssertionError("Functions missing docstrings:\n" + "\n".join(missing))


def assert_no_placeholder_markers() -> None:
    """Verify source files do not contain placeholder implementation markers."""
    matches: list[str] = []
    for path in iter_source_files():
        text = path.read_text(encoding="utf-8")
        for marker in PLACEHOLDER_MARKERS:
            if marker in text and path.name != "smoke_test.py":
                rel = path.relative_to(PROJECT_ROOT)
                matches.append(f"{rel}: contains {marker!r}")
    if matches:
        raise AssertionError("Placeholder markers found:\n" + "\n".join(matches))


def main() -> None:
    """Run all smoke checks."""
    checks = [
        assert_required_files,
        assert_python_files_compile,
        assert_function_docstrings,
        assert_no_placeholder_markers,
    ]
    for check in checks:
        check()
        print(f"PASS {check.__name__}")
    print("Smoke tests passed.")


if __name__ == "__main__":
    main()
