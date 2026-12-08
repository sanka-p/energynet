"""Ensure the section sign character (U+00A7) never appears anywhere in the new library."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_TARGETS = ("src", "tests", "nbs", "DOCS", "oracle", "pyproject.toml")
SKIP_DIRS = {".cache", ".venv", "__marimo__", "__pycache__", ".pytest_cache", ".git"}
BINARY_SUFFIXES = {".png", ".jpg", ".jpeg", ".pdf", ".npz", ".npy", ".pyc", ".whl", ".zip"}


def test_no_section_sign_anywhere() -> None:
    forbidden = chr(0xA7)
    offenders: list[str] = []

    for rel in SCAN_TARGETS:
        target = ROOT / rel
        if not target.exists():
            continue
        paths = [target] if target.is_file() else sorted(target.rglob("*"))
        for p in paths:
            if p.is_dir():
                continue
            if any(part in SKIP_DIRS for part in p.parts):
                continue
            if p.suffix.lower() in BINARY_SUFFIXES:
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                if forbidden in line:
                    offenders.append(f"{p.relative_to(ROOT)}:{lineno}")

    assert not offenders, "Forbidden U+00A7 character found at:\n" + "\n".join(offenders)
