#!/usr/bin/env python3
"""Scan the files that would be committed for personal paths, email addresses and secrets.

    python scripts/privacy_check.py            # scan this repository
    python scripts/privacy_check.py PATH       # scan another folder

Inside a git checkout it scans tracked files plus untracked files that are not
ignored, which is what ``git add -A`` would commit. Outside git it walks the folder
and skips virtual environments, caches and build output. It also runs as part of
``pytest`` (``tests/test_privacy.py``).

Findings are printed as ``path:line: kind: snippet`` with the matched text masked, so
the report itself never repeats a secret. Exit code 0 means nothing was found.
A line that must keep a match on purpose can carry the marker ``privacy-check: ignore``.

Standard library only.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("personal path", re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")),
    ("personal path", re.compile(r"\b[A-Za-z]:\\Users\\[^\\\s\"']+\\")),
    ("email address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")),
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("OpenAI / Anthropic key", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}")),
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("AWS access key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}")),
    ("Slack token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}")),
]

# Addresses that are fine to publish: documentation placeholders.
ALLOWED_EMAIL_DOMAINS = ("example.com", "example.org", "example.net")
IGNORE_MARKER = "privacy-check: ignore"
SKIP_DIRS = {".git", ".venv", "venv", "env", "build", "dist", "__pycache__", ".pytest_cache",
             ".mypy_cache", ".ruff_cache", "node_modules", ".tox"}
MAX_BYTES = 2_000_000


def files_to_scan(root: Path) -> list[Path]:
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                             capture_output=True, check=True)
        names = [n for n in out.stdout.decode("utf-8", "surrogateescape").split("\0") if n]
        return sorted(root / n for n in names if (root / n).is_file())
    except (OSError, subprocess.CalledProcessError):
        pass
    found = []
    for p in root.rglob("*"):
        rel = p.relative_to(root).parts
        if p.is_file() and not any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel):
            found.append(p)
    return sorted(found)


def _mask(text: str) -> str:
    return text if len(text) <= 8 else text[:4] + "…" + text[-2:]


def scan_text(text: str) -> list[tuple[int, str, str]]:
    """Return (line number, kind, masked match) for every finding in ``text``."""
    findings = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if IGNORE_MARKER in line:
            continue
        for kind, pattern in PATTERNS:
            for m in pattern.finditer(line):
                if kind == "email address" and m.group().lower().endswith(ALLOWED_EMAIL_DOMAINS):
                    continue
                findings.append((lineno, kind, _mask(m.group())))
    return findings


def scan(root: Path) -> tuple[int, list[str]]:
    """Scan ``root``; return the number of text files scanned and one report line per finding."""
    scanned, report = 0, []
    for path in files_to_scan(root):
        try:
            if path.stat().st_size > MAX_BYTES:
                continue
            data = path.read_bytes()
        except OSError:
            continue
        if b"\0" in data[:4096]:
            continue  # binary
        scanned += 1
        rel = path.relative_to(root).as_posix()
        for lineno, kind, snippet in scan_text(data.decode("utf-8", "replace")):
            report.append(f"{rel}:{lineno}: {kind}: {snippet}")
    return scanned, report


def main(argv: list[str]) -> int:
    root = Path(argv[1] if len(argv) > 1 else Path(__file__).resolve().parents[1]).resolve()
    scanned, report = scan(root)
    for line in report:
        print(line)
    if report:
        print(f"privacy check: FAIL, {len(report)} finding(s) in {scanned} files. Remove them, or mark a line "
              f"that must stay with '{IGNORE_MARKER}'.")
        return 1
    print(f"privacy check: PASS, {scanned} files scanned, nothing found")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
