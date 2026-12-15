"""The privacy check runs with every test run: nothing personal or secret may be committed."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "privacy_check.py"

if not SCRIPT.exists():  # tests copied out of the repository, e.g. to test an installed wheel
    pytest.skip("scripts/privacy_check.py is not next to the tests", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("privacy_check", SCRIPT)
privacy_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(privacy_check)

# Fake leaks are assembled at runtime so this file never contains one literally.
FAKE = {
    "personal path": "/Us" + "ers/alice/projects/app",
    "email address": "alice.smith" + "@" + "mail.test-domain.io",
    "OpenAI / Anthropic key": "sk-" + "ant-" + "A1b2C3d4" * 5,
    "GitHub token": "gh" + "p_" + "Z9y8X7w6" * 5,
    "Hugging Face token": "h" + "f_" + "Qw3rTy" * 6,
    "private key": "-----BEGIN RSA " + "PRIVATE KEY-----",
    "AWS access key": "AK" + "IA" + "ABCDEFGHIJ234567",
}


def test_repository_contains_no_personal_data_or_secrets():
    scanned, report = privacy_check.scan(ROOT)
    assert scanned > 20
    assert report == [], "privacy check found:\n" + "\n".join(report)


def test_detects_every_kind_and_masks_it_in_the_report(tmp_path):
    (tmp_path / "notes.md").write_text("\n".join(f"{kind}: {value}" for kind, value in FAKE.items()) + "\n")
    scanned, report = privacy_check.scan(tmp_path)
    assert scanned == 1
    found = {line.split(": ")[1] for line in report}
    assert found == set(FAKE)
    text = "\n".join(report)
    for value in FAKE.values():
        if len(value) > 8:
            assert value not in text  # the report never repeats the full secret


def test_placeholders_and_marked_lines_are_allowed(tmp_path):
    (tmp_path / "doc.md").write_text(
        "Write to support" + "@" + "example.com\n"
        "Paths look like /Us" + "ers/<name>/project or ~/project\n"
        "keep this " + "sk-" + "x" * 30 + "  # privacy-check: ignore\n"
    )
    assert privacy_check.scan(tmp_path) == (1, [])


def test_skips_environments_caches_and_binary_files(tmp_path):
    for folder in (".venv", "build", "__pycache__", "pkg.egg-info"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "leak.txt").write_text(FAKE["personal path"])
    (tmp_path / "image.bin").write_bytes(b"\0\1" + FAKE["email address"].encode())
    (tmp_path / "ok.txt").write_text("nothing to see\n")
    assert privacy_check.scan(tmp_path) == (1, [])


def test_command_exit_codes(tmp_path, capsys):
    (tmp_path / "clean.txt").write_text("hello\n")
    assert privacy_check.main(["privacy_check.py", str(tmp_path)]) == 0
    (tmp_path / "leak.txt").write_text(FAKE["GitHub token"] + "\n")
    assert privacy_check.main(["privacy_check.py", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "leak.txt:1: GitHub token:" in out and "privacy check: FAIL, 1 finding(s)" in out
