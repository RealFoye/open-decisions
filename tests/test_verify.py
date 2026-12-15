import pytest

from opendecisions import verify
from opendecisions.cli import main


def _last_line(out: str) -> str:
    return out.strip().splitlines()[-1]


def test_verify_passes_offline(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["verify"])
    out = capsys.readouterr().out
    assert exit_info.value.code == 0
    assert _last_line(out) == "RESULT: PASS"
    for name in ("python", "core", "local backend", "http server"):
        assert f"PASS  {name}:" in out
    assert "SKIP  real model" in out  # nothing downloaded without --model


def test_verify_reports_a_broken_part(monkeypatch, capsys):
    def broken():
        raise RuntimeError("boom")

    monkeypatch.setattr(verify, "_local", broken)
    assert verify.run() is False
    out = capsys.readouterr().out
    assert "FAIL  local backend: RuntimeError: boom" in out
    assert "SKIP  http server: installed, but this check needs a working local backend" in out
    assert _last_line(out) == "RESULT: FAIL (1 failed)"


def test_verify_exit_code_on_failure(monkeypatch, capsys):
    monkeypatch.setattr(verify, "_core", lambda: (_ for _ in ()).throw(ImportError("no numpy")))
    with pytest.raises(SystemExit) as exit_info:
        main(["verify"])
    assert exit_info.value.code == 1
    assert "SKIP  local backend: installed, but the core check failed" in capsys.readouterr().out


def test_missing_optional_parts_are_skipped_with_install_hint(monkeypatch, capsys):
    installed = verify._installed
    monkeypatch.setattr(verify, "_installed",
                        lambda *mods: False if mods[0] in ("torch", "fastapi", "anthropic") else installed(*mods))
    assert verify.run() is True
    out = capsys.readouterr().out
    assert 'SKIP  local backend: torch / transformers not installed: pip install -U "open-decisions[local]"' in out
    assert 'SKIP  http server: fastapi / uvicorn not installed: pip install -U "open-decisions[server]"' in out
    assert _last_line(out) == "RESULT: PASS"


def test_model_check_fails_without_local_backend(monkeypatch, capsys):
    monkeypatch.setattr(verify, "_installed", lambda *mods: False)
    assert verify.run(model="any/model") is False
    assert "FAIL  model any/model: the local backend is not working" in capsys.readouterr().out


def test_api_key_values_are_never_printed(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-do-not-print")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(verify, "_local", lambda: "stubbed")
    monkeypatch.setattr(verify, "_server", lambda: "stubbed")
    verify.run()
    out = capsys.readouterr().out
    assert "sk-test-do-not-print" not in out
    assert "INFO  OPENAI_API_KEY: set" in out and "INFO  ANTHROPIC_API_KEY: not set" in out
