# Agent guide

open-decisions is a self-hosted Decisions API: it scores many yes/no, multiple-choice and rating questions about one input and returns calibrated probabilities instead of generated text.

## Installing it for a user

Follow [docs/AGENT_START.md](docs/AGENT_START.md):

1. Ask the user what they need (Python library, HTTP service or development), where to install and whether model downloads are OK, then confirm a plan before installing anything.
2. Install into a virtual environment, never into the system Python or a shared base environment unless the user says so. Change no user configuration or global rules.
3. Run `opendecisions verify` (offline; the last line must be `RESULT: PASS`). Run `opendecisions verify --model <model>` only if the user agreed to download weights.
4. Report where it is installed, how to start it and the first thing to try.

## Working on the code

- Set up with `pip install -e ".[dev]"`. Run `pytest -q` (offline, a few seconds) and `opendecisions verify` before pushing.
- Code lives in `src/opendecisions/`: `schema.py` (request and response), `prompts.py` and `aggregate.py` (questions to prompts, scores to answers), `backends/` (`local.py`, `openai_compat.py`, `anthropic_backend.py`), `calibration.py`, `service.py`, `orchestrator.py`, `server.py`, `client.py`, `cli.py` and `verify.py`. Benchmarks are in `benchmarks/`, examples in `examples/`.
- When behaviour changes, update both `README.md` (English) and `README.zh-CN.md` (Chinese) so they stay in sync, and add an entry to `CHANGELOG.md`.
- Never commit personal paths, email addresses, API keys or downloaded model weights. `python scripts/privacy_check.py` scans what would be committed; it also runs inside `pytest`.
- Report only results you measured. Mark estimates as estimates, as the code does with `estimated`.
- Releases: set the same version in `pyproject.toml` and `src/opendecisions/__init__.py`, then publish a GitHub Release named `vX.Y.Z`; `.github/workflows/publish.yml` uploads it to PyPI.
