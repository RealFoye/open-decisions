# Installing open-decisions: a guide for agents

You were probably given this repository's link and asked to install it. Follow the steps in order. Each step says how to tell that it worked and what to do if it did not.

Commands are for macOS and Linux shells; Windows differences are noted, but Windows has not been tested. Tested: macOS on Apple Silicon and Linux (CI), Python 3.10 and 3.12.

## 0. Ask first, then propose a plan

Before installing anything, ask the user (skip what they already told you):

1. **What for?** (a) calling it from Python code, (b) running it as an HTTP service that other programs call, or (c) working on the code itself.
2. **Machine:** operating system, and whether there is an NVIDIA GPU or Apple Silicon. CPU-only works.
3. **Where to install:** a new virtual environment is recommended; in which folder? Do not install into the system Python or a shared base environment (such as conda `base`) unless the user says so.
4. **Model download:** the local backend downloads model weights from Hugging Face on first use, into `~/.cache/huggingface`. `Qwen/Qwen2.5-0.5B-Instruct` is about 1 GB, `Qwen/Qwen2.5-1.5B-Instruct` about 3 GB. Is that OK, and which model?
5. **Optional remote backends:** only if the user asks for them. The OpenAI-compatible backend needs `OPENAI_API_KEY` (or a self-hosted endpoint in `OPENAI_BASE_URL`); the Claude backend needs `ANTHROPIC_API_KEY`. Never ask the user to paste a key into the chat: they set the variable themselves.
6. **What needs approval:** which actions they want you to ask about first, for example downloads or installing system packages.

Then propose a short plan (environment folder, install command, whether a model is downloaded, which checks you will run) and wait for the user to confirm.

Installing changes no user configuration: it does not edit shell profiles, global pip or conda settings, or agent rules. Keep it that way. If something would need such a change, ask first, and never overwrite the user's existing global rules.

## 1. Check Python

```bash
python3 --version
```

- **Success:** Python 3.10, 3.11 or 3.12.
- **Failure** (older or not found): ask the user before installing a newer Python (python.org installer, `brew install python@3.12`, or their package manager). Newer Pythons than 3.12 may lack PyTorch builds on some platforms; if step 3 cannot find `torch`, use 3.12.

## 2. Create and activate a virtual environment

```bash
python3 -m venv ~/open-decisions/.venv          # use the folder the user chose
source ~/open-decisions/.venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install -U pip
```

- **Success:** `python -c "import sys; print(sys.prefix)"` prints the environment folder.
- **Failure:** `ensurepip is not available` (Debian / Ubuntu) means the system lacks `python3-venv`; ask the user before running `sudo apt install python3-venv`.

Keep this environment active for every later step, or call its `python` and `opendecisions` by full path.

## 3. Install

Pick the line that matches the answer to question 1:

```bash
pip install -U "open-decisions[local]"          # (a) Python library with the local backend
pip install -U "open-decisions[local,server]"   # (b) HTTP service (the most common choice)
```

For (c), working on the code:

```bash
git clone https://github.com/RealFoye/open-decisions.git && cd open-decisions
pip install -e ".[dev]"
```

Add `anthropic` to the extras only if the user wants the Claude backend, for example `"open-decisions[local,server,anthropic]"`. The OpenAI-compatible backend needs no extra package. On Linux without an NVIDIA GPU, install the smaller CPU build of PyTorch first: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

- **Success:** `opendecisions --help` lists `serve`, `calibrate` and `verify`. (`verify` arrived in 0.1.2; if it is missing, an older version is installed: rerun the command with `-U`.)
- **`No matching distribution found for torch`:** unsupported Python version, go back to step 1.
- **Network errors or timeouts:** retry. If the user's network needs a mirror or proxy, ask for it instead of guessing.
- **`opendecisions: command not found`:** the environment from step 2 is not active.

## 4. Self-check (offline)

```bash
opendecisions verify
```

It takes a few seconds and downloads nothing: the local-backend check uses a tiny random model built in memory, and the HTTP check runs in-process without opening a port. Every line starts with `PASS`, `FAIL`, `SKIP` or `INFO`. The last line is `RESULT: PASS` or `RESULT: FAIL`, and the exit code is 0 or 1.

- **Success:** `RESULT: PASS`, and the parts installed in step 3 show `PASS`, not `SKIP` (for (b): `local backend` and `http server`).
- **`SKIP` on a part the user needs:** the line gives the install command; run it and verify again.
- **`FAIL`:** the line says what broke. Rerun the step 3 command. If it still fails, report the exact line to the user and suggest opening an issue at https://github.com/RealFoye/open-decisions/issues; do not edit the installed package.
- **`ModuleNotFoundError` before any line is printed:** the core install is broken; rerun step 3.

## 5. Check with a real model (downloads weights; only if the user agreed in step 0)

```bash
opendecisions verify --model Qwen/Qwen2.5-0.5B-Instruct
```

- **Success:** a `PASS  model ...` line and `RESULT: PASS`. The first run downloads about 1 GB, and loading can take a few minutes on a CPU. This checks that the model loads and answers; it is not a quality test.
- **Failure:** a `FAIL  model ...` line with the error. Common causes: no network or Hugging Face unreachable (ask the user whether to use a mirror, for example via `HF_ENDPOINT`), a mistyped model name, or not enough disk space.

## 6. Try it (for (b), the HTTP service)

Start the server in a separate terminal or as a background process:

```bash
opendecisions serve --model Qwen/Qwen2.5-0.5B-Instruct --port 8000
```

Wait for the line `Uvicorn running on http://127.0.0.1:8000` (the model loads first), then:

```bash
curl -s localhost:8000/v1beta/decisions -H 'content-type: application/json' \
  -d '{"input": "The lamp arrived cracked. I want my money back.", "questions": {"wants_refund": {"type": "noul", "instructions": "The customer asks for a refund."}}}'
```

- **Success:** JSON with `answers.wants_refund.noul` (a probability) and `usage`.
- **`Connection refused`:** the server is still loading, or uses another port.
- **`address already in use`:** pick another `--port`.

Stop the server afterwards unless the user wants it to keep running.

## 7. Report to the user

Tell the user, in their language and in a few lines:

1. **Where it is installed:** the environment folder and the version (`pip show open-decisions` shows it), plus the model cache (`~/.cache/huggingface`) if weights were downloaded.
2. **How to use it:** how to activate the environment, then `opendecisions serve --model <model>` for the service, or `from opendecisions import DecisionsClient` (talks to the service) or `DecisionService` (in-process) for Python.
3. **First thing to try:** the `curl` request from step 6, or the in-process example at https://github.com/RealFoye/open-decisions/blob/main/examples/quickstart.py.
4. **Check results:** the `RESULT:` line from step 4 (and step 5 if it ran), and anything skipped on purpose, such as the OpenAI / Claude backends not being configured.

## Uninstall

Delete the virtual environment folder. Downloaded models are in `~/.cache/huggingface/hub` (folders named `models--<org>--<model>`); delete them to free disk space. The installation changes nothing else.
