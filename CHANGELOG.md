# Changelog

All notable changes to open-decisions are recorded here.

## Unreleased

### Added

- **Privacy check.** `scripts/privacy_check.py` (standard library only) scans the files that would be committed for personal home-directory paths, email addresses, private keys and API tokens (OpenAI, Anthropic, GitHub, Hugging Face, AWS, Google, Slack), and prints findings with the matched text masked. It runs with every `pytest` run, so CI fails if anything slips in.

### Changed

- The README opening names the main uses (LLM text classification, LLM-as-a-judge, tool selection, model routing, content moderation) in both languages.

## 0.1.2 (2026-12-15)

### Added

- **`opendecisions verify`**, an offline self-check of the installation. It checks Python, the core package, the local backend (on a tiny model built in memory, including that shared-prefix scores match per-question scores) and the HTTP server (in-process, no port), and reports optional parts and API-key variables without printing their values. Each line is `PASS`, `FAIL`, `SKIP` or `INFO`; the last line is `RESULT: PASS` or `RESULT: FAIL` with exit code 0 or 1. `--model` also loads a real model, which downloads weights.
- **Agent installation guide.** A copy-paste prompt at the top of both READMEs, `AGENTS.md`, and step-by-step instructions in `docs/AGENT_START.md`: ask the user and confirm a plan first, install into a virtual environment, verify, then report where it is installed, how to start it and what to try first.

### Changed

- **README split by language.** `README.md` is now the complete English README (also shown on PyPI) and `README.zh-CN.md` the complete Chinese one, with the same content and a language switch at the top of each. Previously one file held the full Chinese text and a shorter English summary.

## 0.1.1 (2026-12-14)

### Fixed

- **Usage of contextual calibration.** The extra content-free call is now fully counted: remote calls, output tokens and reused prefix tokens. Before, only its input tokens were added, so costs were under-reported with `contextual: true` on the OpenAI-compatible backend.
- **`prefix_cache_hit` describes the request's own input.** In cascades and ensembles it is set when any stage hits the cache for the input. The content-free prior of contextual calibration is the same text on every request and stays cached: its reused tokens are counted, but it no longer marks new inputs as cache hits.
- **Missing labels in top-k are flagged.** When a label is not among the provider's `top_logprobs`, the OpenAI-compatible backend still gives it a floor score, now with `estimated: true` (the method stays `logprob`).
- **Provenance survives merging.** Ensembles and contextual calibration mark an answer `estimated` if any contributing score was, and report the most indirect method used (`sampling`, then `verbalized`, then `logprob`) instead of always `sampling`.
- **`opendecisions calibrate`** splits training and validation by distinct `input`, so questions about one input never land on both sides; held-out scores were optimistic before. It also rejects a `--holdout` outside `[0, 1)` and orchestrator configs, refuses to write over its data or config file, and leaves an existing calibration file untouched when no question type has two training rows.
- **Ensemble weights** must be nonnegative with a positive finite sum. Zero-weight stages are skipped without running inference, and weights are normalized before use so tiny weights no longer underflow.
- **Question keys** with a trailing newline are rejected.

## 0.1.0 (2026-12-10)

First public release.

- Decisions-style API for yes/no (`noul`), multiple-choice (`choice`) and rating (`score`) questions over one shared input, returning calibrated probabilities.
- Local Hugging Face backend with shared-prefix KV reuse; float32 by default on CPU, `--dtype` to change it.
- Calibration: temperature scaling, Platt scaling, contextual calibration, and the `opendecisions calibrate` command.
- Optional OpenAI-compatible and Claude backends, cascade and ensemble orchestration, HTTP server, Python client and CLI.
- Benchmark and accuracy scripts with results for Qwen2.5-0.5B-Instruct on CPU.
