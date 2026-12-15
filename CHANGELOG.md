# Changelog

All notable changes to open-decisions are recorded here.

## Unreleased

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
