# open-decisions

English | [简体中文](https://github.com/RealFoye/open-decisions/blob/main/README.zh-CN.md)

**A self-hosted, open-source Decisions API: one request answers hundreds of yes/no, multiple-choice and rating questions about the same input, and returns calibrated probabilities instead of generated text.**

Use it for LLM text classification, LLM-as-a-judge grading, tool selection, model routing and content moderation. It runs a local Hugging Face model, with no API key needed.

```text
            ┌────────── shared prefix (computed once) ──────────┐
  request ─▶ [system + input document / ticket / chat …] ──prefill──▶ KV cache ──┐
                                                                                  │ broadcast, no copy
     q1: asks for a refund?   ─┐                                                  ▼
     q2: which queue?         ─┼─ batched ──▶  P(Yes) / P(A..D) / P(0..4)  ──▶ calibrate ──▶ answers
     …   q1000                ─┘
```

## Install with your agent

Copy this to your coding agent (Claude Code, Codex, Antigravity, …):

```text
Install open-decisions from https://github.com/RealFoye/open-decisions.
First read AGENTS.md and docs/AGENT_START.md in that repository and follow them: ask me what I need and confirm the plan before installing anything.
When done, run `opendecisions verify`, then tell me where it is installed, how to start it and the first thing to try.
```

The agent asks a few questions (what you need it for, where to install, whether it may download a model), installs into a virtual environment and checks the result with `opendecisions verify`. That self-check is offline, downloads nothing and ends with `RESULT: PASS` when everything works. The steps are in [AGENTS.md](https://github.com/RealFoye/open-decisions/blob/main/AGENTS.md) and [docs/AGENT_START.md](https://github.com/RealFoye/open-decisions/blob/main/docs/AGENT_START.md). To install by hand, see Quick start below.

## Why this exists

On 11 November 2026 Google released the closed Gemini Decisions API (model `gemini-decision-1`). Instead of generating text, it scores closed-set questions, up to 1,000 per request, for "small decisions" such as tool selection, policy checks, model routing and content moderation. Agent systems need this everywhere, but the open-source side only has thin "call the API and read logprobs" wrappers: one full call per question, a long input recomputed hundreds of times, and uncalibrated probabilities.

open-decisions turns it into a service you can run yourself:

- **Shared-prefix KV reuse.** The input is prefilled once and every question is scored in batches on the same KV cache; later requests with the same input hit the prefix cache. Results match naive per-question scoring numerically (< 1e-4 in tests; 7e-5 measured on Qwen2.5-0.5B in fp32), and on a CPU 100 questions run 34.6× faster than one call per question.
- **Multi-token options.** When a label spans several tokens (such as `10` or `refund_request`), its log-probability is computed by teacher forcing, in one extra pass for just those options.
- **Calibration.** Temperature scaling (all question types), Platt scaling (yes/no, which also corrects the bias towards "Yes") and label-free contextual calibration. The `opendecisions calibrate` command reports ECE / NLL before and after.
- **Backends and orchestration.** Local Hugging Face models (the default; no API key needed), plus optional backends for any OpenAI-compatible endpoint (OpenAI, vLLM, SGLang, Ollama, …) and Claude. Stages combine into a **cascade** (a small model answers first; low-confidence questions escalate to a bigger one) or an **ensemble** (probabilities averaged across models).
- **Decisions-style API.** `POST /v1beta/decisions` (also `/v1/decisions`) takes an `input` and a set of `questions` and returns typed answers with a `confidence`. The shape is close to Gemini Decisions, so migrating is cheap.

## Quick start

```bash
pip install "open-decisions[local,server]"   # on CPU-only machines you can install the CPU build of torch first; add anthropic for the Claude backend
opendecisions verify                         # offline self-check; the last line should be RESULT: PASS

opendecisions serve --model Qwen/Qwen2.5-1.5B-Instruct --port 8000
curl -s localhost:8000/v1beta/decisions -H 'content-type: application/json' \
  -d '{"input": "The lamp arrived cracked. I want my money back.", "questions": {"wants_refund": {"type": "noul", "instructions": "The customer asks for a refund."}}}'
```

To change the code or run the examples (`examples/`) and benchmarks (`benchmarks/`), install from source:

```bash
git clone https://github.com/RealFoye/open-decisions.git && cd open-decisions
pip install -e ".[dev]"
```

```python
from opendecisions import DecisionsClient

c = DecisionsClient("http://localhost:8000")
r = c.decide("I bought a desk lamp two weeks ago. It arrived five days late and the shade was cracked. I want a refund.", {
    "wants_refund": {"type": "noul", "instructions": "The customer asks for a refund."},
    "queue": {"type": "choice", "instructions": "Which support queue should handle this ticket?",
              "options": {"returns": "damaged items, returns and refunds", "shipping": "late or lost parcels",
                          "billing": "invoices and charges", "other": "anything else"}},
    "urgency": {"type": "score", "instructions": "How quickly should we reply?",
                "levels": ["within a week", "within 3 days", "within 24 hours", "within the hour"]},
})
r.answers["wants_refund"].noul      # P(true) in [0.01, 0.99]
r.answers["queue"].probabilities    # {"billing": .., "other": .., "returns": .., "shipping": ..}, sums to 1
r.answers["urgency"].score          # probability-weighted expected level
```

You can also use it in-process without a server: see `examples/quickstart.py`.

### Requests and responses

| Question type | Request fields | Response fields |
|---|---|---|
| `noul` yes/no | `instructions`, optional `true_description` / `false_description` | `noul` (probability that the statement is true), `confidence = max(p, 1-p)` |
| `choice` single choice | `instructions`, `options: {key: description}` (2–255, sorted by UTF-8 bytes) | `choice`, `probabilities`, `confidence` |
| `score` rating | `instructions`, `levels: [level 0 description, level 1 description, …]` | `score` (expected level), `probabilities`, `legend`, `confidence` |

Every answer also carries `method` (`logprob` / `sampling` / `verbalized`), `estimated` (whether it is an estimate), `backend` and `escalated`. Each request holds 1–1,000 questions, and question keys match `[A-Za-z0-9_-]{1,64}`.

`usage` adds up every backend stage that ran and the extra call made by contextual calibration. `prefix_cache_hit` describes the request's own input: it is true when any stage hits the cache for that input. The contextual calibration call (a fixed content-free input that is always cached) counts its reused tokens but does not affect the flag. `prefix_tokens` is the longest prefix and `prefix_tokens_reused` the sum of reused tokens. On a cold request the questions still share the prefix, so reuse can be above zero while the hit flag is false.

## Backends

`local` is the default backend and needs no API key; every real-model result below comes from it. `openai` and `anthropic` are **optional**:

- OpenAI needs `OPENAI_API_KEY` (not needed for a self-hosted vLLM / Ollama endpoint, which you point to with `OPENAI_BASE_URL` or `base_url` in the config). Claude needs `pip install "open-decisions[anthropic]"` and `ANTHROPIC_API_KEY`.
- Both are unit-tested only against mocked HTTP responses and a fake client (`tests/test_remote_backends.py`) and **have not been run against the real APIs yet**. Nothing else depends on them.

| Backend | Where the probabilities come from | How the shared prefix is reused | Notes |
|---|---|---|---|
| `local` (Hugging Face transformers) | real token log-probabilities, **exact** | in-process KV cache: prefilled once, broadcast per batch; LRU prefix cache across requests | chat-template and plain-text prompts |
| `openai` (optional, any OpenAI-compatible API) | `logprobs` + `top_logprobs` (top 20). If the model returns no logprobs, it falls back to sampling `n` answers in one request, marked `estimated` | the shared part goes first in the message, so OpenAI's automatic prompt caching or vLLM / SGLang prefix caching applies | for production: `vllm serve <model> --enable-prefix-caching`, then point `examples/vllm.json` at it |
| `anthropic` (optional, Claude, official SDK) | the Messages API **returns no logprobs**, so probabilities are estimated: `sampling` (structured outputs restrict answers to the labels; k samples, Dirichlet-smoothed frequencies) or `verbalized` (one call asks the model for a probability per label) | the input is a separate content block with `cache_control`, read from the prompt cache after the first question | answers are always `estimated=true`; calibrate verbalized probabilities before relying on them |

**To tell whether a probability is an estimate, check `estimated`.** If a label is missing from the provider's top-k, the backend fills in an estimated value for it: `method` stays `logprob`, but `estimated` is true. When several results are combined, the answer is marked as an estimate if any contributing result was one, and `method` shows the first method actually used in the order `sampling`, `verbalized`, `logprob`.

## Orchestration

```json
{
  "strategy": "cascade",
  "stages": [
    {"backend": "local", "model": "Qwen/Qwen2.5-1.5B-Instruct", "min_confidence": 0.85, "calibration": "calibration.json"},
    {"backend": "openai", "model": "gpt-4.1-mini", "min_confidence": 0.85},
    {"backend": "anthropic", "model": "claude-opus-5-5", "method": "sampling", "samples": 8}
  ]
}
```

```bash
opendecisions serve --config examples/cascade.json
```

The second and third stages above use the optional OpenAI / Claude backends and need their keys. Without keys, every stage can be `local`, for example a small model first and a bigger one after it.

- **cascade**: the first stage answers every question; only questions whose calibrated confidence is below `min_confidence` move to the next stage, and so on. Most easy questions are answered locally in one shared-prefix pass, and only the few hard ones cost API money. Each answer records which backend gave it and whether it was escalated.
- **ensemble**: averages the stages' probability distributions, weighted by `weight`. Weights must be nonnegative with a positive finite sum. Stages with weight 0 are skipped and send no inference requests.

Thresholds only mean something on calibrated probabilities, so run `opendecisions calibrate` for each stage first.

## Calibration

Prepare a JSONL file with one labelled question per line (questions about the same `input` are scored together in one shared-prefix pass):

```json
{"input": "The plate arrived broken, please refund me.", "question": {"type": "noul", "instructions": "The customer asks for a refund."}, "label": true}
```

```bash
opendecisions calibrate --model Qwen/Qwen2.5-1.5B-Instruct --data examples/calibration_data.jsonl -o calibration.json
opendecisions serve --model Qwen/Qwen2.5-1.5B-Instruct --calibration calibration.json
```

By default about 30% of the distinct `input`s are held out for validation, and all questions about one input stay on the same side. A validation set is only held out with at least 10 rows and two distinct inputs; the 4-row example above prints training metrics only. `--holdout 0` turns validation off; the allowed range is `[0, 1)`. The training set needs at least two rows of the same question type, otherwise no calibration file is written. Calibrate multi-stage configs one stage at a time.

The command prints accuracy, NLL and ECE before and after calibration. Temperature scaling does not change the argmax, so it does not change accuracy.

## Benchmark: one call per question vs shared prefix

"One call per question" (naive) scores each question as its own full request, which is what an API wrapper costs on a self-hosted model. Questions alternate between yes/no, 4-way choice and 5-level score; batch size 16. The last column is the numerical difference between the two methods, showing that the results are the same.

### Real model: Qwen2.5-0.5B-Instruct

`python benchmarks/bench_prefix.py --model Qwen/Qwen2.5-0.5B-Instruct`. fp32, Apple M4 Pro CPU (8 torch threads), 1,500-token input:

| Questions | Naive | Shared prefix, cold | Shared prefix, warm (prefix cache hit) | Speed-up (cold) | Tokens computed | Max \|Δ log p\| |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 48.79 s | 3.09 s | 1.41 s | 15.8× | 39,679 → 2,719 | 4.1e-05 |
| 50 | 264.13 s | 7.63 s | 5.96 s | 34.6× | 206,495 → 7,835 | 6.2e-05 |
| 100 | 526.72 s | 15.22 s | 16.29 s | 34.6× | 420,979 → 14,419 | 7.0e-05 |

A warm cache only saves one prefix prefill (about 1–2 s here), so with many questions cold and warm are close; the warm run at 100 questions being 1 s slower is timing noise.

**About dtype.** Without a `dtype`, transformers 5 loads the checkpoint's type, which is bf16 for Qwen2.5. On a CPU, bf16 is about 3× slower than fp32, and its rounding makes the two methods differ by 0.28–0.45 in log p. So the local backend defaults to fp32 on CPU and keeps the checkpoint type on GPU / MPS. `serve`, `calibrate` and both benchmark scripts accept `--dtype` (`float32` / `bfloat16` / `float16` / `auto`), and JSON configs accept `"dtype": "bfloat16"`.

### Offline: random-weight model

Without `--model` nothing is downloaded: a 19M-parameter random-weight Llama measures speed, which does not depend on the weights. 4-core CPU, 4 torch threads, 5,753-token input:

| Questions | Naive | Shared prefix, cold | Shared prefix, warm | Speed-up (cold) | Tokens computed | Max \|Δ log p\| |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 20.70 s | 3.03 s | 1.48 s | 6.8× | 76,387 → 6,679 | 1.1e-05 |
| 50 | 109.09 s | 8.31 s | 6.83 s | 13.1× | 393,777 → 10,383 | 2.3e-05 |
| 100 | 212.55 s | 16.35 s | 14.58 s | 13.0× | 781,687 → 14,899 | 2.3e-05 |

With a shared prefix, only each question's own tokens are computed. Most of the remaining cost is copying the prefix KV into every batch inside transformers. A paged-attention engine such as vLLM / SGLang (through the optional `openai` backend with prefix caching) should remove that as well, but this has not been measured yet.

## Accuracy and calibration: Qwen2.5-0.5B-Instruct

`python benchmarks/eval_accuracy.py --model Qwen/Qwen2.5-0.5B-Instruct --n 400` (also needs `pyarrow`). Each question type uses a public Hugging Face dataset with 400 random examples (seed 0): half fit the calibrator and the other 200 are the test set. fp32, CPU, one question per input.

| Question type | Dataset | Majority baseline | Method | Accuracy | NLL | ECE |
|---|---|---:|---|---:|---:|---:|
| `noul` | SST-2 ("the movie review is positive") | 0.555 | raw | 0.775 | 0.485 | 0.085 |
| | | | contextual (no labels) | 0.730 | 0.648 | 0.156 |
| | | | fitted (temperature + Platt, 200 labels) | **0.825** | **0.445** | **0.057** |
| `choice` | AG News (4 news topics) | 0.305 | raw | 0.775 | 1.209 | 0.195 |
| | | | contextual | 0.775 | 1.275 | 0.191 |
| | | | fitted (temperature) | 0.775 | **0.668** | **0.084** |
| `score` | Yelp stars (1–5) | 0.245 | raw | 0.230 | 2.751 | 0.471 |
| | | | contextual | **0.435** | 2.155 | 0.328 |
| | | | fitted (temperature) | 0.230 | **1.458** | **0.170** |

Mean absolute error of the expected `score` level: raw 1.20, contextual 0.76, fitted 0.98.

- **Yes/no and choice**: the 0.5B model is already well above the majority baseline, and the fitted calibrator cuts ECE by more than half. The Platt bias for yes/no is negative (b = −0.70), which means the model leans towards "Yes"; correcting it lifts accuracy from 0.775 to 0.825.
- **Score**: raw accuracy is about chance, but the problem is an upward shift, not the ranking. A separate check on the same test examples found a rank correlation of 0.77 between the expected and the true level, with an average prediction of 3.24 against a true average of 2.02. Temperature scaling only changes how sharp the distribution is and cannot remove a shift, so accuracy stays the same. Contextual calibration removes exactly this kind of prior shift and lifts accuracy to 0.435, but on yes/no questions it makes things worse. **Choose the calibration per question type**, not one for everything.
- **Speed**: score questions take about 500 ms each, yes/no and choice about 110 / 150 ms. Yelp reviews are longer, and the Qwen tokenizer splits ` 0` into a space and a digit, so level labels need an extra teacher-forcing pass.
- This is a small 0.5B model. The numbers show that the pipeline works on a real model and that calibration helps; they are not the ceiling of the method.

## Differences from the Gemini Decisions API

- Open source and self-hosted, with a model of your choice; data stays on your own machines.
- Text input only for now (Gemini supports images, audio, video and PDF).
- `choice` / `score` use explicit `options` / `levels` fields instead of `criteria`.
- Probability quality depends on the model you choose and on calibration; this project makes no claim of parity with `gemini-decision-1`.

## Development

```bash
pip install -e ".[dev]"
pytest -q          # fully offline, a few seconds on a CPU: a locally trained tiny tokenizer and a random tiny model
```

Roadmap: a native vLLM backend (prompt logprobs for multi-token options), multimodal input, Claude Message Batches, automatic per-type threshold selection.

Changelog: [CHANGELOG.md](https://github.com/RealFoye/open-decisions/blob/main/CHANGELOG.md). License: Apache-2.0.
