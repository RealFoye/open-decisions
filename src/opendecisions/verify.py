"""``opendecisions verify``: check that an installation works.

Offline by default: the local-backend check builds a tiny random model in memory,
so nothing is downloaded. Every line starts with PASS, FAIL, SKIP or INFO and the
last line is ``RESULT: PASS`` or ``RESULT: FAIL`` (exit code 0 or 1), so an agent
can read the outcome without interpreting prose.

- FAIL: something that is installed does not work.
- SKIP: an optional part is not installed; the line says how to add it.
- INFO: facts only, such as whether an API key variable is set (never its value).
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import platform
import sys
import time
import warnings
from typing import Callable

SAMPLE = {
    "input": "The lamp arrived cracked. I want my money back.",
    "questions": {
        "wants_refund": {"type": "noul", "instructions": "The customer asks for a refund."},
        "queue": {"type": "choice", "instructions": "Which support queue should handle this ticket?",
                  "options": {"returns": "damaged items, refunds", "shipping": "late parcels",
                              "billing": "invoices", "other": "anything else"}},
        "urgency": {"type": "score", "instructions": "How quickly should we reply?",
                    "levels": ["within a week", "within a day", "within the hour"]},
    },
}


class Report:
    def __init__(self, out: Callable[[str], None] = print):
        self.out = out
        self.failed = 0

    def line(self, status: str, name: str, detail: str = "") -> None:
        if status == "FAIL":
            self.failed += 1
        self.out(f"{status:<4}  {name}" + (f": {detail}" if detail else ""))

    def check(self, name: str, fn: Callable[[], str]) -> bool:
        """Run ``fn``; PASS with its return value as detail, FAIL with the error."""
        try:
            self.line("PASS", name, fn())
            return True
        except Exception as e:  # noqa: BLE001 - every failure is reported, not raised
            self.line("FAIL", name, f"{type(e).__name__}: {e}")
            return False


def _installed(*modules: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in modules)


def _version(module: str) -> str:
    return getattr(importlib.import_module(module), "__version__", "?")


def _python() -> str:
    if sys.version_info < (3, 10):
        raise RuntimeError(f"Python {platform.python_version()} found, 3.10 or newer is required")
    return f"{platform.python_version()} on {platform.system()} {platform.machine()}"


def _core() -> str:
    from . import DecisionRequest, __version__

    DecisionRequest.model_validate(SAMPLE)
    import opendecisions

    location = os.path.dirname(opendecisions.__file__)
    return f"open-decisions {__version__} at {location}; pydantic {_version('pydantic')}, numpy {_version('numpy')}"


def _local_engine():
    from .config import build_service

    return build_service({"backend": "local", "model": "tiny-random"})


def _local() -> str:
    import numpy as np
    import torch

    from .backends.local import LocalBackend
    from .prompts import build_tasks
    from .schema import DecisionRequest

    service = _local_engine()
    shared = service.backend
    naive = LocalBackend(shared.model, shared.tokenizer, prompt_format="plain", share_prefix=False, batch_size=1)
    request = DecisionRequest.model_validate(SAMPLE)
    tasks = build_tasks(request.questions)
    a, b = shared.score(request.input_text(), tasks), naive.score(request.input_text(), tasks)
    diff = max(float(np.max(np.abs(np.array(x.log_scores) - np.array(y.log_scores))))
               for x, y in zip(a.scores, b.scores))
    if diff > 1e-3:
        raise RuntimeError(f"shared-prefix scores differ from per-question scores by {diff:.1e}")
    answers = service.decide(request).answers
    total = sum(answers["queue"].probabilities.values())
    if abs(total - 1) > 1e-4:
        raise RuntimeError(f"choice probabilities sum to {total}")
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) + (
        ["mps"] if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else [])
    return (f"tiny offline model answered {len(answers)} questions, shared prefix matches per-question "
            f"scoring (max |d log p| {diff:.1e}); torch {torch.__version__}, transformers "
            f"{_version('transformers')}, devices: {', '.join(devices)}")


def _server() -> str:
    with warnings.catch_warnings():  # newer starlette warns about its own test client; not actionable here
        warnings.simplefilter("ignore")
        from fastapi.testclient import TestClient

    from .server import create_app

    client = TestClient(create_app(_local_engine()))
    if client.get("/healthz").status_code != 200:
        raise RuntimeError("/healthz did not return 200")
    r = client.post("/v1beta/decisions", json=SAMPLE)
    if r.status_code != 200 or "wants_refund" not in r.json().get("answers", {}):
        raise RuntimeError(f"POST /v1beta/decisions returned {r.status_code}: {r.text[:200]}")
    return "POST /v1beta/decisions answered in-process (no port opened)"


def _real_model(model: str, device: str | None, dtype: str | None) -> str:
    from .config import build_service
    from .schema import DecisionRequest

    spec = {"backend": "local", "model": model}
    spec.update({k: v for k, v in (("device", device), ("dtype", dtype)) if v})
    t0 = time.perf_counter()
    service = build_service(spec)
    loaded = time.perf_counter() - t0
    t0 = time.perf_counter()
    answers = service.decide(DecisionRequest.model_validate(SAMPLE)).answers
    took = time.perf_counter() - t0
    return (f"{model} ({service.backend.model.dtype}, {service.backend.device}) loaded in {loaded:.1f} s, "
            f"answered {len(answers)} sample questions in {took:.2f} s (installation check, not a quality test)")


def run(model: str | None = None, device: str | None = None, dtype: str | None = None,
        out: Callable[[str], None] = print) -> bool:
    """Run every check and print one line each. Returns True when nothing failed."""
    rep = Report(out)
    rep.check("python", _python)
    core_ok = rep.check("core", _core)

    local_ok = False
    if not _installed("torch", "transformers"):
        rep.line("SKIP", "local backend", "torch / transformers not installed: "
                 "pip install -U \"open-decisions[local]\"")
    elif not core_ok:
        rep.line("SKIP", "local backend", "installed, but the core check failed")
    else:
        local_ok = rep.check("local backend", _local)

    if not _installed("fastapi", "uvicorn"):
        rep.line("SKIP", "http server", "fastapi / uvicorn not installed: pip install -U \"open-decisions[server]\"")
    elif not local_ok:
        rep.line("SKIP", "http server", "installed, but this check needs a working local backend")
    else:
        rep.check("http server", _server)

    if _installed("anthropic"):
        rep.line("PASS", "claude backend", f"anthropic {_version('anthropic')} installed (optional)")
    else:
        rep.line("SKIP", "claude backend", "optional; pip install -U \"open-decisions[anthropic]\"")
    for var in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "ANTHROPIC_API_KEY"):
        rep.line("INFO", var, "set" if os.environ.get(var) else "not set (only needed for the optional remote backends)")

    if model:
        if local_ok:
            rep.check(f"model {model}", lambda: _real_model(model, device, dtype))
        else:
            rep.line("FAIL", f"model {model}", "the local backend is not working, see above")
    else:
        rep.line("SKIP", "real model", "not tested (would download weights); "
                 "opendecisions verify --model Qwen/Qwen2.5-0.5B-Instruct")

    rep.out("RESULT: " + ("PASS" if rep.failed == 0 else f"FAIL ({rep.failed} failed)"))
    return rep.failed == 0
