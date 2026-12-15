"""Command line: ``opendecisions serve`` and ``opendecisions calibrate``."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def _spec_from_args(args) -> dict:
    if args.config:
        return json.loads(Path(args.config).read_text())
    spec = {"backend": args.backend, "model": args.model}
    if getattr(args, "device", None):
        spec["device"] = args.device
    if getattr(args, "dtype", None):
        spec["dtype"] = args.dtype
    if getattr(args, "calibration", None):
        spec["calibration"] = args.calibration
    return spec


def cmd_serve(args) -> None:
    import uvicorn

    from .config import build
    from .server import create_app

    engine = build(_spec_from_args(args))
    uvicorn.run(create_app(engine), host=args.host, port=args.port)


def _label_index(task, label) -> int:
    if task.question.type == "noul":
        if isinstance(label, bool):
            label = "true" if label else "false"
        label = str(label).lower()
    return task.answer_keys.index(str(label))


def collect_examples(service, rows: list[dict]) -> list[tuple[str, list[float], int]]:
    """Raw (uncalibrated) label log-scores for labelled rows, grouped by shared input."""
    from .prompts import build_task
    from .schema import DecisionRequest

    by_input: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_input[r["input"]].append(r)
    out = []
    for text, group in by_input.items():
        req = DecisionRequest.model_validate(
            {"input": text, "questions": {f"q{i}": g["question"] for i, g in enumerate(group)}})
        tasks = [build_task(k, q, service.label_style) for k, q in req.questions.items()]
        res = service.backend.score(text, tasks)
        for t, s, g in zip(tasks, res.scores, group):
            out.append((t.question.type, s.log_scores, _label_index(t, g["label"])))
    return out


def _report(name: str, cal, examples) -> str:
    from .calibration import expected_calibration_error

    conf, correct, nll = [], [], []
    for qt, z, y in examples:
        p = cal.apply(qt, z)
        conf.append(float(p.max()))
        correct.append(int(np.argmax(p)) == y)
        nll.append(-np.log(max(float(p[y]), 1e-12)))
    return (f"{name}: n={len(examples)} acc={np.mean(correct):.3f} "
            f"nll={np.mean(nll):.4f} ece={expected_calibration_error(conf, correct):.4f}")


def _split_rows(rows: list[dict], holdout: float) -> tuple[list[dict], list[dict]]:
    """Keep questions about the same input on the same side of the split."""
    inputs = list(dict.fromkeys(r["input"] for r in rows))
    if holdout == 0 or len(rows) < 10 or len(inputs) < 2:
        return rows, []
    random.Random(0).shuffle(inputs)
    held_inputs = set(inputs[:max(1, int(len(inputs) * holdout))])
    train = [r for r in rows if r["input"] not in held_inputs]
    held = [r for r in rows if r["input"] in held_inputs]
    return train, held


def cmd_calibrate(args) -> None:
    from .calibration import Calibrator
    from .config import build_service

    if not 0 <= args.holdout < 1:
        raise SystemExit("--holdout must be at least 0 and less than 1")
    spec = _spec_from_args(args)
    if "stages" in spec:
        raise SystemExit("calibrate requires a single backend; calibrate each stage separately")
    output = Path(args.output)
    if output.exists() and any(output.samefile(p) for p in (args.data, args.config) if p):
        raise SystemExit("calibration output must not overwrite the data or backend config")
    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    train_rows, held_rows = _split_rows(rows, args.holdout)
    counts = Counter(r["question"]["type"] for r in train_rows)
    if max(counts.values(), default=0) < 2:
        raise SystemExit("calibrate needs at least two training rows of the same question type; "
                         "add examples or reduce --holdout")
    service = build_service(spec)
    train = collect_examples(service, train_rows)
    held = collect_examples(service, held_rows)
    cal = Calibrator.fit(train, platt_for_noul=not args.no_platt)
    cal.save(args.output)
    print(f"saved {args.output}: {json.dumps(cal.to_dict())}")
    for name, ex in (("train", train), ("held-out", held)):
        if ex:
            print(_report(f"{name} before", Calibrator(), ex))
            print(_report(f"{name} after ", cal, ex))


def cmd_verify(args) -> None:
    from .verify import run

    raise SystemExit(0 if run(args.model, args.device, args.dtype) else 1)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="opendecisions")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--config", help="JSON backend config (only serve accepts orchestrators)")
        sp.add_argument("--backend", default="local", choices=["local", "openai", "anthropic"])
        sp.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
        sp.add_argument("--device", default=None, help="local backend: cpu, cuda, mps, ...")
        sp.add_argument("--dtype", default=None,
                        help="local backend: float32, bfloat16, float16 or auto (checkpoint dtype); "
                             "default float32 on CPU, auto otherwise")

    s = sub.add_parser("serve", help="run the HTTP server")
    common(s)
    s.add_argument("--calibration", default=None)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)

    c = sub.add_parser("calibrate", help="fit temperature / Platt scaling on labelled JSONL")
    common(c)
    c.add_argument("--data", required=True, help='JSONL rows: {"input", "question", "label"}')
    c.add_argument("--output", "-o", default="calibration.json")
    c.add_argument("--holdout", type=float, default=0.3,
                   help="fraction of distinct inputs for validation (default 0.3; 0 disables)")
    c.add_argument("--no-platt", action="store_true")
    c.set_defaults(fn=cmd_calibrate)

    v = sub.add_parser("verify", help="check the installation (offline unless --model is given)")
    v.add_argument("--model", default=None,
                   help="also load this Hugging Face model and answer a sample request (downloads weights)")
    v.add_argument("--device", default=None, help="with --model: cpu, cuda, mps, ...")
    v.add_argument("--dtype", default=None, help="with --model: float32, bfloat16, float16 or auto")
    v.set_defaults(fn=cmd_verify)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
