import json

import pytest

from opendecisions.calibration import Calibrator
from opendecisions.cli import main

SAMPLE_LINE = json.dumps({"input": "x", "question": {"type": "noul", "instructions": "refund?"},
                          "label": True}) + "\n"


def test_calibrate_command(tmp_path, capsys):
    rows = []
    for i in range(12):
        text = f"Ticket {i}: the parcel was {'late' if i % 2 else 'fine'}."
        rows.append({"input": text, "question": {"type": "noul", "instructions": "The parcel was late."},
                     "label": bool(i % 2)})
        rows.append({"input": text, "question": {"type": "choice", "instructions": "Mood?",
                                                 "options": {"angry": "", "calm": "", "happy": ""}},
                     "label": "angry" if i % 2 else "calm"})
    data = tmp_path / "train.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows))
    out = tmp_path / "cal.json"
    main(["calibrate", "--model", "tiny-random", "--data", str(data), "-o", str(out)])
    cal = Calibrator.load(out)
    assert "choice" in cal.temperature and "noul" in cal.temperature
    printed = capsys.readouterr().out
    assert "held-out after" in printed and "ece=" in printed
    # Three complete input groups of two questions each are held out.
    assert "held-out before: n=6 " in printed


def test_calibration_holdout_groups_do_not_overlap():
    from opendecisions.cli import _split_rows

    rows = [{"input": str(i), "label": j} for i in range(10) for j in range(i + 1)]
    train, held = _split_rows(rows, 0.3)
    assert not {r["input"] for r in train} & {r["input"] for r in held}
    assert len({r["input"] for r in held}) == 3
    assert len(train) + len(held) == len(rows)
    assert _split_rows(rows, 0.3) == (train, held)
    assert _split_rows(rows, 0) == (rows, [])
    assert _split_rows(rows[:4], 0.3) == (rows[:4], [])


@pytest.mark.parametrize("fraction", ["-0.2", "1", "nan", "inf"])
def test_bad_holdout_rejected_before_model_load(tmp_path, fraction):
    data = tmp_path / "data.jsonl"
    data.write_text(SAMPLE_LINE * 2)
    with pytest.raises(SystemExit, match="^--holdout"):
        main(["calibrate", "--model", "tiny-random", "--data", str(data),
              "--holdout", fraction, "-o", str(tmp_path / "unused.json")])


def test_calibrate_does_not_replace_its_input(tmp_path):
    data = tmp_path / "tickets.jsonl"
    original = SAMPLE_LINE * 2
    data.write_text(original)
    with pytest.raises(SystemExit, match="output"):
        main(["calibrate", "--model", "tiny-random", "--data", str(data), "-o", str(data)])
    assert data.read_text() == original


def test_calibrate_rejects_orchestrator_config(tmp_path):
    config = tmp_path / "stages.json"
    config.write_text(json.dumps({"stages": [{"model": "tiny-random"}]}))
    data = tmp_path / "data.jsonl"
    data.write_text(SAMPLE_LINE * 2)
    with pytest.raises(SystemExit, match="single backend"):
        main(["calibrate", "--config", str(config), "--data", str(data),
              "-o", str(tmp_path / "unused.json")])


@pytest.mark.parametrize("n", [0, 1])
def test_no_fit_does_not_overwrite_calibration(tmp_path, n):
    data, out = tmp_path / "data.jsonl", tmp_path / "existing.json"
    data.write_text(SAMPLE_LINE * n)
    out.write_text('{"temperature": {"noul": 2.0}}')
    with pytest.raises(SystemExit, match="training"):
        main(["calibrate", "--model", "tiny-random", "--data", str(data), "-o", str(out)])
    assert Calibrator.load(out).temperature == {"noul": 2.0}
