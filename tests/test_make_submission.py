import csv
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_submission.py"
spec = importlib.util.spec_from_file_location("make_submission_under_test", SCRIPT)
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)

IDS = ["a", "b", "c"]


def write_sample(path, header="record_id,label", bom=True):
    path.write_text(header + "\n" + "\n".join(f"{i},적절" for i in IDS) + "\n", encoding="utf-8-sig" if bom else "utf-8")
    return path


def write_preds(path, rows):
    path.write_text("".join(json.dumps({"record_id": i, "label": l}, ensure_ascii=False) + "\n" for i, l in rows), encoding="utf-8")
    return path


def run(tmp_path, monkeypatch, preds, extra=()):
    out = tmp_path / "s.csv"
    argv = ["x", "--predictions", *map(str, preds), "--sample-submission", str(write_sample(tmp_path / "sample.csv")), "--out", str(out), *extra]
    monkeypatch.setattr("sys.argv", argv)
    ms.main()
    return out


def test_writes_in_sample_order_without_bom(tmp_path, monkeypatch):
    p = write_preds(tmp_path / "p.jsonl", [("c", "중복형"), ("a", "적절"), ("b", "불충분형")])
    out = run(tmp_path, monkeypatch, [p])
    raw = out.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    rows = list(csv.reader(out.read_text(encoding="utf-8").splitlines()))
    assert rows == [["record_id", "label"], ["a", "적절"], ["b", "불충분형"], ["c", "중복형"]]


def test_missing_prediction_is_an_error_and_writes_nothing(tmp_path, monkeypatch):
    p = write_preds(tmp_path / "p.jsonl", [("a", "적절"), ("b", "적절")])
    with pytest.raises(SystemExit):
        run(tmp_path, monkeypatch, [p])
    assert not (tmp_path / "s.csv").exists()


def test_fill_missing_is_explicit(tmp_path, monkeypatch, capsys):
    p = write_preds(tmp_path / "p.jsonl", [("a", "적절"), ("b", "적절")])
    out = run(tmp_path, monkeypatch, [p], ["--fill-missing", "불충분형"])
    assert out.read_text(encoding="utf-8").splitlines()[-1] == "c,불충분형"
    assert "1건" in capsys.readouterr().out


def test_unknown_id_and_bad_label_rejected(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        run(tmp_path, monkeypatch, [write_preds(tmp_path / "p1.jsonl", [("a", "적절"), ("b", "적절"), ("c", "적절"), ("zzz", "적절")])])
    with pytest.raises(SystemExit):
        run(tmp_path, monkeypatch, [write_preds(tmp_path / "p2.jsonl", [("a", "적절"), ("b", "적절"), ("c", "좋음")])])


def test_truncated_last_line_counts_as_missing(tmp_path, monkeypatch):
    p = tmp_path / "p.jsonl"
    p.write_text('{"record_id": "a", "label": "적절"}\n{"record_id": "b", "label": "적절"}\n{"record_id": "c", "lab', encoding="utf-8")
    with pytest.raises(SystemExit):
        run(tmp_path, monkeypatch, [p])


def test_later_file_overrides_earlier(tmp_path, monkeypatch):
    p1 = write_preds(tmp_path / "p1.jsonl", [("a", "적절"), ("b", "적절"), ("c", "적절")])
    p2 = write_preds(tmp_path / "p2.jsonl", [("b", "무관형")])
    out = run(tmp_path, monkeypatch, [p1, p2])
    assert "b,무관형" in out.read_text(encoding="utf-8")
