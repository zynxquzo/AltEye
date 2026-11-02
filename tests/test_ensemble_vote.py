import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ensemble_vote.py"
spec = importlib.util.spec_from_file_location("ensemble_vote_under_test", SCRIPT)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def rows(*labels):
    return [(f"r{i}", l) for i, l in enumerate(labels)]


def test_majority_unanimous_and_tie_uses_first_input():
    a = rows("적절", "적절", "중복형", "파일명형")
    b = rows("적절", "불충분형", "중복형", "무관형")
    c = rows("적절", "불충분형", "적절", "무의미형")
    out, stats = ev.vote([a, b, c])
    assert [l for _, l in out] == ["적절", "불충분형", "중복형", "파일명형"]
    assert stats == {"unanimous": 1, "majority": 2, "tie_first_input": 1}


def test_order_follows_first_input():
    a = rows("적절", "불충분형")
    b = list(reversed(rows("적절", "불충분형")))
    c = rows("적절", "불충분형")
    out, _ = ev.vote([a, b, c])
    assert [i for i, _ in out] == ["r0", "r1"]


def test_even_number_of_inputs_rejected():
    with pytest.raises(SystemExit):
        ev.vote([rows("적절"), rows("적절")])


def test_mismatched_ids_rejected():
    with pytest.raises(SystemExit):
        ev.vote([rows("적절", "적절"), rows("적절", "적절"), [("r0", "적절"), ("zz", "적절")]])


def test_main_writes_csv_without_bom(tmp_path, monkeypatch):
    paths = []
    for k, labels in enumerate([("적절", "중복형"), ("적절", "불충분형"), ("적절", "불충분형")]):
        p = tmp_path / f"s{k}.csv"
        p.write_text("record_id,label\n" + "".join(f"r{i},{l}\n" for i, l in enumerate(labels)), encoding="utf-8")
        paths.append(str(p))
    out = tmp_path / "o.csv"
    monkeypatch.setattr("sys.argv", ["x", "--inputs", *paths, "--out", str(out)])
    ev.main()
    raw = out.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert raw.decode("utf-8") == "record_id,label\nr0,적절\nr1,불충분형\n"
