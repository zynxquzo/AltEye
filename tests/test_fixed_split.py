import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

_spec = importlib.util.spec_from_file_location(
    "preprocess_data", Path(__file__).resolve().parents[1] / "scripts" / "preprocess_data.py"
)
preprocess_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(preprocess_data)


def _labeled(n=10):
    return [(SimpleNamespace(record_id=f"r{i}"), None) for i in range(n)]


def test_fixed_split_uses_given_val_ids_exactly():
    result = preprocess_data.fixed_split(_labeled(), ["r1", "r4", "r7"])
    assert sorted(result.val_idx) == [1, 4, 7]
    assert sorted(result.train_idx) == [0, 2, 3, 5, 6, 8, 9]
    assert result.seed == "fixed"
    assert result.record_val_fraction == pytest.approx(0.3)


def test_fixed_split_fails_loudly_when_id_is_missing():
    # 데이터 버전이 달라 고정 val ID가 일부 없으면 조용히 줄어들지 말고 즉시 실패해야 한다.
    with pytest.raises(SystemExit):
        preprocess_data.fixed_split(_labeled(), ["r1", "nope"])


def test_pinned_val_ids_file_is_consistent():
    import json

    data = json.loads(preprocess_data.DEFAULT_VAL_IDS.read_text(encoding="utf-8"))
    assert data["n"] == len(data["val_ids"]) == len(set(data["val_ids"])) == 520
