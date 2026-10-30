"""scripts/train_qlora.py의 기본 경로가 현재 작업 디렉터리와 무관한지 확인한다.

Kaggle 노트북은 /kaggle/working에서 `!python {REPO_DIR}/scripts/train_qlora.py`로 실행하므로
상대 경로 기본값('configs/qlora.yaml')은 FileNotFoundError를 낸다(2026-10-28 실제 발생).
"""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_qlora.py"


def test_default_config_paths_do_not_depend_on_cwd(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("train_qlora_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    monkeypatch.chdir(tmp_path)
    args = module.build_parser().parse_args(
        ["--processed-records", "p.jsonl", "--raw-records", "r.csv", "--images-dir", "img"]
    )
    assert Path(args.config).is_absolute() and Path(args.config).exists()
    assert Path(args.model_config).is_absolute() and Path(args.model_config).exists()


def _load_script():
    spec = importlib.util.spec_from_file_location("train_qlora_splits_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_load_train_records_respects_splits(tmp_path):
    import json

    module = _load_script()
    rows = [{"record_id": f"r{i}", "alt_text": "a", "image_file": f"{i}.png", "label": "적절"} for i in range(4)]
    raw = tmp_path / "raw.jsonl"
    raw.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    splits = ["train", "train", "val", "val"]
    proc = tmp_path / "proc.jsonl"
    proc.write_text("".join(json.dumps({"record_id": f"r{i}", "split": s}) + "\n" for i, s in enumerate(splits)), encoding="utf-8")

    default = module.load_train_records(str(proc), str(raw))
    assert [r.record_id for r in default] == ["r0", "r1"]                      # 기본은 val을 학습에 쓰지 않는다
    both = module.load_train_records(str(proc), str(raw), ("train", "val"))
    assert [r.record_id for r in both] == ["r0", "r1", "r2", "r3"]
