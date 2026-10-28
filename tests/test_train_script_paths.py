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
