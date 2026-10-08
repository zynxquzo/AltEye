"""HFVLMJudge의 OOM 재시도 사다리(judge())를 실제 모델 로드 없이 검증한다.

2026-09-26: --reload-every 1(레코드마다 모델 완전 재로드)로도 특정
레코드가 384px 재시도까지 OOM으로 실패하는 걸 Kaggle에서 확인했다.
한 번만 재시도하던 걸 floor까지 계속 절반씩 줄이는 사다리로 바꿨는데,
이 로직 자체(어떤 크기로 몇 번 재시도하는지, floor 밑에서 포기하는지)는
GPU 없이도 _generate()를 스텁으로 바꿔 확인할 수 있다.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import ImageRole
from alteye.models.hf_backend import HFVLMJudge


def _make_judge(tmp_path: Path, oom_retry_floor: int = 64) -> tuple[HFVLMJudge, Path]:
    judge = object.__new__(HFVLMJudge)
    judge.images_dir = None
    judge.raw_images_dir = None
    judge.include_context = True
    judge.empty_alt_hint = False
    judge.raw_response_log = None
    judge.debug_image_dir = None
    judge.max_image_side = 768
    judge.oom_retry_floor = oom_retry_floor
    judge.max_new_tokens = 200
    judge._system_instructions = "test"

    image_path = tmp_path / "img.png"
    Image.new("RGB", (2000, 2000)).save(image_path)
    return judge, image_path


def _record(image_path: Path) -> KoAltQRecord:
    return KoAltQRecord(
        record_id="r1",
        alt_text="alt",
        image_file=image_path.name,
        page_title="t",
        in_link=False,
    )


def test_succeeds_on_first_attempt_without_retry(tmp_path, monkeypatch):
    judge, image_path = _make_judge(tmp_path)
    judge._resolve_image = lambda record: image_path
    monkeypatch.setattr(HFVLMJudge, "_free_memory", lambda self: None)
    sides_seen = []

    def fake_generate(self, image, user_prompt):
        sides_seen.append(max(image.size))
        return '{"label": "적절", "rationale": "ok"}'

    monkeypatch.setattr(HFVLMJudge, "_generate", fake_generate)
    result = judge.judge(_record(image_path), ImageRole.INFORMATIVE)
    assert sides_seen == [768]
    assert result.label.value == "적절"


def test_retries_by_halving_until_success(tmp_path, monkeypatch):
    judge, image_path = _make_judge(tmp_path)
    judge._resolve_image = lambda record: image_path
    monkeypatch.setattr(HFVLMJudge, "_free_memory", lambda self: None)
    sides_seen = []

    def fake_generate(self, image, user_prompt):
        side = max(image.size)
        sides_seen.append(side)
        if side > 192:
            raise torch.OutOfMemoryError("simulated OOM")
        return '{"label": "무관형", "rationale": "ok"}'

    monkeypatch.setattr(HFVLMJudge, "_generate", fake_generate)
    result = judge.judge(_record(image_path), ImageRole.INFORMATIVE)
    assert sides_seen == [768, 384, 192]
    assert result.label.value == "무관형"


def test_gives_up_below_floor_and_raises(tmp_path, monkeypatch):
    judge, image_path = _make_judge(tmp_path, oom_retry_floor=64)
    judge._resolve_image = lambda record: image_path
    monkeypatch.setattr(HFVLMJudge, "_free_memory", lambda self: None)
    sides_seen = []

    def fake_generate(self, image, user_prompt):
        sides_seen.append(max(image.size))
        raise torch.OutOfMemoryError("simulated OOM")

    monkeypatch.setattr(HFVLMJudge, "_generate", fake_generate)
    with pytest.raises(RuntimeError, match="OOM"):
        judge.judge(_record(image_path), ImageRole.INFORMATIVE)
    # 768 -> 384 -> 192 -> 96 시도 후, 다음(48)이 floor(64) 밑이라 포기.
    assert sides_seen == [768, 384, 192, 96]
