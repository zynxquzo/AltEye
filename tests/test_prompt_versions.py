import hashlib

import pytest

from alteye.consistency.prompts import PROMPT_VERSION_FILES, load_system_instructions

# exp_00/exp_01/imp_01이 쓴 v0.8 프롬프트의 sha256(줄바꿈 LF 기준). 이 파일이 바뀌면 기존 실험이 재현되지 않으므로
# 의도한 변경이 아니면 이 테스트가 실패해야 한다.
V08_SHA256 = "a2f0b965aff2d553da2f4dcee4f4b7e2c84878b9a7ba07f02f25b05c453615ce"


def test_default_version_is_v08_and_unchanged():
    text = load_system_instructions()
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == V08_SHA256
    assert text == load_system_instructions(version="v0.8")
    assert "서로 다른 대상" not in text


def test_v11_has_the_new_rules():
    text = load_system_instructions(version="v1.1")
    assert "서로 다른 대상을 가리킨다" in text
    assert "판정 순서" in text
    assert "## 링크 밖 이미지" in text
    assert "등록일·게시일은 행사 기간이 아니다" in text


def test_v11_only_replaces_the_intended_v08_lines():
    # v1.1은 v0.8에 가이드라인 v0.9~v1.1 변경분만 더한 것이다. v0.8의 나머지 모든 줄은 글자 그대로 남아 있어야 한다.
    v08 = load_system_instructions(version="v0.8").splitlines()
    v11 = set(load_system_instructions(version="v1.1").splitlines())
    removed = [line for line in v08 if line not in v11]
    assert removed == [
        "출처: data/raw/docs/라벨링-가이드라인-v0.8.md (대회 측 배포, git 미추적).",
        "- 무관형: 이미지 내용과 alt가 불일치한다.",
        "- 빈 alt 썸네일: 링크 텍스트가 목적지를 알려주면 적절. 이미지에 링크",
        "  텍스트에 없는 정보가 있을 때만 불충분형.",
    ]


def test_every_registered_version_file_exists():
    for version in PROMPT_VERSION_FILES:
        assert load_system_instructions(version=version).strip()


def test_unknown_version_raises():
    with pytest.raises(ValueError):
        load_system_instructions(version="v9.9")
