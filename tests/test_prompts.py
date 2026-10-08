from alteye.consistency.prompts import build_user_prompt
from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import ImageRole


def _record(**overrides) -> KoAltQRecord:
    defaults = dict(record_id="r1", alt_text="alt", image_file="img.png")
    defaults.update(overrides)
    return KoAltQRecord(**defaults)


def test_normal_page_title_passes_through_unchanged():
    record = _record(page_title="정상 페이지 제목")
    prompt = build_user_prompt(record, ImageRole.INFORMATIVE)
    assert "정상 페이지 제목" in prompt


def test_pathological_page_title_is_collapsed_and_truncated():
    # 2026-09-27 Kaggle 진단에서 실패한 레코드들의 실제 패턴: 브레드크럼 뒤에
    # \r\n\t가 수백~수천 번 반복(스크레이핑 잔재), 총 길이 24,000~44,000자.
    garbage = "게시판 > " + ("\r\n\t\t\t" * 3000)
    record = _record(page_title=garbage)
    prompt = build_user_prompt(record, ImageRole.INFORMATIVE)

    title_line = next(line for line in prompt.splitlines() if line.startswith("페이지 제목:"))
    # 프롬프트 시퀀스 길이 폭증(OOM 원인)을 막는 게 목적이므로, 원본 수만 자가
    # 아니라 짧게 정리된 값만 들어가야 한다.
    assert len(title_line) < 250
    assert "\t" not in title_line
    assert "\r" not in title_line
    assert "\n" not in title_line


def test_pathological_link_dest_is_also_cleaned():
    garbage = "바로가기" + (" " * 5000) + "끝"
    record = _record(link_dest=garbage, in_link=True)
    prompt = build_user_prompt(record, ImageRole.FUNCTIONAL)

    link_line = next(line for line in prompt.splitlines() if line.startswith("링크의 표시 텍스트:"))
    assert len(link_line) < 250


def test_very_long_alt_is_truncated_with_total_length_note():
    # 2026-10-07: val r36f5a82429는 alt_text가 6,119자(페이지 본문 전체)였다.
    record = _record(alt_text="가" * 6119)
    prompt = build_user_prompt(record, ImageRole.INFORMATIVE)
    alt_line = next(line for line in prompt.splitlines() if line.startswith("alt 텍스트:"))
    assert len(alt_line) < 600
    assert "총 6119자" in alt_line


def test_normal_alt_is_untouched():
    record = _record(alt_text="정상 alt")
    prompt = build_user_prompt(record, ImageRole.INFORMATIVE)
    assert 'alt 텍스트: "정상 alt"' in prompt


def test_empty_alt_hint_is_off_by_default():
    prompt = build_user_prompt(_record(alt_text=""), ImageRole.FUNCTIONAL)
    assert "의도적으로 비운" not in prompt


def test_empty_alt_hint_added_only_for_empty_alt_when_enabled():
    empty = build_user_prompt(_record(alt_text=""), ImageRole.FUNCTIONAL, empty_alt_hint=True)
    assert "의도적으로 비운" in empty
    assert "빈 alt 썸네일" in empty
    filled = build_user_prompt(_record(alt_text="현충원"), ImageRole.FUNCTIONAL, empty_alt_hint=True)
    assert "의도적으로 비운" not in filled


def test_empty_alt_hint_changes_nothing_else():
    base = build_user_prompt(_record(alt_text=""), ImageRole.FUNCTIONAL)
    hinted = build_user_prompt(_record(alt_text=""), ImageRole.FUNCTIONAL, empty_alt_hint=True)
    assert [l for l in hinted.splitlines() if "의도적으로 비운" not in l] == base.splitlines()
