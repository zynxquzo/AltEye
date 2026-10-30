import pytest

from alteye.consistency.postprocess import (
    EMPTY_ALT_FALLBACK,
    apply_rules,
    constrain_empty_alt,
    filename_extension_rule,
)
from alteye.labels.taxonomy import AltLabel


@pytest.mark.parametrize("label", [AltLabel.MEANINGLESS, AltLabel.IRRELEVANT, AltLabel.DECORATIVE_MISUSE,
                                    AltLabel.DUPLICATE, AltLabel.FILENAME])
def test_empty_alt_with_impossible_label_goes_to_fallback(label):
    assert constrain_empty_alt("", label) == EMPTY_ALT_FALLBACK == AltLabel.APPROPRIATE
    assert constrain_empty_alt("   ", label) == AltLabel.APPROPRIATE


@pytest.mark.parametrize("label", [AltLabel.APPROPRIATE, AltLabel.INSUFFICIENT])
def test_empty_alt_with_allowed_label_is_kept(label):
    assert constrain_empty_alt("", label) == label


def test_non_empty_alt_is_never_touched_by_empty_alt_rule():
    assert constrain_empty_alt("현충원", AltLabel.MEANINGLESS) == AltLabel.MEANINGLESS


def test_filename_extension_rule_overrides_label():
    assert filename_extension_rule("A08_00.gif", AltLabel.MEANINGLESS) == AltLabel.FILENAME
    assert filename_extension_rule("photo.JPG", AltLabel.APPROPRIATE) == AltLabel.FILENAME


def test_filename_extension_rule_ignores_plain_text_and_code_without_extension():
    assert filename_extension_rule("현충원", AltLabel.APPROPRIATE) == AltLabel.APPROPRIATE
    # train에서 확장자 없는 코드형(A04_00)은 파일명형이 아니었다(정밀도 0%) — 건드리지 않는다.
    assert filename_extension_rule("A04_00", AltLabel.APPROPRIATE) == AltLabel.APPROPRIATE


def test_apply_rules_unknown_rule_raises():
    with pytest.raises(ValueError):
        apply_rules("x", AltLabel.APPROPRIATE, ["nope"])


def test_apply_rules_combines_in_order():
    assert apply_rules("", AltLabel.MEANINGLESS, ["empty_alt", "filename_ext"]) == AltLabel.APPROPRIATE
    assert apply_rules("a.png", AltLabel.MEANINGLESS, ["empty_alt", "filename_ext"]) == AltLabel.FILENAME


def test_dup_link_text_fires_on_repeated_link_text_with_alt_equal_unit():
    from alteye.consistency.postprocess import duplicate_link_text_rule

    f = duplicate_link_text_rule
    assert f("교통과 이미지", AltLabel.INSUFFICIENT, True, "교통과 교통과") == AltLabel.DUPLICATE
    assert f("기성동 행정복지센터", AltLabel.APPROPRIATE, True, "기성동 행정복지센터 기성동 행정복지센터") == AltLabel.DUPLICATE
    assert f("계약정보공개  ", AltLabel.INSUFFICIENT, True, "계약정보공개\n계약정보공개") == AltLabel.DUPLICATE


def test_dup_link_text_does_not_fire_otherwise():
    from alteye.consistency.postprocess import duplicate_link_text_rule

    f = duplicate_link_text_rule
    assert f("교통과", AltLabel.INSUFFICIENT, False, "교통과 교통과") == AltLabel.INSUFFICIENT        # 링크 밖
    assert f("교통과", AltLabel.INSUFFICIENT, True, "교통과") == AltLabel.INSUFFICIENT                # 반복 아님
    assert f("교통과", AltLabel.INSUFFICIENT, True, "교통과 교통과 교통과") == AltLabel.INSUFFICIENT  # 홀수 토큰
    assert f("민원과", AltLabel.INSUFFICIENT, True, "교통과 교통과") == AltLabel.INSUFFICIENT         # alt가 다름
    assert f("이미지", AltLabel.INSUFFICIENT, True, " ") == AltLabel.INSUFFICIENT                     # 빈 link_dest
    assert f("", AltLabel.INSUFFICIENT, True, "교통과 교통과") == AltLabel.INSUFFICIENT               # 빈 alt
    assert f("교통과", AltLabel.INSUFFICIENT, True, None) == AltLabel.INSUFFICIENT


def test_apply_rules_passes_link_context_to_dup_rule():
    assert apply_rules("교통과", AltLabel.INSUFFICIENT, ["dup_link_text"], in_link=True, link_dest="교통과 교통과") == AltLabel.DUPLICATE
    assert apply_rules("교통과", AltLabel.INSUFFICIENT, ["dup_link_text"]) == AltLabel.INSUFFICIENT


def test_numbered_prefix_rule_cancels_filename_for_numbered_description():
    from alteye.consistency.postprocess import numbered_prefix_rule

    f = numbered_prefix_rule
    assert f("5페이지_오디오릴테이프 사진", AltLabel.FILENAME) == AltLabel.APPROPRIATE   # 가이드라인 v1.1 예시
    assert f("13페이지_디지털화 결과 사진", AltLabel.FILENAME) == AltLabel.APPROPRIATE
    assert f("/1페이지_디지털화 결과(색보정 전후) 사진", AltLabel.FILENAME) == AltLabel.APPROPRIATE
    assert f("  7 페이지_프레임별 스캔 사진", AltLabel.FILENAME) == AltLabel.APPROPRIATE


def test_numbered_prefix_rule_leaves_real_filenames_and_other_labels():
    from alteye.consistency.postprocess import numbered_prefix_rule

    f = numbered_prefix_rule
    assert f("2-2 사발통문_복제본_수정", AltLabel.FILENAME) == AltLabel.FILENAME            # 가이드라인 파일명형 예시
    assert f("5페이지_원본_수정", AltLabel.FILENAME) == AltLabel.FILENAME                  # 편집 접미사가 있으면 유지
    assert f("5페이지_오디오릴테이프 사진", AltLabel.INSUFFICIENT) == AltLabel.INSUFFICIENT  # 파일명형 예측만 건드림
    assert f("img_001.jpg", AltLabel.FILENAME) == AltLabel.FILENAME
    assert f("페이지_소개", AltLabel.FILENAME) == AltLabel.FILENAME                         # 숫자 없음
    assert f("", AltLabel.FILENAME) == AltLabel.FILENAME


def test_apply_rules_accepts_numbered_prefix():
    assert apply_rules("5페이지_오디오릴테이프 사진", AltLabel.FILENAME, ["numbered_prefix"]) == AltLabel.APPROPRIATE
