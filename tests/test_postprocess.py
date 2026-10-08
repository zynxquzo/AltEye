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
