from alteye.preprocessing.image_io import sniff_image_format
from alteye.preprocessing.split import group_stratified_split, verify_no_group_leakage
from alteye.preprocessing.text import (
    has_filename_pattern,
    has_repeated_char_pattern,
    normalize_alt_text,
    top_level_category,
)


def test_sniff_image_format_png_jpg_avif():
    assert sniff_image_format(b"\x89PNG\r\n\x1a\n" + b"\x00" * 10) == "png"
    assert sniff_image_format(b"\xff\xd8\xff" + b"\x00" * 10) == "jpg"
    assert sniff_image_format(b"\x00\x00\x00 ftypavif\x00\x00\x00\x00avif") == "avif"
    assert sniff_image_format(b"not an image") is None


def test_has_filename_pattern():
    assert has_filename_pattern("A04_00.gif")
    assert has_filename_pattern("img_01.png")
    assert not has_filename_pattern("대전시청 로고")


def test_has_repeated_char_pattern():
    assert has_repeated_char_pattern("1")
    assert has_repeated_char_pattern("aaaa")
    assert not has_repeated_char_pattern("도시농업의 종류 보기")


def test_normalize_alt_text_collapses_whitespace():
    assert normalize_alt_text("  로고   이미지  ") == "로고 이미지"


def test_top_level_category():
    assert top_level_category(["Home", "Section"]) == "Home"
    assert top_level_category([]) is None


def test_group_stratified_split_no_leakage_and_label_balance():
    groups = [f"page{i % 10}" for i in range(200)]
    labels = ["적절" if i % 3 != 0 else "부적절" for i in range(200)]

    result = group_stratified_split(groups, labels, val_size=0.2, n_candidates=20, base_seed=1)

    assert verify_no_group_leakage(groups, result.train_idx, result.val_idx)
    assert set(result.train_idx).isdisjoint(result.val_idx)
    assert len(result.train_idx) + len(result.val_idx) == len(groups)
