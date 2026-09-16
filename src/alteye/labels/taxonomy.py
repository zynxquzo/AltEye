"""KoAltQ 라벨 체계: 7범주 alt 텍스트 품질 판정 + 이미지 역할 분류."""

from __future__ import annotations

from enum import Enum


class AltLabel(str, Enum):
    """alt 텍스트 최종 판정 라벨 (7범주)."""

    APPROPRIATE = "적절"
    MEANINGLESS = "무의미형"
    FILENAME = "파일명형"
    DUPLICATE = "중복형"
    DECORATIVE_MISUSE = "장식오용형"
    INSUFFICIENT = "불충분형"
    IRRELEVANT = "무관형"


# 이진 F1 산출을 위한 적절/부적절 접기 맵.
BINARY_LABEL_MAP: dict[AltLabel, str] = {
    AltLabel.APPROPRIATE: "적절",
    AltLabel.MEANINGLESS: "부적절",
    AltLabel.FILENAME: "부적절",
    AltLabel.DUPLICATE: "부적절",
    AltLabel.DECORATIVE_MISUSE: "부적절",
    AltLabel.INSUFFICIENT: "부적절",
    AltLabel.IRRELEVANT: "부적절",
}


class ImageRole(str, Enum):
    """1단계 역할 분류 결과: 이미지가 페이지 내에서 하는 역할."""

    FUNCTIONAL = "functional"  # 링크/버튼 등 기능적 이미지
    INFORMATIVE = "informative"  # 본문 삽화 등 정보 전달 이미지
    DECORATIVE = "decorative"  # 순수 장식용 이미지
