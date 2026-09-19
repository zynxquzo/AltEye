"""alt_text 정규화 및 패턴 기반 이상 탐지, heading_path 파생 피처.

02_eda.md 2절 결론에 따라 **길이 기반 필터링은 하지 않는다** — '적절'
중앙값(8자)이 '무관형'(34.5자)보다 짧아 길이와 라벨이 무관함을 확인했다.
대신 파일명형/무의미형에서 관찰된 패턴(반복 문자, 파일명 코드)을
정규식으로 탐지하는 플래그 피처를 만든다. 이 플래그는 라벨을 대체하지
않고, 4단계 모델 선정에서 규칙 기반 사전 필터 후보로 쓰인다(02_eda.md
5절).
"""

from __future__ import annotations

import re
import unicodedata

# 파일명형 패턴: `A04_00.gif`, `img_01.png`, `20260101_001.jpg` 류의
# 파일 관리 흔적(가이드라인 v0.7 "확장자 없는 파일명 판정 규칙" 참고).
_FILENAME_EXT_RE = re.compile(
    r"\.(jpg|jpeg|png|gif|bmp|svg|webp|do|es|php)\b", re.IGNORECASE
)
_FILENAME_CODE_RE = re.compile(r"^[A-Za-z0-9]{1,6}[_\-][A-Za-z0-9]{1,6}$")

# 반복 문자 패턴: 같은 문자(공백 제외)가 4회 이상 연속되거나, 전체 문자열이
# 동일한 짧은 토큰의 반복인 경우 (예: '1', '이미지이미지이미지').
_REPEATED_CHAR_RE = re.compile(r"(\S)\1{3,}")


def normalize_alt_text(text: str) -> str:
    """공백 정리 + 유니코드 정규화. 내용(길이·의미)은 바꾸지 않는다."""
    normalized = unicodedata.normalize("NFC", text)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def has_filename_pattern(text: str) -> bool:
    """파일명/파일 관리 흔적 패턴 탐지 (확장자, `코드_번호` 형태)."""
    stripped = text.strip()
    if not stripped:
        return False
    if _FILENAME_EXT_RE.search(stripped):
        return True
    # 공백 없는 짧은 토큰이면서 언더스코어/하이픈으로 구성된 코드 패턴
    if " " not in stripped and _FILENAME_CODE_RE.match(stripped):
        return True
    return False


def has_repeated_char_pattern(text: str) -> bool:
    """반복 문자/토큰 패턴 탐지 (무의미형 후보 신호)."""
    stripped = text.strip()
    if not stripped:
        return False
    if _REPEATED_CHAR_RE.search(stripped):
        return True
    # 전체가 하나의 문자만으로 구성 (예: '1', 'ㅇㅇㅇ')
    if len(set(stripped)) == 1 and len(stripped) >= 1:
        return True
    return False


def top_level_category(heading_path: list[str]) -> str | None:
    """heading_path의 최상위 카테고리(브레드크럼 첫 항목)만 추출.

    heading_path_raw("Home > Section > ...")가 이미 파싱되어 있으므로,
    페이지 유형(예: '공지사항', '고객센터')별 라벨 분포 차이를 보는 파생
    피처로 쓴다. 빈 heading_path는 None(카테고리 정보 없음)을 반환한다.
    """
    if not heading_path:
        return None
    return heading_path[0]
