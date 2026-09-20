"""VLM 판정 프롬프트 조립.

04_model_selection.md 2-3절 결론을 구현한다: HeuristicRoleClassifier가
잡아내는 in_link/link_dest 같은 구조적 신호와 heading_path는 이미지
자체에서 재추출할 수 없으므로 텍스트 프롬프트로 명시적으로 주입한다.
역할 힌트는 최종 판정을 하드 게이팅하지 않고 참고 정보로만 제공한다
(03_preprocessing.md에서 kogl_marker 규칙처럼 부정확한 하드 규칙이
역효과를 낸 사례를 확인했기 때문).
"""

from __future__ import annotations

from pathlib import Path

from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import ImageRole
from alteye.preprocessing.text import (
    has_filename_pattern,
    has_repeated_char_pattern,
    top_level_category,
)

_PROMPT_DIR = Path(__file__).resolve().parents[3] / "configs" / "prompts"

_ROLE_HINT_KO = {
    ImageRole.FUNCTIONAL: "기능적(링크/버튼) — alt는 이미지 묘사가 아니라 목적지·동작을 설명해야 적절",
    ImageRole.INFORMATIVE: "정보전달(본문 삽화 등) — alt에 전달 정보가 담겨야 적절",
    ImageRole.DECORATIVE: "장식적 — alt=\"\"가 적절, 내용성 alt는 장식오용형",
}


def load_system_instructions(prompt_dir: Path | None = None) -> str:
    path = (prompt_dir or _PROMPT_DIR) / "system_instructions.md"
    return path.read_text(encoding="utf-8")


def build_user_prompt(
    record: KoAltQRecord,
    role: ImageRole,
    include_context: bool = True,
) -> str:
    """판정 대상 레코드를 프롬프트 텍스트로 조립.

    include_context=False면 heading_path/page_title을 생략한다
    (05_experiments.md exp_01: 문맥 정보 포함 여부 ablation용).
    in_link/link_dest/context_text는 역할 판정과 CTA 규칙에 직결되는
    구조적 신호라 두 조건 모두에서 항상 포함한다.
    """
    lines = ["[문맥]"]
    if include_context:
        category = top_level_category(record.heading_path) or "카테고리 없음"
        lines.append(f"페이지 제목: {record.page_title or '(없음)'}")
        lines.append(f"카테고리: {category}")
    lines.append(f"이 이미지는 링크 안에 있음: {'예' if record.in_link else '아니오'}")
    lines.append(f"링크의 표시 텍스트: {record.link_dest or '(없음)'}")
    lines.append(f"주변 텍스트: {record.context_text or '(없음)'}")
    lines.append(f"역할 분류기 추정: {_ROLE_HINT_KO[role]} (참고용 힌트, 최종 판단은 직접 하라)")

    flags = []
    if has_filename_pattern(record.alt_text):
        flags.append("파일명 패턴 의심")
    if has_repeated_char_pattern(record.alt_text):
        flags.append("반복 문자 패턴 의심")
    if flags:
        lines.append(f"규칙 기반 보조 힌트: {', '.join(flags)} (참고용, 최종 판단은 직접 하라)")

    lines.append("")
    lines.append("[판정 대상]")
    lines.append(f'alt 텍스트: "{record.alt_text}"')
    lines.append("")
    lines.append("위 alt 텍스트가 이 이미지·문맥에서 적절한지 7범주 중 하나로 판정하라.")
    return "\n".join(lines)
