"""KoAltQ 레코드 스키마.

record_id, page_url, image_file/image_url, alt_text, page_title, context_text,
in_link, link_dest, heading_path, kogl_marker, label 로 구성된다.
실 데이터(koaltq_train/koaltq_test_public, 2026-09-18 도착)의 필드명·타입을
기준으로 한다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from alteye.labels.taxonomy import AltLabel


class KoAltQRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_id: str
    page_url: str | None = None
    image_file: str | None = None
    image_url: str | None = None
    alt_text: str
    page_title: str = ""
    context_text: str = Field(default="", max_length=500)
    in_link: bool = False
    # 링크의 "표시 텍스트(anchor text)"이며 링크 URL이 아니다 (실데이터 확인,
    # 2026-09-18). in_link=False면 빈 문자열. 필드명을 link_anchor_text로
    # 바꾸는 리네이밍은 TODO.md의 리팩토링 후보로 남겨둔다.
    link_dest: str = ""
    # 실데이터는 " > "로 연결된 브레드크럼 문자열로 온다. _parse_heading_path에서
    # list[str]로 쪼개고, 원본 문자열은 heading_path_raw에 그대로 보관한다.
    heading_path: list[str] = Field(default_factory=list)
    heading_path_raw: str = ""
    kogl_marker: bool = False
    label: AltLabel | None = None

    @model_validator(mode="before")
    @classmethod
    def _parse_heading_path(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "heading_path" not in data:
            return data
        raw = data["heading_path"]
        if isinstance(raw, str):
            data.setdefault("heading_path_raw", raw)
            data["heading_path"] = [part.strip() for part in raw.split(">") if part.strip()]
        elif isinstance(raw, list):
            data.setdefault("heading_path_raw", " > ".join(raw))
        return data

    @model_validator(mode="after")
    def _require_image_source(self) -> "KoAltQRecord":
        if not self.image_file and not self.image_url:
            raise ValueError("image_file 또는 image_url 중 하나는 반드시 있어야 함")
        return self

    def resolve_image_path(self, data_dir: Path) -> Path | None:
        """image_file이 상대 경로일 때 data_dir 기준 절대 경로로 변환."""
        if not self.image_file:
            return None
        return data_dir / self.image_file
