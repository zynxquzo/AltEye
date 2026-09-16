"""KoAltQ 레코드 스키마.

record_id, image_file/image_url, alt_text, page_title, context_text,
in_link, link_dest, heading_path, kogl_marker, label 로 구성된다.
실제 데이터 도착 전까지는 이 스키마를 기준으로 더미 데이터를 생성해
파이프라인을 검증한다.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from alteye.labels.taxonomy import AltLabel


class KoAltQRecord(BaseModel):
    record_id: str
    image_file: str | None = None
    image_url: str | None = None
    alt_text: str
    page_title: str = ""
    context_text: str = Field(default="", max_length=500)
    in_link: bool = False
    link_dest: str | None = None
    heading_path: list[str] = Field(default_factory=list)
    kogl_marker: bool = False
    label: AltLabel | None = None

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
