"""KoAltQ 데이터 로더.

실제 배포본(koaltq_train/koaltq_test_public)은 records.jsonl과 records.csv를
함께 주지만, Kaggle Dataset(alteye-data)에는 records.csv만 올라가 있다
(2026-09-24 확인). 두 형식 모두 같은 필드·같은 값을 담고 있음을 로컬
data/raw/에서 전수 대조했으므로(docs/03_preprocessing.md), 확장자로 형식을
판별해 동일한 dict(JSONL 한 줄과 같은 모양)로 읽는다.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Iterator

from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import AltLabel

# records.csv의 컬럼 순서 (실데이터 헤더 그대로). test에는 label이 없다.
RECORD_CSV_COLUMNS: list[str] = [
    "record_id", "page_url", "page_title", "kogl_marker", "image_url", "image_file",
    "alt_text", "context_text", "in_link", "link_dest", "heading_path", "label",
]
# CSV는 bool을 "True"/"False" 문자열로 저장하므로 JSONL과 같게 되돌린다.
_CSV_BOOL_FIELDS = ("kogl_marker", "in_link")


def _parse_csv_bool(value: str, field: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"{field}: bool이 아닌 값 {value!r}")


def iter_raw_rows(path: str | Path) -> Iterator[dict[str, Any]]:
    """records.jsonl 또는 records.csv를 JSONL 한 줄과 같은 모양의 dict로 순회.

    CSV는 BOM(utf-8-sig)으로 시작하고 page_title 등에 줄바꿈이 들어 있어
    반드시 csv 모듈로 읽는다(줄 단위 split 금지). 빈 문자열은 JSONL에서도
    빈 문자열이므로 그대로 둔다(null로 바꾸지 않음).
    """
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                for field in _CSV_BOOL_FIELDS:
                    if field in row:
                        row[field] = _parse_csv_bool(row[field], field)
                yield row
    else:
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)


def resolve_records_path(split_dir: str | Path) -> Path:
    """split 디렉터리에서 records.jsonl(우선) 또는 records.csv 경로를 찾는다."""
    split_dir = Path(split_dir)
    for name in ("records.jsonl", "records.csv"):
        candidate = split_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{split_dir}에 records.jsonl/records.csv가 없음")


def load_records(
    metadata_path: str | Path,
    labels_path: str | Path | None = None,
) -> list[KoAltQRecord]:
    """메타데이터(JSONL 또는 CSV, +선택적 CSV 라벨)를 KoAltQRecord 리스트로 로드.

    labels_path가 주어지면 record_id 기준으로 라벨을 병합한다(대회 테스트셋
    처럼 라벨이 메타데이터에 없는 경우를 위함).
    """
    labels_by_id: dict[str, str] = {}
    if labels_path is not None:
        with open(labels_path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                labels_by_id[row["record_id"]] = row["label"]

    records: list[KoAltQRecord] = []
    for raw in iter_raw_rows(metadata_path):
        if raw.get("label") is None and raw["record_id"] in labels_by_id:
            raw["label"] = labels_by_id[raw["record_id"]]
        records.append(KoAltQRecord.model_validate(raw))
    return records


def make_dummy_records(n: int = 8) -> list[KoAltQRecord]:
    """단위 테스트/파이프라인 드라이런용 더미 레코드 생성 (실제 이미지 없음).

    실데이터(koaltq_train)와 같은 형태를 흉내낸다: link_dest는 URL이 아니라
    링크의 표시 텍스트이고, heading_path는 " > " 연결 브레드크럼 문자열로 온다
    (일부는 빈 문자열).
    """
    labels = list(AltLabel)
    records = []
    for i in range(n):
        label = labels[i % len(labels)]
        heading_path_raw = "Home > Section" if i % 4 != 0 else ""
        records.append(
            KoAltQRecord(
                record_id=f"dummy_{i:04d}",
                page_url=f"https://example.com/page{i}",
                image_file=f"dummy_{i:04d}.png",
                alt_text=f"더미 alt 텍스트 {i}",
                page_title="더미 페이지 제목",
                context_text="더미 주변 문맥 텍스트입니다.",
                in_link=(i % 3 == 0),
                link_dest="자세히 보기" if (i % 3 == 0) else "",
                heading_path=heading_path_raw,
                kogl_marker=(i % 5 == 0),
                label=label,
            )
        )
    return records


class KoAltQDataset:
    """레코드 리스트를 감싸는 얇은 데이터셋 래퍼 (프레임워크 비종속)."""

    def __init__(self, records: Iterable[KoAltQRecord]):
        self._records = list(records)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> KoAltQRecord:
        return self._records[idx]

    def __iter__(self) -> Iterator[KoAltQRecord]:
        return iter(self._records)

    @classmethod
    def from_files(
        cls,
        metadata_path: str | Path,
        labels_path: str | Path | None = None,
    ) -> "KoAltQDataset":
        return cls(load_records(metadata_path, labels_path))

    @classmethod
    def dummy(cls, n: int = 8) -> "KoAltQDataset":
        return cls(make_dummy_records(n))
