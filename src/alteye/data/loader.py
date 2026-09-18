"""KoAltQ 데이터 로더.

실제 배포본은 JSON Lines(메타데이터) + CSV(라벨) + 이미지 파일로 구성될
예정이다. 아직 데이터가 없으므로 스키마에 맞는 더미 레코드로 로더를
검증할 수 있게 해 둔다.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Iterator

from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import AltLabel


def load_records(
    metadata_path: str | Path,
    labels_path: str | Path | None = None,
) -> list[KoAltQRecord]:
    """JSON Lines 메타데이터(+선택적 CSV 라벨)를 KoAltQRecord 리스트로 로드.

    labels_path가 주어지면 record_id 기준으로 라벨을 병합한다(대회 테스트셋
    처럼 라벨이 메타데이터에 없는 경우를 위함).
    """
    metadata_path = Path(metadata_path)
    labels_by_id: dict[str, str] = {}
    if labels_path is not None:
        with open(labels_path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                labels_by_id[row["record_id"]] = row["label"]

    records: list[KoAltQRecord] = []
    with open(metadata_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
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
