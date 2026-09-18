"""KoAltQ 원본 데이터 검증 스크립트 (재사용 가능).

데이터가 갱신될 때마다(예: 대회 측 정정 배포) 다시 돌려서 아래를 확인한다:
- 스키마(KoAltQRecord) 검증 통과/실패 건수, 실패 원인별 그룹화 + 샘플
- 이미지 파일 실제 존재 여부 (경로만 있고 파일이 없는 레코드 탐지)
- 라벨 7범주 분포 + 이진(적절/부적절) 분포

사용 예:
    python scripts/validate_incoming_data.py --metadata data/raw/train/records.jsonl
    python scripts/validate_incoming_data.py --metadata data/raw/test/records.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import BINARY_LABEL_MAP


def iter_raw_records(metadata_path: Path):
    with open(metadata_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def validate_records(
    metadata_path: Path,
    images_dir: Path | None,
) -> tuple[int, list[KoAltQRecord], dict[str, list[tuple[str, str]]], list[str]]:
    """전체 레코드를 스키마 검증하고 (총건수, 통과 레코드, 실패 그룹, 누락 이미지)를 반환."""
    total = 0
    ok_records: list[KoAltQRecord] = []
    # "필드경로: 에러타입" -> [(record_id, message), ...]
    failures_by_reason: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    missing_images: list[str] = []

    for raw in iter_raw_records(metadata_path):
        total += 1
        record_id = raw.get("record_id", "?")
        try:
            record = KoAltQRecord.model_validate(raw)
        except ValidationError as e:
            for err in e.errors():
                loc = ".".join(str(p) for p in err["loc"]) or "(root)"
                reason = f"{loc}: {err['type']}"
                failures_by_reason[reason].append((record_id, err["msg"]))
            continue

        ok_records.append(record)
        if images_dir is not None and record.image_file:
            if not (images_dir / record.image_file).exists():
                missing_images.append(record.image_file)

    return total, ok_records, failures_by_reason, missing_images


def print_report(
    metadata_path: Path,
    total: int,
    ok_records: list[KoAltQRecord],
    failures_by_reason: dict[str, list[tuple[str, str]]],
    missing_images: list[str],
    max_samples: int,
) -> None:
    fail_count = total - len(ok_records)
    print(f"=== {metadata_path} ===")
    print(f"전체 {total}건 중 스키마 검증 통과 {len(ok_records)}건 / 실패 {fail_count}건")

    if failures_by_reason:
        print("\n[실패 원인별 그룹]")
        for reason, samples in sorted(failures_by_reason.items(), key=lambda kv: -len(kv[1])):
            print(f"  - {reason}: {len(samples)}건")
            for record_id, msg in samples[:max_samples]:
                print(f"      · {record_id}: {msg}")

    if missing_images:
        print(f"\n[이미지 파일 누락] {len(missing_images)}건 (경로만 있고 실제 파일 없음)")
        for name in missing_images[:max_samples]:
            print(f"  - {name}")
    elif ok_records:
        print("\n[이미지 파일 누락] 없음")

    labeled = [r for r in ok_records if r.label is not None]
    if labeled:
        label_counts = collections.Counter(r.label.value for r in labeled)
        binary_counts = collections.Counter(BINARY_LABEL_MAP[r.label] for r in labeled)
        total_labeled = len(labeled)

        print(f"\n[라벨 7범주 분포] (라벨 있는 {total_labeled}건 기준)")
        for label, count in label_counts.most_common():
            print(f"  - {label}: {count} ({count / total_labeled:.1%})")

        print("\n[이진 분포] (적절 / 부적절)")
        for label, count in binary_counts.most_common():
            print(f"  - {label}: {count} ({count / total_labeled:.1%})")
    else:
        print("\n[라벨 분포] 라벨이 있는 레코드가 없음 (평가셋 등 라벨 미공개 데이터)")


def main() -> None:
    parser = argparse.ArgumentParser(description="KoAltQ 원본 데이터 검증")
    parser.add_argument("--metadata", required=True, help="records.jsonl 경로")
    parser.add_argument(
        "--images-dir",
        help="이미지 디렉터리 (기본값: metadata 파일과 같은 폴더의 images/)",
    )
    parser.add_argument("--max-samples", type=int, default=3, help="그룹별 표시할 샘플 수")
    args = parser.parse_args()

    metadata_path = Path(args.metadata)
    if not metadata_path.exists():
        sys.exit(f"메타데이터 파일을 찾을 수 없음: {metadata_path}")

    images_dir = Path(args.images_dir) if args.images_dir else metadata_path.parent / "images"
    if not images_dir.exists():
        print(f"[경고] 이미지 디렉터리를 찾을 수 없어 존재 여부 체크를 건너뜀: {images_dir}", file=sys.stderr)
        images_dir = None

    total, ok_records, failures_by_reason, missing_images = validate_records(metadata_path, images_dir)
    print_report(metadata_path, total, ok_records, failures_by_reason, missing_images, args.max_samples)

    if total - len(ok_records) > 0 or missing_images:
        sys.exit(1)


if __name__ == "__main__":
    main()
