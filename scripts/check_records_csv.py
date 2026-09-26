"""records.csv 스키마 점검 (+선택: 같은 split의 records.jsonl과 전수 대조).

Kaggle Dataset(alteye-data)에는 records.jsonl 없이 records.csv만 있다.
이 스크립트는 CSV 경로가 JSONL 경로와 "같은 레코드"를 만들어 내는지 확인한다:
1. 헤더가 loader.RECORD_CSV_COLUMNS와 같은지 (test는 label 제외)
2. 모든 행이 KoAltQRecord로 검증되는지
3. (--jsonl 지정 시) record_id 집합·필드값이 JSONL과 완전히 같은지
4. (--images-dir 지정 시) image_file이 전부 존재하는지

사용 예:
    # 로컬: CSV vs JSONL 전수 대조
    python scripts/check_records_csv.py --csv data/raw/train/records.csv \
        --jsonl data/raw/train/records.jsonl --images-dir data/raw/train/images
    # Kaggle: JSONL이 없으므로 헤더/검증/이미지 존재만
    python scripts/check_records_csv.py --csv $TRAIN_DIR/records.csv --images-dir $TRAIN_DIR/images
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from alteye.data.loader import RECORD_CSV_COLUMNS, iter_raw_rows, load_records


def main() -> None:
    parser = argparse.ArgumentParser(description="records.csv 스키마/JSONL 동등성 점검")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--jsonl", default=None)
    parser.add_argument("--images-dir", default=None)
    args = parser.parse_args()

    ok = True
    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    expected = RECORD_CSV_COLUMNS if "label" in header else RECORD_CSV_COLUMNS[:-1]
    if header == expected:
        print(f"[헤더] 일치 ({len(header)}개 컬럼, label {'포함' if 'label' in header else '없음'})")
    else:
        ok = False
        print(f"[헤더] 불일치\n  기대: {expected}\n  실제: {header}")

    records = load_records(args.csv)
    print(f"[검증] KoAltQRecord {len(records)}건 모두 통과")

    if args.jsonl:
        csv_rows = {r["record_id"]: r for r in iter_raw_rows(args.csv)}
        jsonl_rows = {r["record_id"]: r for r in iter_raw_rows(args.jsonl)}
        if csv_rows.keys() != jsonl_rows.keys():
            ok = False
            print(
                f"[대조] record_id 불일치: CSV에만 {len(csv_rows.keys() - jsonl_rows.keys())}건,"
                f" JSONL에만 {len(jsonl_rows.keys() - csv_rows.keys())}건"
            )
        diffs = []
        for rid in csv_rows.keys() & jsonl_rows.keys():
            a, b = csv_rows[rid], jsonl_rows[rid]
            for key in sorted(a.keys() | b.keys()):
                if a.get(key) != b.get(key):
                    diffs.append((rid, key, a.get(key), b.get(key)))
        if diffs:
            ok = False
            print(f"[대조] 필드값 차이 {len(diffs)}건 (앞 10건):")
            for rid, key, av, bv in diffs[:10]:
                print(f"  {rid}.{key}: csv={av!r} jsonl={bv!r}")
        else:
            print(f"[대조] JSONL과 {len(csv_rows)}건 전 필드 값·타입 완전 일치")

    if args.images_dir:
        images_dir = Path(args.images_dir)
        missing = [r.image_file for r in records if r.image_file and not (images_dir / r.image_file).exists()]
        if missing:
            ok = False
            print(f"[이미지] 누락 {len(missing)}건 (앞 5건): {missing[:5]}")
        else:
            print(f"[이미지] image_file {len(records)}건 모두 {images_dir}에 존재")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
