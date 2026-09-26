"""3단계 전처리 산출물(records_processed.jsonl)의 split 배정을 이용해,
원본 train records.jsonl 또는 records.csv(문맥 필드 전체 포함)에서 val
레코드만 뽑아 JSONL로 저장한다(Kaggle Dataset에는 records.csv만 있음).

eval_zeroshot.py --metadata에 넣을 입력을 만드는 용도다. records_processed.jsonl
에는 page_title/context_text/heading_path/link_dest 같은 프롬프트 필수
문맥 필드가 없으므로(03_preprocessing.md build_processed_record 참고),
원본을 그대로 필터링하는 방식을 쓴다.

사용 예:
    python scripts/make_val_subset.py --n 8   # 스모크 테스트용 8건만
    python scripts/make_val_subset.py         # val 전체
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from alteye.data.loader import iter_raw_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="val 레코드만 뽑아 별도 jsonl로 저장")
    parser.add_argument(
        "--raw-records", default="data/raw/train/records.jsonl", help="records.jsonl 또는 records.csv"
    )
    parser.add_argument("--processed-records", default="data/processed/train/records_processed.jsonl")
    parser.add_argument("--out", default="data/processed/train/val_only.jsonl")
    parser.add_argument("--n", type=int, default=None, help="앞에서 N건만 (스모크 테스트용)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    val_ids: set[str] = set()
    with open(args.processed_records, encoding="utf-8-sig") as f:
        for line in f:
            row = json.loads(line)
            if row.get("split") == "val":
                val_ids.add(row["record_id"])

    val_records = []
    for row in iter_raw_rows(args.raw_records):
        if row["record_id"] in val_ids:
            val_records.append(row)

    if args.n is not None:
        import random

        random.Random(args.seed).shuffle(val_records)
        val_records = val_records[: args.n]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in val_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"val {len(val_ids)}건 중 {len(val_records)}건을 {out_path}에 저장")


if __name__ == "__main__":
    main()
