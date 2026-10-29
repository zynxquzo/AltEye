"""test 예측 JSONL(들)을 리더보드 제출용 CSV(`record_id,label`)로 만들고 형식을 검증한다. GPU 불필요.

    python scripts/make_submission.py \
        --predictions predictions_test_exp03.jsonl \
        --sample-submission data/raw/kaggle_upload/sample_submission.csv \
        --out submission.csv

검증(하나라도 어긋나면 파일을 쓰지 않고 종료한다):
- 예측이 sample_submission의 모든 record_id를 덮는다(빠진 레코드, 모르는 ID)
- 라벨이 7범주 중 하나다
- 행 순서는 sample_submission과 같게 맞춘다

판정에 실패해 예측이 비는 레코드는 기본적으로 오류다. 모델이 라벨을 못 낸 것을 임의 라벨로 덮으면 점수에 섞이기 때문에,
`--fill-missing 라벨`을 명시했을 때만 채우고 몇 건을 채웠는지 출력한다.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alteye.labels.taxonomy import AltLabel  # noqa: E402

VALID_LABELS = {label.value for label in AltLabel}


def read_ids(sample_submission: Path) -> list[str]:
    with open(sample_submission, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["record_id", "label"]:
            raise SystemExit(f"sample_submission 헤더가 record_id,label이 아님: {reader.fieldnames}")
        return [row["record_id"] for row in reader]


def read_predictions(paths: list[Path]) -> dict[str, str]:
    preds: dict[str, str] = {}
    for path in paths:
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # 쓰기 도중 잘린 마지막 줄. 그 레코드는 빠진 것으로 취급된다
                preds[row["record_id"]] = row["label"]  # 같은 ID는 뒤 파일이 덮어쓴다
    return preds


def build_rows(ids: list[str], preds: dict[str, str], fill_missing: str | None) -> tuple[list[tuple[str, str]], int]:
    unknown = sorted(set(preds) - set(ids))
    if unknown:
        raise SystemExit(f"sample_submission에 없는 record_id {len(unknown)}건: {unknown[:5]}")
    bad = sorted({v for v in preds.values() if v not in VALID_LABELS})
    if bad:
        raise SystemExit(f"7범주가 아닌 라벨: {bad}")
    missing = [i for i in ids if i not in preds]
    if missing and fill_missing is None:
        raise SystemExit(
            f"예측이 없는 레코드 {len(missing)}건 (예: {missing[:5]}). 다시 추론해 채우거나, 의도한 것이면 --fill-missing 라벨을 주세요."
        )
    if fill_missing is not None and fill_missing not in VALID_LABELS:
        raise SystemExit(f"--fill-missing 값이 7범주가 아님: {fill_missing}")
    return [(i, preds.get(i, fill_missing)) for i in ids], len(missing)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", nargs="+", required=True, type=Path)
    ap.add_argument("--sample-submission", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--fill-missing", default=None, help="예측이 빈 레코드에 넣을 라벨(기본: 오류로 중단)")
    args = ap.parse_args()

    ids = read_ids(args.sample_submission)
    if len(set(ids)) != len(ids):
        raise SystemExit("sample_submission에 중복 record_id가 있음")
    rows, filled = build_rows(ids, read_predictions(args.predictions), args.fill_missing)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # BOM 없는 UTF-8. 일부 채점기는 BOM이 있으면 첫 컬럼 이름을 '﻿record_id'로 읽는다.
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["record_id", "label"])
        w.writerows(rows)

    dist = collections.Counter(label for _, label in rows)
    print(f"저장: {args.out} ({len(rows)}행)")
    if filled:
        print(f"[주의] 예측이 없어 '{args.fill_missing}'로 채운 레코드 {filled}건")
    for label in AltLabel:
        print(f"  {label.value}: {dist.get(label.value, 0)}")


if __name__ == "__main__":
    main()
