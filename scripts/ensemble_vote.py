"""제출 CSV 여러 개(`record_id,label`)를 레코드별 다수결로 합쳐 하나의 제출 CSV로 만든다. GPU 불필요.

    python scripts/ensemble_vote.py --inputs submission_exp04_imp08.csv submission_exp03_imp08.csv submission_exp05_imp08.csv \
        --out submission_ensemble.csv

규칙(실험 exp_05에서 사전 등록): 라벨이 2표 이상이면 그 라벨. 모두 다르면(동률) --inputs의 첫 번째 파일 라벨을 쓴다.
입력은 홀수 개(3개 이상)여야 하고 같은 record_id 집합을 가져야 한다. 행 순서는 첫 번째 파일을 따른다.
"""

from __future__ import annotations

import argparse
import collections
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alteye.labels.taxonomy import AltLabel  # noqa: E402

VALID_LABELS = {label.value for label in AltLabel}


def read_csv(path: Path) -> list[tuple[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["record_id", "label"]:
            raise SystemExit(f"{path}: 헤더가 record_id,label이 아님: {reader.fieldnames}")
        rows = [(r["record_id"], r["label"]) for r in reader]
    bad = sorted({l for _, l in rows if l not in VALID_LABELS})
    if bad:
        raise SystemExit(f"{path}: 알 수 없는 라벨 {bad}")
    return rows


def vote(inputs: list[list[tuple[str, str]]]) -> tuple[list[tuple[str, str]], dict]:
    if len(inputs) < 3 or len(inputs) % 2 == 0:
        raise SystemExit(f"입력은 3개 이상의 홀수 개여야 한다: {len(inputs)}개")
    ids = [i for i, _ in inputs[0]]
    for k, rows in enumerate(inputs[1:], start=2):
        if sorted(i for i, _ in rows) != sorted(ids) or len(set(i for i, _ in rows)) != len(rows):
            raise SystemExit(f"{k}번째 입력의 record_id가 첫 번째와 다르거나 중복이 있음")
    maps = [dict(rows) for rows in inputs]
    out, stats = [], collections.Counter()
    for rid in ids:
        labels = [m[rid] for m in maps]
        top, n = collections.Counter(labels).most_common(1)[0]
        if n >= 2:
            out.append((rid, top))
            stats["unanimous" if n == len(labels) else "majority"] += 1
        else:
            out.append((rid, labels[0]))
            stats["tie_first_input"] += 1
    return out, dict(stats)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    inputs = [read_csv(p) for p in args.inputs]
    rows, stats = vote(inputs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["record_id", "label"])
        w.writerows(rows)
    print(f"저장: {args.out} ({len(rows)}행)")
    print("표 분포:", stats)
    print("라벨 분포:", dict(collections.Counter(l for _, l in rows)))
    for p, r in zip(args.inputs, inputs):
        same = sum(1 for (_, a), (_, b) in zip(rows, r) if a == b)
        print(f"  {p.name}와 일치율 {same / len(rows):.1%}")


if __name__ == "__main__":
    main()
