"""8단계 규칙 후보의 정밀도/재현율을 train split에서만 계산한다 (val 누수 방지).

07_error_analysis.md 3절의 통계는 val이 섞인 2,400건 기술 통계라 규칙의 근거로 쓰지 않는다.
규칙은 이 스크립트가 보여주는 train split(`records_processed.jsonl`의 split=="train") 수치로
정당화하고, val은 "일반화 확인용"으로만 따로 출력한다.

    python scripts/rule_stats.py
"""

from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alteye.consistency.postprocess import IMAGE_EXT_RE  # noqa: E402
from alteye.data.loader import load_records  # noqa: E402
from alteye.preprocessing.text import has_filename_pattern  # noqa: E402

_CODE_RE = re.compile(r"^[A-Za-z0-9]{1,6}[_\-][A-Za-z0-9]{1,6}$")


def _dist(rows) -> str:
    c = collections.Counter(r.label.value for r in rows)
    n = len(rows)
    if n == 0:
        return "n=0"
    return f"n={n} " + " / ".join(f"{k} {v}({v / n:.0%})" for k, v in c.most_common())


def _rule_report(name: str, rows, pred_fn, target: str | None = None) -> None:
    hit = [r for r in rows if pred_fn(r)]
    line = f"  {name}: {_dist(hit)} | 고유 page {len({r.page_url for r in hit})}"
    if target is not None:
        tp = sum(1 for r in hit if r.label.value == target)
        total = sum(1 for r in rows if r.label.value == target)
        prec = tp / len(hit) if hit else float("nan")
        rec = tp / total if total else float("nan")
        line += f" | {target} 정밀도 {prec:.0%} 재현율 {rec:.0%} ({tp}/{total})"
    print(line)


def main() -> None:
    records = {r.record_id: r for r in load_records("data/raw/train/records.jsonl")}
    split_of: dict[str, str] = {}
    with open("data/processed/train/records_processed.jsonl", encoding="utf-8-sig") as f:
        for line in f:
            row = json.loads(line)
            split_of[row["record_id"]] = row["split"]
    for split in ("train", "val"):
        rows = [records[i] for i, s in split_of.items() if s == split and i in records]
        tag = "근거(train)" if split == "train" else "일반화 확인용(val, 규칙 설계에 쓰지 않음)"
        print(f"\n=== {split} split: {tag}, 전체 {_dist(rows)}")
        _rule_report("빈 alt", rows, lambda r: not r.alt_text.strip())
        _rule_report(
            "alt에 이미지 확장자",
            rows,
            lambda r: bool(IMAGE_EXT_RE.search(r.alt_text)),
            target="파일명형",
        )
        _rule_report(
            "코드형 alt(A04_00 류, 확장자 없음)",
            rows,
            lambda r: " " not in r.alt_text.strip() and bool(_CODE_RE.match(r.alt_text.strip())),
            target="파일명형",
        )
        _rule_report(
            "has_filename_pattern 전체",
            rows,
            lambda r: has_filename_pattern(r.alt_text),
            target="파일명형",
        )


if __name__ == "__main__":
    main()
