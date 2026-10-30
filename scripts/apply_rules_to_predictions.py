"""라벨 없는 예측 JSONL(test)에 후처리 규칙을 적용해 새 JSONL과 변경 목록을 만든다. GPU 불필요.

    python scripts/apply_rules_to_predictions.py --predictions predictions_test_exp03.jsonl \
        --records koaltq_test_public/records.csv --rules numbered_prefix --out predictions_test_exp03_imp08.jsonl

정답이 없으므로 점수는 계산하지 않고, 어떤 레코드가 어떻게 바뀌었는지만 출력한다(라벨 있는 val은 score_predictions.py).
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alteye.consistency.postprocess import RULE_NAMES, apply_rules  # noqa: E402
from alteye.data.loader import load_records  # noqa: E402
from alteye.labels.taxonomy import AltLabel  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument("--records", required=True, type=Path)
    ap.add_argument("--rules", nargs="+", required=True, choices=RULE_NAMES)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    records = {r.record_id: r for r in load_records(args.records)}
    changed = []
    out_lines = []
    with open(args.predictions, encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rec = records[row["record_id"]]
            old = AltLabel(row["label"])
            new = apply_rules(rec.alt_text, old, args.rules, in_link=rec.in_link, link_dest=rec.link_dest)
            if new != old:
                changed.append((rec.record_id, rec.alt_text, old.value, new.value))
                row["label"] = new.value
                row["rationale"] = f"[후처리 {','.join(args.rules)}: {old.value} -> {new.value}] " + row.get("rationale", "")
            out_lines.append(json.dumps(row, ensure_ascii=False))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    flows = collections.Counter((o, n) for _, _, o, n in changed)
    print(f"{len(out_lines)}건 중 {len(changed)}건 변경. 흐름: {dict(flows)}")
    for rid, alt, o, n in changed:
        print(f"  {rid} {o}->{n} | {alt[:50]!r}")
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
