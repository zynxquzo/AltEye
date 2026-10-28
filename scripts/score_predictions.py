"""예측 JSONL을 채점하고, 규칙 기반 후처리(8단계)를 적용했을 때의 변화를 보여준다. GPU 불필요.

    python scripts/score_predictions.py --predictions pred_a.jsonl pred_b.jsonl \
        --rules empty_alt filename_ext

`--predictions`에 파일을 여러 개 주면 앞에서부터 합친다(같은 record_id는 뒤 파일이 덮어씀).
정답은 `--records`의 라벨, 평가 대상은 `--processed`의 split=="val" 레코드다.
`--rules`를 주면 후처리 전/후를 같이 출력하고, 바뀐 레코드가 몇 건이고 그중 몇 건이 맞아졌는지
(고침) / 틀려졌는지(망침) 보여준다. 점수만 보면 우연과 구분이 안 되므로 이 개수를 같이 봐야 한다.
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
from alteye.metrics.scoring import competition_score  # noqa: E402


def load_predictions(paths: list[str]) -> dict[str, AltLabel]:
    preds: dict[str, AltLabel] = {}
    for path in paths:
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                preds[row["record_id"]] = AltLabel(row["label"])
    return preds


def _score(ids, records, preds) -> dict:
    y_true = [records[i].label for i in ids]
    y_pred = [preds[i] for i in ids]
    return competition_score(y_true, y_pred)


def _print_score(name: str, ids, records, preds) -> None:
    sc = _score(ids, records, preds)
    dist = collections.Counter(preds[i].value for i in ids)
    print(f"[{name}] n={len(ids)} binary_f1={sc['binary_f1']:.4f} macro_f1={sc['macro_f1_7class']:.4f} "
          f"weighted={sc['weighted_score']:.4f}")
    print("   per_label_f1:", {k: round(v, 3) for k, v in sc["per_label_f1"].items()})
    print("   pred_dist:", dict(dist))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", nargs="+", required=True)
    p.add_argument("--records", default="data/raw/train/records.jsonl")
    p.add_argument("--processed", default="data/processed/train/records_processed.jsonl")
    p.add_argument("--rules", nargs="*", default=[], choices=list(RULE_NAMES))
    p.add_argument("--out", help="후처리된 예측을 이 JSONL로 저장(선택)")
    args = p.parse_args()

    records = {r.record_id: r for r in load_records(args.records)}
    val_ids = []
    with open(args.processed, encoding="utf-8-sig") as f:
        for line in f:
            row = json.loads(line)
            if row.get("split") == "val":
                val_ids.append(row["record_id"])
    preds = load_predictions(args.predictions)
    ids = [i for i in val_ids if i in preds]
    missing = [i for i in val_ids if i not in preds]
    if missing:
        print(f"[경고] 예측 없는 val 레코드 {len(missing)}건은 채점에서 제외: {missing[:5]}")

    _print_score("원본", ids, records, preds)
    if not args.rules:
        return

    post = {
        i: apply_rules(records[i].alt_text, preds[i], args.rules, in_link=bool(records[i].in_link), link_dest=records[i].link_dest)
        for i in ids
    }
    _print_score(f"후처리 {'+'.join(args.rules)}", ids, records, post)

    changed = [i for i in ids if post[i] != preds[i]]
    fixed = [i for i in changed if post[i] == records[i].label and preds[i] != records[i].label]
    broke = [i for i in changed if preds[i] == records[i].label and post[i] != records[i].label]
    print(f"\n바뀐 레코드 {len(changed)}건: 고침(틀림→맞음) {len(fixed)}, 망침(맞음→틀림) {len(broke)}, "
          f"그 외(여전히 틀림) {len(changed) - len(fixed) - len(broke)}")
    flows = collections.Counter((preds[i].value, post[i].value) for i in changed)
    print("바뀐 흐름:", [(f"{a}->{b}", c) for (a, b), c in flows.most_common()])

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for i in ids:
                f.write(json.dumps({"record_id": i, "label": post[i].value}, ensure_ascii=False) + "\n")
        print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
