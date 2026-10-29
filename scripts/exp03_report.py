"""exp_03 채택 기준 4개와 exp_02 대비 고침/망침을 계산한다(사전 등록 기준: experiments/exp_03_class_imbalance/config.yaml). GPU 불필요."""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sklearn.metrics import f1_score  # noqa: E402

from alteye.data.loader import load_records  # noqa: E402
from alteye.labels.taxonomy import AltLabel  # noqa: E402
from alteye.metrics.scoring import competition_score  # noqa: E402

P = Path("experiments/predictions")


def load(tag):
    out = {}
    for i in range(1, 5):
        for line in open(P / f"predictions_{tag}_part{i}.jsonl", encoding="utf-8-sig"):
            if line.strip():
                r = json.loads(line)
                out[r["record_id"]] = AltLabel(r["label"])
    return out


records = {r.record_id: r for r in load_records("data/raw/train/records.jsonl")}
val_ids = [json.loads(l)["record_id"] for l in open("data/processed/train/records_processed.jsonl", encoding="utf-8-sig") if json.loads(l).get("split") == "val"]
assert len(val_ids) == 520
labels = [l.value for l in AltLabel]
res = {}
for tag in ("exp02", "exp03"):
    pr = load(tag)
    assert all(i in pr for i in val_ids)
    res[tag] = pr
    sc = competition_score([records[i].label for i in val_ids], [pr[i] for i in val_ids])
    print(f"[{tag}] binary {sc['binary_f1']:.4f} macro {sc['macro_f1_7class']:.4f} weighted {sc['weighted_score']:.4f}")
    y = [records[i].label.value for i in val_ids]
    p = [pr[i].value for i in val_ids]
    f1s = f1_score(y, p, labels=labels, average=None, zero_division=0)
    print("  라벨별 F1:", {l: round(float(f), 3) for l, f in zip(labels, f1s)})
    conf = collections.Counter(zip(y, p))
    print("  혼동행렬(행=정답, 열=예측):", labels)
    for a in labels:
        print("  ", a, [conf[(a, b)] for b in labels], "n=", sum(conf[(a, b)] for b in labels))
    print("  예측 분포:", dict(collections.Counter(p)))
    if tag == "exp03":
        hits = sum(1 for i in val_ids if records[i].label.value in ("중복형", "장식오용형") and pr[i] == records[i].label)
        print("  중복형+장식오용형 정답 수:", hits)
a, b = res["exp02"], res["exp03"]
changed = [i for i in val_ids if a[i] != b[i]]
fix = [i for i in changed if b[i] == records[i].label]
brk = [i for i in changed if a[i] == records[i].label]
print(f"예측이 달라진 {len(changed)}건: 고침 {len(fix)}, 망침 {len(brk)}, 둘 다 틀림 {len(changed)-len(fix)-len(brk)}")
print("고침:", collections.Counter(records[i].label.value for i in fix))
print("망침:", collections.Counter(records[i].label.value for i in brk))
