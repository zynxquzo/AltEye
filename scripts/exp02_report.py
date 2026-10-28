"""exp_02 채택 기준 4개와 exp_00 대비 대응 부호검정을 계산한다(사전 등록 기준: experiments/exp_02_qlora_finetune/config.yaml). GPU 불필요."""
import collections
import json
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from alteye.data.loader import load_records  # noqa: E402
from alteye.labels.taxonomy import AltLabel  # noqa: E402
from alteye.metrics.scoring import competition_score  # noqa: E402

P = Path("experiments/predictions")


def load(paths):
    out = {}
    for p in paths:
        for line in open(p, encoding="utf-8-sig"):
            if line.strip():
                r = json.loads(line)
                out[r["record_id"]] = AltLabel(r["label"])
    return out


records = {r.record_id: r for r in load_records("data/raw/train/records.jsonl")}
val_ids = [json.loads(l)["record_id"] for l in open("data/processed/train/records_processed.jsonl", encoding="utf-8-sig") if json.loads(l).get("split") == "val"]
new = load([P / f"predictions_exp02_part{i}.jsonl" for i in range(1, 5)])
old = load([P / "predictions_qwen25vl.jsonl", P / "predictions_qwen25vl_r36.jsonl"])
assert all(i in new for i in val_ids) and len(val_ids) == 520
S = AltLabel("적절")
empty = [i for i in val_ids if not records[i].alt_text.strip()]
empty_true_S = [i for i in empty if records[i].label == S]
hits = sum(new[i] == S for i in empty_true_S)
n_empty_true_S = len(empty_true_S)
print('빈 alt 147건의 예측 분포:', dict(collections.Counter(new[i].value for i in empty)), '정답 분포:', dict(collections.Counter(records[i].label.value for i in empty)))
print(f"빈 alt {len(empty)}건 (정답 적절 {n_empty_true_S}건) 중 모델이 적절로 맞힌 수: {hits}")
print("무관형 예측 수:", sum(v == AltLabel('무관형') for i, v in new.items() if i in set(val_ids)))
sc = competition_score([records[i].label for i in val_ids], [new[i] for i in val_ids])
print("binary", round(sc['binary_f1'], 4), "macro", round(sc['macro_f1_7class'], 4), "weighted", round(sc['weighted_score'], 4))
conf = collections.Counter((records[i].label.value, new[i].value) for i in val_ids)
labels = [l.value for l in AltLabel]
print("혼동행렬(행=정답, 열=예측):", labels)
for a in labels:
    print(a, [conf[(a, b)] for b in labels], "n=", sum(conf[(a, b)] for b in labels))
ids_old = [i for i in val_ids if i in old]
b = sum(1 for i in ids_old if old[i] != new[i] and new[i] == records[i].label)  # 새 모델만 맞음
c = sum(1 for i in ids_old if old[i] != new[i] and old[i] == records[i].label)  # 옛 모델만 맞음
n = b + c
p = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n) if n else 1.0
print(f"exp_00 대비: n={len(ids_old)} 새 모델만 맞음 {b}, 옛 모델만 맞음 {c}, 양측 부호검정 p={p:.2e}")
