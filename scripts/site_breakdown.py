"""사이트(도메인)별 분해: 학습/val/test의 구성, 사이트별 라벨 분포, val 사이트별 점수, test 예측 분포. GPU 불필요, 기존 예측만 쓴다.

    python scripts/site_breakdown.py --test-records <koaltq_test_public/records.csv>

목적(07 문서 11절 H14~H16): 리더보드 macro F1이 val보다 크게 낮은 이유를 사이트 구성과 소수 클래스 예측 분포로 좁힌다.
test는 정답이 없으므로 test 쪽 수치는 예측 분포일 뿐 점수가 아니다.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sklearn.metrics import f1_score  # noqa: E402

from alteye.labels.taxonomy import AltLabel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "experiments" / "predictions"
LABELS = [label.value for label in AltLabel]
SHORT = {"적절": "적", "무의미형": "무의", "파일명형": "파일", "중복형": "중복", "장식오용형": "장식", "불충분형": "불충", "무관형": "무관"}


def domain(url: str) -> str:
    return re.sub(r"^https?://(www\.)?([^/]+).*", r"\2", url or "")


def load_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_preds(paths):
    out = {}
    for p in paths:
        for line in open(p, encoding="utf-8-sig"):
            if line.strip():
                r = json.loads(line)
                out[r["record_id"]] = r["label"]
    return out


def dist_str(counter, total):
    return " ".join(f"{SHORT[l]}{counter.get(l, 0)}" for l in LABELS if counter.get(l, 0)) or "-"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-records", required=True, type=Path)
    args = ap.parse_args()

    train_all = load_csv(ROOT / "data/raw/train/records.csv")
    val_ids = set(json.loads((ROOT / "configs/splits/val_ids.json").read_text(encoding="utf-8"))["val_ids"])
    test = load_csv(args.test_records)
    val_pred = load_preds([P / f"predictions_exp03_part{i}.jsonl" for i in range(1, 5)])
    test_pred = load_preds([P / "predictions_test_exp03.jsonl"])
    for r in train_all + test:
        r["site"] = domain(r["page_url"])
    train = [r for r in train_all if r["record_id"] not in val_ids]
    val = [r for r in train_all if r["record_id"] in val_ids]
    assert len(train) == 1880 and len(val) == 520 and len(test) == 600

    sites = sorted({r["site"] for r in train_all + test}, key=lambda s: -sum(1 for r in train_all + test if r["site"] == s))
    cnt = {k: collections.Counter(r["site"] for r in v) for k, v in {"train": train, "val": val, "test": test}.items()}

    print("## 1. 사이트별 레코드 수 (학습 / val / test)")
    print(f"{'사이트':<22}{'train':>7}{'val':>6}{'test':>6}{'test%':>7}")
    for s in sites:
        print(f"{s:<22}{cnt['train'][s]:>7}{cnt['val'][s]:>6}{cnt['test'][s]:>6}{cnt['test'][s] / 6:>6.1f}%")

    print("\n## 2. 사이트별 정답 라벨 분포 (학습 1,880 + val 520 = 2,400건, v1.1)")
    lab = {s: collections.Counter(r["label"] for r in train_all if r["site"] == s) for s in sites}
    for s in sites:
        n = sum(lab[s].values())
        if n:
            print(f"{s:<22} n={n:<4} {dist_str(lab[s], n)}")

    print("\n## 3. val 사이트별 성능 (exp_03, 정답 있음)")
    print(f"{'사이트':<22}{'n':>4}{'정확도':>8}  오류 (정답->예측)")
    tot_err = collections.Counter()
    for s in sites:
        rows = [r for r in val if r["site"] == s]
        if not rows:
            continue
        err = collections.Counter((r["label"], val_pred[r["record_id"]]) for r in rows if r["label"] != val_pred[r["record_id"]])
        tot_err.update(err)
        acc = 1 - sum(err.values()) / len(rows)
        top = ", ".join(f"{SHORT[a]}->{SHORT[b]} {c}" for (a, b), c in err.most_common(3))
        print(f"{s:<22}{len(rows):>4}{acc:>8.3f}  {top or '-'}")

    print("\n## 4. test 사이트별 예측 분포 (exp_03, 점수 아님) vs 같은 사이트 학습 데이터 라벨 비율")
    print(f"{'사이트':<22}{'n':>4}  {'test 예측 분포':<34} 학습 중복형/장식/무관 비율")
    for s in sites:
        rows = [r for r in test if r["site"] == s]
        if not rows:
            continue
        pc = collections.Counter(test_pred[r["record_id"]] for r in rows)
        n = sum(lab[s].values())
        prior = ", ".join(f"{SHORT[l]} {lab[s].get(l, 0) / n:.1%}" for l in ("중복형", "장식오용형", "무관형")) if n else "학습 데이터 없음"
        print(f"{s:<22}{len(rows):>4}  {dist_str(pc, len(rows)):<34} {prior}")

    print("\n## 5. 소수 클래스 기대 건수 (사이트별 학습 비율을 test 사이트 구성에 적용) vs test 예측 건수")
    print(f"{'라벨':<8}{'기대(사이트별 비율 x test 건수)':>34}{'기대(전체 비율)':>16}{'test 예측':>10}")
    tp = collections.Counter(test_pred.values())
    for l in ("중복형", "장식오용형", "무관형", "무의미형", "파일명형", "불충분형"):
        exp_site = sum(lab[r["site"]].get(l, 0) / sum(lab[r["site"]].values()) for r in test if sum(lab[r["site"]].values()))
        exp_all = 600 * sum(v.get(l, 0) for v in lab.values()) / 2400
        print(f"{l:<8}{exp_site:>34.1f}{exp_all:>16.1f}{tp.get(l, 0):>10}")

    print("\n## 6. val 대 test 7범주 구성 차이 (val은 정답, test는 예측)")
    vl = collections.Counter(r["label"] for r in val)
    print("val 정답:", dist_str(vl, 520))
    print("test 예측:", dist_str(tp, 600))
    f1 = f1_score([r["label"] for r in val], [val_pred[r["record_id"]] for r in val], labels=LABELS, average=None, zero_division=0)
    print("val 라벨별 F1:", {l: round(float(x), 3) for l, x in zip(LABELS, f1)})


if __name__ == "__main__":
    main()
