"""라벨링 가이드라인 v1.1의 명시 규칙을 후처리 규칙으로 쓸 수 있는지 훑는다(imp_09). GPU 불필요.

    python scripts/guideline_rule_scan.py --test-records <records.csv> --test-predictions <predictions.jsonl>

세 가지를 본다:
1. 기계적 규칙(확장자, 편집 접미사, "로고"/"QR코드"/상투어/CTA만 있는 alt): 라벨 데이터(학습+val)에서의 정답 분포와 test 예측이 규칙과 어긋나는 건수
2. 같은 (page, alt) 그룹의 예측을 다수결로 맞추는 규칙: val에서 고침/망침
3. 역할 표시 alt("원문자료", "복원 전" 등): 가이드라인이 적절이라고 한 형태의 test 예측 분포

후보 규칙의 채택 기준은 08 문서 12절 참고(고유 page 수, val 부작용). 라벨 데이터의 정밀도는 고유 page 수와 같이 본다.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "experiments" / "predictions"


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_preds(paths):
    out = {}
    for p in paths:
        for line in open(p, encoding="utf-8-sig"):
            if line.strip():
                r = json.loads(line)
                out[r["record_id"]] = r["label"]
    return out


def squash(s):
    return re.sub(r"\s+", "", s or "")


def norm(s):
    return re.sub(r"\s+", " ", s or "").strip()


def is_true(v):
    return str(v).lower() == "true"


def domain(url):
    return re.sub(r"^https?://(www\.)?([^/]+).*", r"\2", url or "")


RULES = {
    "R2a 확장자(.jpg/.png/.gif 등)": lambda r: re.search(r"\.(jpg|jpeg|png|gif|bmp|svg|webp)\b", r["alt_text"], re.I),
    "R2b 편집 접미사(_수정 _원본 _복제본 복제_ _v숫자 _최종)": lambda r: re.search(r"_수정|_원본|_복제본|복제_|_v\d|_최종", r["alt_text"], re.I),
    "R3 alt가 '로고'만": lambda r: squash(r["alt_text"]).lower() in ("로고", "logo"),
    "R4 alt가 'QR코드'만": lambda r: squash(r["alt_text"]).lower() in ("qr코드", "qr", "qrcode"),
    "R5 상투어만(이미지 사진 배너 배너이미지 * 아이콘 그림 썸네일)": lambda r: squash(r["alt_text"]).lower() in ("이미지", "사진", "배너", "배너이미지", "*", "image", "img", "icon", "아이콘", "그림", "썸네일"),
    "R6 CTA만(GO more 전체보기 상세안내 다운로드 바로가기)이면서 링크의 유일 콘텐츠": lambda r: squash(r["alt_text"]).lower() in ("go", "more", "전체보기", "상세안내", "다운로드", "바로가기", "자세히보기", "더보기") and is_true(r["in_link"]) and not squash(r["link_dest"]),
}
ROLE_RE = re.compile(r"^(원문자료|원본|복제본|복원전|복원후|복원전후|처리전|처리후)\d*$")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-records", required=True, type=Path)
    ap.add_argument("--test-predictions", required=True, type=Path)
    args = ap.parse_args()

    labeled = {r["record_id"]: r for r in read_csv(ROOT / "data/raw/train/records.csv")}
    val_ids = set(json.loads((ROOT / "configs/splits/val_ids.json").read_text(encoding="utf-8"))["val_ids"])
    test = read_csv(args.test_records)
    test_pred = read_preds([args.test_predictions])
    val_pred = read_preds([P / f"predictions_exp03_part{i}.jsonl" for i in range(1, 5)])

    print("## 1. 기계적 규칙")
    for name, f in RULES.items():
        L = [r for r in labeled.values() if f(r)]
        T = [r for r in test if f(r)]
        print(f"- {name}")
        print(f"  라벨 데이터 {len(L)}건 {dict(collections.Counter(r['label'] for r in L))}, 고유 page {len({r['page_url'] for r in L})}")
        print(f"  test {len(T)}건, 현재 예측 {dict(collections.Counter(test_pred[r['record_id']] for r in T))}, 고유 page {len({r['page_url'] for r in T})}")

    print("\n## 2. 같은 (page, alt) 그룹 다수결 보정")
    key = lambda r: (r["page_url"], norm(r["alt_text"]))
    groups = collections.defaultdict(list)
    for rid in val_ids:
        groups[key(labeled[rid])].append(labeled[rid])
    groups = {k: v for k, v in groups.items() if len(v) >= 2}
    pure_true = sum(1 for v in groups.values() if len({r["label"] for r in v}) == 1)
    fixed = broken = 0
    for v in groups.values():
        c = collections.Counter(val_pred[r["record_id"]] for r in v)
        maj, cnt = c.most_common(1)[0]
        if len(c) > 1 and cnt > len(v) / 2:
            for r in v:
                old = val_pred[r["record_id"]]
                if old != maj:
                    fixed += maj == r["label"]
                    broken += old == r["label"]
    print(f"val 그룹 {len(groups)}개(레코드 {sum(len(v) for v in groups.values())}건): 정답이 그룹 안에서 일관 {pure_true}/{len(groups)}")
    print(f"다수결로 바뀐 레코드 중 고침 {fixed}, 망침 {broken}")
    tg = collections.defaultdict(list)
    for r in test:
        tg[key(r)].append(r)
    tg = {k: v for k, v in tg.items() if len(v) >= 2}
    print(f"test 그룹 {len(tg)}개 중 예측이 갈린 그룹 {sum(1 for v in tg.values() if len({test_pred[r['record_id']] for r in v}) > 1)}개")

    print("\n## 3. 역할 표시 alt(원문자료, 복원 전/후, 원본, 복제본 등)")
    L = [r for r in labeled.values() if ROLE_RE.match(squash(r["alt_text"]))]
    T = [r for r in test if ROLE_RE.match(squash(r["alt_text"]))]
    print(f"라벨 데이터 {len(L)}건 {dict(collections.Counter(r['label'] for r in L))}, 고유 page {len({r['page_url'] for r in L})}")
    vl = [r for r in L if r["record_id"] in val_pred]
    print(f"  그중 val {len(vl)}건의 모델 예측 {dict(collections.Counter(val_pred[r['record_id']] for r in vl))}")
    print(f"test {len(T)}건, 현재 예측 {dict(collections.Counter(test_pred[r['record_id']] for r in T))}, 고유 page {len({r['page_url'] for r in T})}")
    odd = [r for r in T if test_pred[r["record_id"]] != "적절"]
    print(f"  적절이 아닌 예측 {len(odd)}건, 고유 (alt, context) {len({(r['alt_text'], r['context_text']) for r in odd})}개, 고유 page {len({r['page_url'] for r in odd})}")


if __name__ == "__main__":
    main()
