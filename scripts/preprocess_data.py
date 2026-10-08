"""3단계 전처리 오케스트레이션 스크립트.

data/raw/<split>/records.jsonl(없으면 records.csv) + images/를 읽어:
1. 이미지: 매직바이트로 실제 포맷 판별 -> 표준 확장자로 정규화, SVG는
   래스터화, 손상 PNG는 복구를 시도해 data/processed/<split>/images/에 저장.
2. 텍스트: alt_text 정규화 + 패턴 플래그(파일명/반복문자) + heading_path
   최상위 카테고리 파생 피처를 계산.
3. (라벨이 있는 split만) page_url 단위 group-stratified train/val 분할.

결과는 data/processed/<split>/records_processed.jsonl 에 저장한다
(data/processed/는 .gitignore로 커밋 제외).

사용 예:
    python scripts/preprocess_data.py --split train
    python scripts/preprocess_data.py --split test
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from alteye.data.loader import load_records, resolve_records_path
from alteye.labels.taxonomy import BINARY_LABEL_MAP
from alteye.preprocessing.image_io import process_image
from alteye.preprocessing.split import group_stratified_split, verify_no_group_leakage
from alteye.preprocessing.text import (
    has_filename_pattern,
    has_repeated_char_pattern,
    normalize_alt_text,
    top_level_category,
)


DEFAULT_VAL_IDS = Path(__file__).resolve().parents[1] / "configs" / "splits" / "val_ids.json"


def fixed_split(labeled, val_ids):
    """저장된 val record_id 목록으로 분할 결과를 만든다. 목록의 ID가 데이터에 없으면 즉시 실패한다."""
    from types import SimpleNamespace

    val_set = set(val_ids)
    known = {r.record_id for r, _ in labeled}
    missing = val_set - known
    if missing:
        raise SystemExit(f"고정 val 목록의 {len(missing)}개 ID가 데이터에 없음(예: {sorted(missing)[:3]}) -> 데이터 버전 확인")
    val_idx = [i for i, (r, _) in enumerate(labeled) if r.record_id in val_set]
    train_idx = [i for i, (r, _) in enumerate(labeled) if r.record_id not in val_set]
    return SimpleNamespace(
        train_idx=train_idx,
        val_idx=val_idx,
        seed="fixed",
        record_val_fraction=len(val_idx) / len(labeled),
        max_label_ratio_drift=float("nan"),
    )



def process_all_images(records, images_dir: Path, out_images_dir: Path):
    results = []
    for r in records:
        src = r.resolve_image_path(images_dir) if r.image_file else None
        if src is None:
            results.append((r.record_id, "failed", "image_file 없음(image_url만 존재)"))
            continue
        result = process_image(r.record_id, src, out_images_dir)
        results.append((r.record_id, result.status, result.reason))
    return results


def build_processed_record(r, image_status: str) -> dict:
    return {
        "record_id": r.record_id,
        "page_url": r.page_url,
        "image_status": image_status,
        "alt_text_raw": r.alt_text,
        "alt_text_normalized": normalize_alt_text(r.alt_text),
        "has_filename_pattern": has_filename_pattern(r.alt_text),
        "has_repeated_char_pattern": has_repeated_char_pattern(r.alt_text),
        "top_level_category": top_level_category(r.heading_path),
        "in_link": r.in_link,
        "kogl_marker": r.kogl_marker,
        "label": r.label.value if r.label is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AltEye 3단계 전처리")
    parser.add_argument("--split", default="train", choices=["train", "test"])
    parser.add_argument("--raw-dir", default=None, help="기본값: data/raw/<split>")
    parser.add_argument("--out-dir", default=None, help="기본값: data/processed/<split>")
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument(
        "--val-ids",
        default=str(DEFAULT_VAL_IDS),
        help="train split에서 val로 쓸 record_id 목록(JSON). 파일이 있으면 라벨 기반 분할을 다시 하지 않고 이 목록을 쓴다. "
        "라벨이 수정되면 분할이 달라져 이전 실험과 비교할 수 없게 되기 때문(configs/splits/val_ids.json 참고)",
    )
    parser.add_argument("--recompute-split", action="store_true", help="고정 val 목록을 무시하고 분할을 새로 계산한다")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir) if args.raw_dir else Path("data/raw") / args.split
    out_dir = Path(args.out_dir) if args.out_dir else Path("data/processed") / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    out_images_dir = out_dir / "images"

    records_path = resolve_records_path(raw_dir)
    records = load_records(records_path)
    print(f"[{args.split}] 원본 레코드 {len(records)}건 로드 ({records_path.name})")

    image_results = process_all_images(records, raw_dir / "images", out_images_dir)
    status_counts = collections.Counter(status for _, status, _ in image_results)
    print("\n[이미지 처리 결과]")
    for status, n in status_counts.most_common():
        print(f"  {status}: {n}건 ({n/len(records):.1%})")
    failed = [(rid, reason) for rid, status, reason in image_results if status == "failed"]
    if failed:
        print(f"  실패 상세 ({len(failed)}건):")
        for rid, reason in failed[:20]:
            print(f"    - {rid}: {reason}")

    status_by_id = {rid: status for rid, status, _ in image_results}
    processed = [build_processed_record(r, status_by_id[r.record_id]) for r in records]

    labeled = [(r, p) for r, p in zip(records, processed) if r.label is not None]
    split_assignment: dict[str, str] = {}
    if labeled:
        groups = [r.page_url for r, _ in labeled]
        labels = [r.label.value for r, _ in labeled]
        val_ids_path = Path(args.val_ids)
        if args.split == "train" and not args.recompute_split and val_ids_path.exists():
            split_result = fixed_split(labeled, json.loads(val_ids_path.read_text(encoding="utf-8"))["val_ids"])
            print()
            print(f"[고정 분할] {val_ids_path} 의 val {len(split_result.val_idx)}건을 그대로 사용(라벨 기반 재분할 안 함)")
        else:
            split_result = group_stratified_split(groups, labels, val_size=args.val_size)

        assert verify_no_group_leakage(groups, split_result.train_idx, split_result.val_idx), (
            "page_url 누출 발견 -> 분할 로직 확인 필요"
        )

        for i in split_result.train_idx:
            split_assignment[labeled[i][0].record_id] = "train"
        for i in split_result.val_idx:
            split_assignment[labeled[i][0].record_id] = "val"

        print(
            f"\n[train/val 분할] seed={split_result.seed},"
            f" 레코드 기준 val 비율={split_result.record_val_fraction:.1%},"
            f" 최대 라벨 비율 편차={split_result.max_label_ratio_drift:.3f}"
        )
        print(f"  train {len(split_result.train_idx)}건 / val {len(split_result.val_idx)}건")
        print("  누출 검사(페이지 중복 없음): 통과")

        overall_dist = collections.Counter(labels)
        for name, idx_list in [("train", split_result.train_idx), ("val", split_result.val_idx)]:
            subset_labels = [labels[i] for i in idx_list]
            dist = collections.Counter(subset_labels)
            print(f"\n  [{name} 라벨 분포]")
            for lab in overall_dist:
                n = dist.get(lab, 0)
                print(f"    {lab}: {n} ({n/len(subset_labels):.1%})")

        min_class = min(overall_dist, key=lambda k: overall_dist[k])
        min_in_val = collections.Counter(labels[i] for i in split_result.val_idx)[min_class]
        expected = overall_dist[min_class] * args.val_size
        print(
            f"\n  [최소 클래스 체크] '{min_class}' 전체 {overall_dist[min_class]}건 중"
            f" val에 {min_in_val}건 (기대값 약 {expected:.1f}건)"
        )

    for p in processed:
        p["split"] = split_assignment.get(p["record_id"], "unlabeled" if p["label"] is None else "unassigned")

    out_path = out_dir / "records_processed.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for p in processed:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"\n[출력] {out_path} ({len(processed)}건)")


if __name__ == "__main__":
    main()
