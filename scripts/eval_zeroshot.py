"""제로샷 베이스라인 평가 스크립트 (자리 표시).

목적: 아직 모델을 선정하지 않았으므로, --backend 플래그로 판정기를
바꿔 끼울 수 있게 해서 데이터/모델이 준비되는 대로 바로 벤치마크를
돌릴 수 있게 한다.

사용 예 (더미 데이터로 배선 확인):
    python scripts/eval_zeroshot.py --backend dummy --n-dummy 20

실제 데이터 준비 후:
    python scripts/eval_zeroshot.py --backend ollama --model qwen2-vl \
        --metadata data/raw/metadata.jsonl --labels data/raw/labels.csv
"""

from __future__ import annotations

import argparse
import json
import sys

from alteye.consistency.base import ConsistencyJudge
from alteye.data.loader import KoAltQDataset
from alteye.metrics.scoring import competition_score
from alteye.models.dummy import RandomJudge
from alteye.models.ollama_backend import OllamaVLMJudge
from alteye.pipeline import run_pipeline
from alteye.role_classifier.heuristic import HeuristicRoleClassifier


def build_judge(args: argparse.Namespace) -> ConsistencyJudge:
    if args.backend == "dummy":
        return RandomJudge(seed=args.seed)
    if args.backend == "ollama":
        if not args.model:
            sys.exit("--backend ollama 사용 시 --model 필수")
        return OllamaVLMJudge(model_name=args.model, host=args.host)
    raise ValueError(f"알 수 없는 backend: {args.backend}")


def main() -> None:
    parser = argparse.ArgumentParser(description="AltEye 제로샷 베이스라인 평가")
    parser.add_argument("--backend", choices=["dummy", "ollama"], default="dummy")
    parser.add_argument("--model", help="ollama backend용 모델 이름 (예: qwen2-vl)")
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--metadata", help="KoAltQ metadata.jsonl 경로")
    parser.add_argument("--labels", help="KoAltQ labels.csv 경로 (선택)")
    parser.add_argument("--n-dummy", type=int, default=20, help="더미 데이터 개수")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", help="예측 결과 JSONL 저장 경로 (선택)")
    args = parser.parse_args()

    if args.metadata:
        dataset = KoAltQDataset.from_files(args.metadata, args.labels)
    else:
        print("[경고] --metadata 미지정: 더미 데이터로 파이프라인만 검증합니다.", file=sys.stderr)
        dataset = KoAltQDataset.dummy(args.n_dummy)

    records = list(dataset)
    role_classifier = HeuristicRoleClassifier()
    judge = build_judge(args)

    results = run_pipeline(records, role_classifier, judge)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            for record, result in zip(records, results):
                f.write(
                    json.dumps(
                        {
                            "record_id": record.record_id,
                            "label": result.label.value,
                            "rationale": result.rationale,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    labeled = [(r, res) for r, res in zip(records, results) if r.label is not None]
    if not labeled:
        print("정답 라벨이 없어 점수를 계산할 수 없습니다 (예측만 수행됨).")
        return

    y_true = [r.label for r, _ in labeled]
    y_pred = [res.label for _, res in labeled]
    scores = competition_score(y_true, y_pred)
    print(json.dumps(scores, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
