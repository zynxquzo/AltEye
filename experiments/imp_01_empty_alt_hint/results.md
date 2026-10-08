# imp_01_empty_alt_hint — 결과

상태: **Kaggle 실행 대기.** 구현은 `consistency/prompts.py`(`empty_alt_hint`), 실행은 노트북 5-1절.
비교 기준은 exp_00 Qwen(문맥 포함, binary 0.478 / macro 0.091). 채점은
`python scripts/score_predictions.py --predictions predictions_qwen25vl.jsonl predictions_qwen25vl_r36.jsonl predictions_imp01_empty.jsonl` (exp_00 파일 뒤에 imp_01 파일을 합쳐 520건).

| 항목 | exp_00 | imp_01 |
|---|---|---|
| binary F1 | 0.478 | (대기) |
| macro F1 | 0.091 | (대기) |
| 빈 alt 147건 예측 분포 | 무의미형 119 / 무관형 19 / 불충분형 9 | (대기) |
| 대조군 30건(빈 alt 아님) 중 exp_00과 예측이 다른 수 | - | (대기, 0이어야 정상) |

가설·근거·채택 기준은 [docs/08_improvements.md](../../docs/08_improvements.md) 1절.
