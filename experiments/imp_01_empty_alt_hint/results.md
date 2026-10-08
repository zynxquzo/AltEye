# imp_01_empty_alt_hint — 결과

상태: **Kaggle 실행 대기.** 구현은 `consistency/prompts.py`(`empty_alt_hint`), 실행은 노트북 5-1절.
비교 기준은 exp_00 Qwen(문맥 포함, binary 0.478 / macro 0.091). 채점은
`python scripts/score_predictions.py --predictions predictions_imp01_empty_alt_hint.jsonl` (기준과 같은 520건).

| 항목 | exp_00 | imp_01 |
|---|---|---|
| binary F1 | 0.478 | (대기) |
| macro F1 | 0.091 | (대기) |
| 빈 alt 147건 예측 분포 | 무의미형 119 / 무관형 19 / 불충분형 9 | (대기) |
| 빈 alt가 아닌 373건 중 예측이 바뀐 수 | - | (대기) |

가설·근거·채택 기준은 [docs/08_improvements.md](../../docs/08_improvements.md) 1절.
