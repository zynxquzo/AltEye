# imp_04_prompt_v11 — 결과

상태: **Kaggle 실행 대기.** 구현은 `consistency/prompts.py`(`PROMPT_VERSION_FILES`), `configs/prompts/system_instructions_v1.1.md`,
실행은 노트북 5-2절(130건씩 4파트). 채점: `python scripts/score_predictions.py --predictions predictions_imp04_part1.jsonl ... part4.jsonl`
(4파트를 앞에서부터 합쳐 520건).

| 항목 | exp_00 (v0.8 프롬프트) | imp_04 (v1.1 프롬프트) | 채택 기준 |
|---|---|---|---|
| binary F1 / macro F1 / weighted | 0.481 / 0.091 / 0.286 | (대기) | weighted > 0.286 |
| 빈 alt 147건 중 적절을 맞힌 수 | 0 | (대기) | (1) ≥ 20 |
| 전체 무관형 예측 수(정답 4) | 20 | (대기) | (2) ≤ 10 |
| 비빈 alt 373건 중 적절을 맞힌 수 | 69 | (대기) | (3) ≥ 59 |
| 예측이 바뀐 레코드 정오 변화(대응 부호검정) | - | (대기) | (4) p < 0.05 |

기준은 결과를 보기 전에 `config.yaml`에 고정했다. 가설과 한계는 [docs/08_improvements.md](../../docs/08_improvements.md) 6절.
