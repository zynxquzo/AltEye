# experiments/predictions

Kaggle에서 받은 예측 JSONL 보관 폴더. **`*.jsonl`은 대회 데이터(alt 문구가 근거 문장에 인용됨)를 담고 있어 `.gitignore`가
막는다**(이 README만 추적). 열 구성: `record_id, label, rationale, elapsed_sec`. 채점은 `scripts/score_predictions.py`.

| 파일 | 실험 | 설명 |
|---|---|---|
| `predictions_qwen25vl.jsonl` (+ `.failures.jsonl`) | exp_00 Qwen2.5-VL-7B, 문맥 포함 | 519건 + 실패 1건(`r36f5a82429`) |
| `predictions_qwen25vl_r36.jsonl` | exp_00 보완 | 실패한 1건을 alt 500자 제한 후 별도 실행 |
| `predictions_varco.jsonl` | exp_00 VARCO-VISION-2.0-1.7B | lm_head tie 수정 후 520건 |
| `predictions_no_context.jsonl` | exp_01 Qwen 문맥 제외 | `--no-context` 520건 |
| `predictions_imp04_part1~4.jsonl` | imp_04 Qwen + 시스템 프롬프트 v1.1 | val 520건을 130건씩 4파트로 실행(이어서 합침). exp_00과 같은 조건에서 시스템 프롬프트만 다름 |
| `predictions_test_exp03.jsonl` | exp_03 어댑터(checkpoint-470), **test 600건** | 리더보드 제출용 원 예측. 제출 CSV는 `experiments/test_submission/submission_exp03.csv` |
| `predictions_exp03_part1~4.jsonl` | exp_03 QLoRA + 클래스 가중 손실(checkpoint-470) | val 520건 4파트. exp_02와 같은 평가 설정 |
| `predictions_exp02_part1~4.jsonl` | exp_02 QLoRA(checkpoint-470) | val 520건을 130건씩 4파트로 실행(ft_compact, 512px). 커밋 실행 한 번에서 나온 파일들 |
| `predictions_diag60.jsonl` (+ `.failures.jsonl`) | 3-2절 진단 | 앞 60건. 첫 실행은 page_title 정리 전 실패 7건 포함. 최종 비교에는 쓰지 않음 |

Qwen 전체 520건 = `predictions_qwen25vl.jsonl` 뒤에 `predictions_qwen25vl_r36.jsonl`을 합친 것(`--predictions` 인자에 순서대로).
