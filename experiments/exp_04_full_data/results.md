# exp_04_full_data — 결과

설정과 사전 등록 기준: [config.yaml](config.yaml). 학습 설정: `configs/qlora_exp04.yaml`. 노트북: `notebooks/06_full_data_commit_run.ipynb`(생성: `scripts/make_exp04_notebook.py`).

## 상태: 구현·테스트 완료, Kaggle 실행 대기 (2026-10-30)

| 항목 | 값 |
|---|---|
| 학습 데이터 | train + val 2,400건(exp_03은 1,880건) |
| 스텝 | 600(exp_03은 470) |
| 비교 대상 | exp_03 + imp_08: 리더보드 이진 0.7775 / macro 0.4494 / 종합 0.6134 |
| val 점수 | **없음**(val이 학습에 포함됨) |
| 리더보드 | (대기) |
| sanity gate 4개 | (대기) |
| 채택 기준 | 리더보드 종합 > 0.6134 |

로컬에서 확인한 것: `train_splits`로 학습 레코드를 고르는 로직의 단위 테스트(기본은 val 제외, `[train, val]`이면 포함), 노트북 셀 문법 검사, sanity gate 셀을 exp_03 산출물로 모의 실행(통과). 모델 학습과 test 추론은 GPU에서만 되므로 아직 실행하지 않았다.
