# exp_05_seed_ensemble — 결과

설정과 사전 등록 기준: [config.yaml](config.yaml). 구성원 학습 설정: `configs/qlora_exp05.yaml`. 노트북: `notebooks/07_seed_member_commit_run.ipynb`(생성: `scripts/make_exp05_notebook.py`). 합치기: `scripts/ensemble_vote.py`.

## 상태: 구현·테스트 완료, Kaggle 실행 대기 (2026-11-02)

| 항목 | 값 |
|---|---|
| 구성원 | exp_04 + imp_08, exp_03 + imp_08, exp_05(seed 7) + imp_08 |
| 비교 대상 | exp_04 + imp_08: 이진 0.7500 / macro 0.4987 / 종합 0.6243 |
| 채택 기준 | 앙상블 리더보드 종합 > 0.6243 |
| 구성원 sanity gate | (대기) |
| 리더보드 | (대기) |
