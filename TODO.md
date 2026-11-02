# TODO

대회 일정: 2026-09-15 ~ 2026-11-06. **제출은 2026-10-30에 완료**(CSV, 문서자료 zip, 모델자료 zip). 아래는 이후 선택 작업이다.
단계별 상세 기록은 [docs/](docs/)와 [README.md](README.md)의 진행 상황 표를 본다.

## 완료한 것 (요약)

- 데이터 수령·검증·EDA·전처리, 페이지 단위 train/val 분할(val 520건 고정) — [docs/02_eda.md](docs/02_eda.md), [docs/03_preprocessing.md](docs/03_preprocessing.md)
- 모델 선정(Qwen2.5-VL-7B-Instruct) — [docs/04_model_selection.md](docs/04_model_selection.md)
- 실험 exp_00~03, 개선 imp_01~09 — [docs/05_experiments.md](docs/05_experiments.md), [docs/06_results_comparison.md](docs/06_results_comparison.md), [docs/08_improvements.md](docs/08_improvements.md)
- 오류 분석(val, test 리더보드 후 사이트별 분해) — [docs/07_error_analysis.md](docs/07_error_analysis.md)
- 서비스화: FastAPI API, 데모 페이지, 실패 처리, 제출 CSV·문서·모델 자료 — [docs/09_deployment.md](docs/09_deployment.md)
- 최종 점수: 리더보드 이진 0.7775 / macro 0.4494 / 종합 0.6134 (11팀 중 9위)

## 남은 선택 작업

### 점수 개선 (재학습, GPU 약 4~5시간, 마감 전 1회 가능)
- [ ] 가이드라인 정의(파일명형, 썸네일 카드 등)를 학습 프롬프트에 더 명확히 반영 후 재학습 (08 문서 11절 대안)
- [x] exp_04 제출·채택 완료(2026-11-02, 종합 0.6243)
- [x] exp_04 어댑터 회수, 모델자료·문서자료 zip 갱신 완료(2026-11-02)
- [x] 갱신한 모델자료·문서자료 zip 재제출 완료(2026-11-02, 사용자)
- [x] exp_05 앙상블 제출·채택 완료(2026-11-02, 종합 0.6602). 제출 자료(모델·문서 zip)는 앙상블 구성으로 갱신 완료(2026-11-02). 두 zip 재제출 완료(2026-11-02, 사용자). 구성원 실행·앙상블 생성 완료(2026-11-02). `experiments/test_submission/submission_ensemble_exp03_04_05.csv`를 제출하고 종합 > 0.6243이면 채택. (원래 항목: `notebooks/07_seed_member_commit_run.ipynb`를 Kaggle에서 커밋 실행(약 5.5시간) -> `submission_exp05_imp08.csv` 회수 -> `scripts/ensemble_vote.py --inputs submission_exp04_imp08.csv submission_exp03_imp08.csv submission_exp05_imp08.csv`로 합쳐 제출(종합 > 0.6243이면 채택). 구현·기준 등록 완료
- [ ] 소수 클래스(중복형, 장식오용형) 재현율 개선: 업샘플링 또는 가중치 재설계. 중복형 학습 레코드가 12개 페이지에서만 나왔다는 한계가 있다
- [ ] seed 반복으로 exp_02/exp_03 차이가 학습 무작위성인지 확인
- [ ] 페이지 단위 교차검증으로 소수 클래스 평가 표본 늘리기 (val 520건은 macro F1의 대리 지표로 부족했다, 07 문서 11절)

### 마무리
- [x] GPU에서 서버 실측 완료(2026-10-30, Kaggle T4): docs/09 13절. 남은 것은 실모델 화면 스크린샷(GPU가 있는 환경에서 `serve.py --backend hf`를 띄워 찍는다)
- [ ] `D:\data.zip` 보관 여부 결정(저장소 밖에 있음), 어댑터 백업(`checkpoints/exp03_checkpoint-470/`) 별도 보관

## 하지 않기로 한 것 / 하지 않은 것

- GGUF 변환 + Ollama 로컬 추론: 수행하지 않았다(README "학습 → 추론 → 서비스" 참고).
- 학습 기반 역할 분류기: 규칙 기반(`HeuristicRoleClassifier`)을 그대로 썼다. 학습 기반으로 교체하지 않았다.
- 1.7B 대 7B 소수 클래스 비교(04 문서 2-2절 가설): VARCO 1.7B는 제로샷만 비교했고 파인튜닝 비교는 하지 않았다.
- 규칙 후처리 추가 탐색(imp_09): 채택할 규칙이 없어 종료했다. 같은 방향을 더 시도하지 않는다.
- `link_dest` -> `link_anchor_text` 이름 변경: 보류. 필드 의미는 "링크의 표시 텍스트"(URL이 아님)이고 문서에 명시했다.
