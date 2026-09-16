# TODO — 데이터 도착 후 체크리스트

대회 일정: 2026-09-15 ~ 2026-11-06 (약 7.5주)

## 데이터 도착 즉시 (Day 0)

- [ ] `data/raw/`(또는 `data/sample/`)에 실 데이터 배치
- [ ] `src/alteye/data/schema.py`의 `KoAltQRecord`가 실제 필드명/타입과
      일치하는지 확인 (특히 `heading_path` 구조, `image_url` vs
      `image_file` 사용 여부)
- [ ] `scripts/eval_zeroshot.py --backend dummy --metadata <실제 경로>`로
      로더가 실 데이터를 예외 없이 읽는지 확인
- [ ] 라벨 7범주 분포 확인 → 클래스 불균형 정도 파악 (특히 무관형 등
      소수 클래스)
- [ ] 샘플 299쌍으로 EDA: alt_text 길이 분포, in_link 비율, context_text
      존재 여부, kogl_marker 비율

## 모델링

- [ ] 베이스 VLM 후보(Qwen2-VL, InternVL 등) 중 로컬 GGUF 서빙 가능
      여부·라이선스·한국어 성능 비교 후 `configs/model.yaml` 확정
- [ ] `HeuristicRoleClassifier`를 실 데이터로 검증 → 필요 시 학습 기반
      역할 분류기로 교체 (`src/alteye/role_classifier/`)
- [ ] 역할별 판정 프롬프트 템플릿 작성 (`configs/prompts/` 신설)
- [ ] `ConsistencyJudge` 구현체를 실제 VLM(HF 파이프라인 또는 API)으로
      교체해 제로샷 베이스라인 점수 산출
- [ ] `configs/qlora.yaml` 값 확정 후 Colab/Kaggle에서 QLoRA 파인튜닝
      노트북 작성 (`notebooks/`)
- [ ] 클래스 불균형 대응 적용: 업샘플링, class-weighted loss, macro-F1
      기준 early stopping
- [ ] 파인튜닝 완료 후 GGUF 변환 + Ollama 등록, 로컬(비-GPU) 추론 재현
      확인

## 평가/제출

- [ ] 대회 공식 이진/macro-F1 가중치 공지 시 `src/alteye/metrics/scoring.py`
      의 기본 가중치(현재 0.5/0.5 자리 표시) 갱신
- [ ] 제로샷 대비 파인튜닝 모델의 binary F1 / macro-F1 개선폭 기록
- [ ] 최종 제출 CSV(`record_id, label`) 생성 스크립트 작성
- [ ] 에러 분석: 혼동행렬로 어떤 유형 쌍이 자주 헷갈리는지 확인

## 주차별 로드맵 (역산)

| 주차 | 기간 | 목표 |
|---|---|---|
| 1주차 | 09-15 ~ 09-21 | 스캐폴딩(완료), 데이터 대기, EDA 계획 수립 |
| 2주차 | 09-22 ~ 09-28 | 데이터 수령·검증, EDA, 로더/스키마 확정 |
| 3주차 | 09-29 ~ 10-05 | 역할 분류기 v1, 클래스 불균형 전략 확정 |
| 4주차 | 10-06 ~ 10-12 | 베이스 VLM 선정, 제로샷 베이스라인 평가 |
| 5주차 | 10-13 ~ 10-19 | QLoRA 파인튜닝 (Colab/Kaggle) |
| 6주차 | 10-20 ~ 10-26 | GGUF 변환, Ollama 로컬 추론 검증, 반복 개선 |
| 7주차 | 10-27 ~ 11-02 | 전체 평가, 에러 분석, 튜닝 마무리 |
| 8주차 | 11-03 ~ 11-06 | 보고서 작성, 최종 제출, 버퍼 |
