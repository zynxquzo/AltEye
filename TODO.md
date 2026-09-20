# TODO — 데이터 도착 후 체크리스트

대회 일정: 2026-09-15 ~ 2026-11-06 (약 7.5주)

## 데이터 도착 즉시 (Day 0) — 2026-09-18 완료

- [x] `data/raw/`에 실 데이터 배치 (`train/` 2,400건, `test/` 600건, `docs/`,
      `sample_submission.csv`; data.zip 자체와 압축 해제 산출물은
      `.gitignore`로 커밋 제외)
- [x] `src/alteye/data/schema.py`의 `KoAltQRecord`가 실제 필드명/타입과
      일치하는지 확인 — 불일치 3건 발견 후 수정 완료:
      `page_url` 필드 추가, `heading_path`를 `" > "` 브레드크럼 문자열 →
      `list[str]` 파싱(+원본은 `heading_path_raw`에 보관), `link_dest`
      기본값 `None`→`""` 및 "링크 URL"이 아니라 "링크 표시 텍스트(anchor
      text)"임을 docstring에 반영. `model_config extra="forbid"`로 스키마
      누락 필드가 조용히 버려지는 문제 재발 방지.
- [x] `KoAltQRecord.model_validate()`를 train 2,400건 + test 600건 전체에
      실행해 ValidationError 0건 확인
- [x] 라벨 7범주 분포 확인 → `scripts/validate_incoming_data.py`로 검증 완료:
      적절 1616(67.3%)·불충분형 527(22.0%)·중복형 145(6.0%)·무관형 38(1.6%)·
      파일명형 26(1.1%)·장식오용형 26(1.1%)·무의미형 22(0.9%)
- [x] EDA 1차: alt_text 길이 분포, in_link/kogl_marker 비율·상관관계,
      이미지 해상도/종횡비, 경계 사례 확인 완료
      ([notebooks/01_eda.ipynb](notebooks/01_eda.ipynb),
      [docs/02_eda.md](docs/02_eda.md))

## 전처리 — 2026-09-19 완료 ([docs/03_preprocessing.md](docs/03_preprocessing.md))

- [x] SVG 이미지 74장 래스터화 파이프라인 추가 (resvg-py; cairosvg는 로컬
      Windows에서 libcairo 부재로 실패해 대체 — 03_preprocessing.md 1-1절)
- [x] 손상된 PNG 1장(`0f11b24fae2a3a05.png`) 처리: iCCP 청크 CRC 손상만
      확인, 픽셀 데이터(IDAT) 손실 없음 → 해당 청크 제거 후 복구
      (사용자 확인 완료, 03_preprocessing.md 1-2절)
- [x] `scripts/validate_incoming_data.py`에 "파일은 있지만 열리지 않음"
      체크 추가 (`--processed-dir` 옵션, 이미지 디코딩 검증 + split 누출 검증)
- [x] train 2,400건 내 학습/검증(train/val) 분할 — page_url 단위
      GroupShuffleSplit + 근사 stratify, 누출 0건 확인
      (03_preprocessing.md 4절)
- [x] `HeuristicRoleClassifier`의 `kogl_marker=True → DECORATIVE` 규칙
      재검토 → ablation 결과 신호가 아닌 것으로 판단해 제거
      (`scripts/ablation_role_classifier.py`, 03_preprocessing.md 3절)
- [x] (추가 발견) `.jpg` 확장자인데 실제로는 AVIF인 레코드 4건 발견·정규화
      (유튜브 썸네일, 03_preprocessing.md 1-4절)

## 리팩토링 후보 (지금 안 함, 나중에)

- [ ] `link_dest` → `link_anchor_text`로 필드명 변경 (의미가 "링크 URL"이
      아니라 "링크의 표시 텍스트"로 확인됨, 2026-09-18). 지금은 데이터 도착
      직후 안정화가 우선이라 보류.

## 모델 선정 — 2026-09-20 완료 ([docs/04_model_selection.md](docs/04_model_selection.md))

- [x] Qwen2.5-VL-7B-Instruct(1순위) / VARCO-VISION-2.0-1.7B(2순위, 비교
      실험용) 확정, 라이선스 검토 완료(제약 없음, VARCO는 연구용 한정)
- [x] `configs/model.yaml`의 `base_model`/`ollama_model_name` 확정

## 5단계: 실험 착수 (다음 작업)

- [ ] 제로샷 베이스라인 평가: Qwen2.5-VL-7B-Instruct와
      VARCO-VISION-2.0-1.7B 둘 다 `scripts/eval_zeroshot.py`로 val
      520건(또는 별도 held-out)에 실행해 binary F1/macro-F1 산출,
      `data/raw/docs/베이스라인_20260917.md`(macro-F1 0.513/이진 F1
      0.687)와 비교
- [ ] `configs/prompts/` 신설: 04_model_selection.md 2-3절 템플릿
      실제 작성 — role 힌트/heading_path/패턴 플래그 포함 vs 미포함
      버전으로 ablation
- [ ] `HeuristicRoleClassifier`를 실 데이터로 검증 → 필요 시 학습 기반
      역할 분류기로 교체 (`src/alteye/role_classifier/`)
- [ ] `OllamaVLMJudge`(또는 HF 파이프라인 백엔드)를 실제로 구현해
      `ConsistencyJudge` 더미(`RandomJudge`) 교체
- [ ] `configs/qlora.yaml`의 `target_modules`를 Qwen2.5-VL 실제
      아키텍처에 맞게 채운 뒤 Colab/Kaggle QLoRA 노트북 작성
      (`notebooks/`)
- [ ] 클래스 불균형 대응 적용: 업샘플링, class-weighted loss, macro-F1
      기준 early stopping (03_preprocessing.md 5절 후보 중 선택)
- [ ] 소형(1.7B) vs 중형(7B) 모델의 소수 클래스별 macro-F1 비교로
      04_model_selection.md 2-2절 가설(작은 모델이 소수 클래스 신호에
      더 민감한지) 검증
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
