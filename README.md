# AltEye

**프로젝트명:** AltEye — 이미지·문맥 정합성 기반 한국어 alt 품질 판정 모델
**팀명:** AltEye (개인 참가)
**대회:** 2026 DATA·AI 분석 경진대회
**대회 일정:** 2026-09-15 ~ 2026-11-06

## 개요

이미지, alt 텍스트, 주변 문맥(페이지 제목·인접 텍스트·링크 여부)을 입력받아
alt 텍스트가 적절한지 판정하고, 부적절할 경우 유형(무의미형·파일명형·중복형·
장식오용형·불충분형·무관형)을 분류하는 한국어 멀티모달 분류 모델을 만든다.

핵심 난제: 같은 이미지라도 문맥(링크 안 vs 본문 삽화 vs 장식용)에 따라 정답
alt가 달라진다. 즉 이미지 캡셔닝이 아니라 **(이미지, alt, 문맥) 3자 정합성
판정** 문제다.

### 결과 요약 (2026-10-30)

| 항목 | 내용 |
|---|---|
| 최종 모델 | Qwen2.5-VL-7B-Instruct 4bit + LoRA(QLoRA, 클래스 가중 손실, exp_03) + 후처리 규칙 1개(imp_08) |
| 대회 리더보드 | **현재 최고(3모델 앙상블): 이진 0.7836 / macro 0.5368 / 종합 0.6602, 23팀 중 19위.** 이전 exp_04 + imp_08: 이진 F1 0.7500 / macro F1 0.4987 / 종합 0.6243, 19팀 중 18위. 이전 exp_03 + imp_08: 0.7775 / 0.4494 / 0.6134 (후처리 전 0.5691) |
| 내부 검증(520건) | 이진 0.765 / macro 0.618 (제로샷 0.481 / 0.091) |
| 핵심 발견 | 제로샷은 상수 예측기 수준, 파인튜닝으로 이진 F1 +0.27. 다만 검증의 macro F1이 평가 데이터에서 크게 낮아졌고(0.618 -> 0.367), 원인 하나가 학습에 없던 한 페이지 템플릿의 군집 오류였다 |
| 한계 | 장식오용형·중복형을 거의 못 잡음, 단일 seed, val이 소수 클래스를 대표하지 못함. 상세는 [docs/07_error_analysis.md](docs/07_error_analysis.md) |
| 서비스 | FastAPI `/v1/judge` + 데모 페이지, 건당 약 2.5~2.7초(T4). Kaggle T4 서버 실측: 평균 2.77초, 첫 요청 7.7초, 모델 로드 189초, 동시 요청은 직렬 처리 |

### 채택 접근: 2단계 파이프라인

1. **역할 분류 (1단계)** — `in_link` / `link_dest` / `heading_path` /
   `context_text`로 이미지가 기능적(링크) / 정보전달(본문 삽화) / 장식적
   무엇인지 먼저 판정한다. ([src/alteye/role_classifier](src/alteye/role_classifier))
2. **정합성 판정 (2단계)** — 역할별로 다른 평가 기준을 멀티모달 모델에
   입력해 7범주 중 하나를 최종 판정하고 판정 근거 1문장을 함께 생성한다.
   ([src/alteye/consistency](src/alteye/consistency))

베이스 모델은 **Qwen2.5-VL-7B-Instruct**로 확정했다(Apache 2.0, T4 QLoRA
가능, 로컬 GGUF/Ollama 서빙 가능 — 선정 근거는
[docs/04_model_selection.md](docs/04_model_selection.md) 참고).

## 디렉토리 구조

```
alteye/
├── data/                # 대회 원본·전처리 산출물 (git 미추적)
├── src/alteye/
│   ├── data/            # KoAltQ 스키마 + 로더
│   ├── labels/          # 7범주 라벨, 이진 접기 맵, 역할 enum
│   ├── preprocessing/   # 이미지 정규화/래스터화, 텍스트 정규화, 페이지 단위 분할
│   ├── role_classifier/ # 1단계: 이미지 역할 분류 (규칙 기반)
│   ├── consistency/     # 2단계: 프롬프트, 응답 파싱, 규칙 후처리(postprocess.py)
│   ├── models/          # 판정기 백엔드 (hf = 파인튜닝 모델, ollama, dummy)
│   ├── training/        # QLoRA 학습 루프, LoRA 설정, 클래스 가중치
│   ├── service/         # FastAPI 서버(app.py), 판정 엔진(engine.py), 데모 페이지
│   ├── metrics/         # 이진 F1 / macro F1 / 종합 점수
│   └── pipeline.py
├── scripts/             # 전처리, 학습(train_qlora), 추론(eval_zeroshot), 채점(score_predictions),
│                        # 제출 CSV(make_submission), 서버(serve), 분석·리포트 스크립트
├── configs/             # 모델, 학습(qlora*.yaml), 프롬프트, 고정 val 분할
├── notebooks/           # Kaggle 실행 노트북 (01~04), 커밋 실행용 생성 스크립트는 scripts/
├── experiments/         # 실험 ID별 설정(사전 등록 기준)·결과, 예측 파일, 제출 CSV
├── docs/                # 1~9단계 문서, report/(제출용 설명 문서·모델 매뉴얼)
├── submission/          # 대회 제출용 zip (문서자료, 모델자료)
├── tests/
├── requirements.txt
└── pyproject.toml
```

## 로컬 실행 가이드

### 1. 환경 설정

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### 2. 파이프라인 배선 확인 (더미 데이터, 데이터 도착 전에도 가능)

```bash
python scripts/eval_zeroshot.py --backend dummy --n-dummy 20
pytest
```

### 3. 학습 → 추론 → 서비스 (실제로 한 흐름)

1. **학습(Kaggle 무료 T4)**: `notebooks/03_class_weight_commit_run.ipynb`를 Save & Run All(커밋 실행)로 실행.
   약 4~5시간, 결과 어댑터는 노트북 Output의 `checkpoints/checkpoint-470`.
2. **평가 데이터 추론과 제출 CSV**: `notebooks/04_test_inference.ipynb`. 후처리는
   `scripts/apply_rules_to_predictions.py --rules numbered_prefix`, CSV 검증·생성은 `scripts/make_submission.py`.
3. **서비스**: `pip install fastapi uvicorn python-multipart`, 이어서
   `python scripts/serve.py --backend hf --adapter-path <어댑터 폴더>`(CUDA GPU 필요).
   모델 없이 배선만 보려면 `--backend dummy`. 자세한 내용은 [docs/09_deployment.md](docs/09_deployment.md).

> 처음 계획했던 GGUF 변환 + Ollama 로컬(GPU 없는) 추론은 수행하지 않았다. 4bit QLoRA 어댑터를 그대로 쓰는 경로로 대체했고,
> 로컬 CPU에서는 7B 모델 추론이 건당 수 분이라 현실적이지 않았다(05 문서).

## 데이터 (KoAltQ)

2026-09-18 데이터 도착 완료 (`data.zip`, 대회 측 배포). 실제 데이터는
`.gitignore`로 커밋 제외되며 로컬 `data/raw/`에만 존재한다.

- 학습 2,400쌍 (`data/raw/train/`, 라벨 포함) + 평가 600쌍
  (`data/raw/test/`, 라벨 없음, 제출용) — 원본 3,000쌍을 80:20으로 분할
- 이미지(PNG/JPG/GIF/SVG 등, 일부는 `.do`/`.es`/`.php` 확장자로 저장된
  서버 스크립트 경로) + 메타데이터(JSON Lines/CSV)
- 스키마: `record_id`, `page_url`, `image_file`/`image_url`, `alt_text`,
  `page_title`, `context_text`(최대 500자), `in_link`, `link_dest`(링크의
  표시 텍스트, URL 아님), `heading_path`(`" > "` 브레드크럼 문자열 →
  `list[str]`로 파싱, 원본은 `heading_path_raw`), `kogl_marker`, `label`(7범주)
- 자세한 필드 정의: [src/alteye/data/schema.py](src/alteye/data/schema.py)
- 검증: `python scripts/validate_incoming_data.py --metadata data/raw/train/records.jsonl`
  (스키마 검증, 이미지 존재 여부, 라벨 분포 리포트). 전처리 이후에는
  `--processed-dir data/processed/train`을 추가하면 이미지 디코딩 성공 여부와
  train/val page_url 누출 여부도 함께 검증한다.
- EDA: [docs/02_eda.md](docs/02_eda.md), [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb)
- 전처리: `python scripts/preprocess_data.py --split train` (SVG 래스터화,
  손상 이미지 복구, 확장자 정규화, page 단위 train/val 분할) —
  [docs/03_preprocessing.md](docs/03_preprocessing.md) 참고

## 평가

- 이진 F1(적절/부적절) + 7범주 macro-F1 가중 합산 (가중치는 공식 규정
  발표 전까지 자리 표시값 0.5/0.5, [src/alteye/metrics/scoring.py](src/alteye/metrics/scoring.py) 참고)
- 목표: 제로샷 VLM 베이스라인 상회 (평가셋 기준 macro-F1 0.566 / 이진 F1
  0.689, `data/raw/docs/베이스라인_20261013.md` 참고. 2026-10-13 갱신, 이전 0.513 / 0.687)
- 사람 라벨러 간 일치율(Cohen's κ ≈ 0.75)이 성능 상한

## 진행 상황

9단계 파이프라인 기준 (자세한 문서는 [docs/](docs/)):

| 단계 | 상태 | 비고 |
|---|---|---|
| 1. 문제 정의 | 완료 | [docs/01_problem_definition.md](docs/01_problem_definition.md) — 문제·난점·기존 방법의 한계·성공 기준·변경 이력(2026-10-30 소급 작성) |
| 2. 데이터 분석(EDA) | 진행중 | [docs/02_eda.md](docs/02_eda.md) 1차 완료 |
| 3. 전처리 | 완료(데이터 업데이트 2회 대응 v1.0→v1.1: val 분할 고정, 2026-10-27) | [docs/03_preprocessing.md](docs/03_preprocessing.md) — 이미지 정규화(SVG/AVIF/손상 PNG), 텍스트 패턴 피처, page 단위 train/val 분할 |
| 4. 모델 선정 이유 | 완료 | [docs/04_model_selection.md](docs/04_model_selection.md) — Qwen2.5-VL-7B-Instruct 확정(`configs/model.yaml`), VARCO-VISION-2.0-1.7B 비교 실험용 2순위 |
| 5. 실험 | 진행중 | [docs/05_experiments.md](docs/05_experiments.md) — 프롬프트/백엔드/파싱 구현 완료. 로컬 CPU 스모크 테스트로 파이프라인 검증(1건 353.6초, 정답 일치) 완료, 520건 전체 제로샷 평가(exp_00/01)와 QLoRA(exp_02/03)는 전부 **Kaggle Notebook** GPU(`notebooks/`)로 실행 — exp_02는 사용자 승인 대기. Kaggle 데이터 경로(`alteye-data`, CSV 전용) 정비 완료(2026-09-24). Kaggle 1차 실행 대형 이미지 OOM → 768px 상한 등 조치(2026-09-26). 2차 실행이 53번째 레코드에서 다시 OOM + val 52건 전부 "무의미형" 편향 발생 → JSON 파싱 그리디 매칭 버그 수정 + 원본 응답 로깅/디버그 이미지 저장/`--reload-every` 추가, 노트북 3-2절(60건 진단) 신설(2026-09-26). 원인 확정: `page_title` 스크레이핑 잔재(2.4만~4.4만자) → 프롬프트 정리 필터로 해결, 60건 진단 통과. **exp_00 제로샷 완료(2026-10-08): Qwen2.5-VL-7B binary F1 0.478 / macro F1 0.091, VARCO-1.7B 0.491 / 0.095** (둘 다 "전부 부적절" 상수 예측기 0.497 수준). 후속 문제 해결: alt 6,119자 1건 → alt 500자 제한, VARCO `lm_head` 미연결 → 조건부 tie 수정. **exp_01 문맥 ablation 완료(가설 반증: 문맥 제거 시 macro F1 0.091→0.117)**. exp_02 QLoRA는 사용자 승인(2026-10-27) 후 구현·로컬 검증 완료(압축 프롬프트, 512px, 재개 가능한 학습 루프), Kaggle 벤치마크 완료(2026-10-28: step 26.8초, VRAM 9.0/14.6GiB, 2 epoch 약 3.5시간), **exp_02 QLoRA 완료(2026-10-29): binary F1 0.752 / macro F1 0.556, 사전 기준 4개 모두 충족**(중복형·장식오용형은 F1 0). 대화형 세션 소실 후 커밋 실행(02b)으로 재학습 **exp_03 클래스 가중 손실 완료(2026-10-29): binary 0.765 / macro 0.618, 사전 기준 4개 충족** |
| 6. 성능 비교 | 진행중 | [docs/06_results_comparison.md](docs/06_results_comparison.md) — Qwen·VARCO 제로샷 + exp_01 문맥 ablation 결과·오분류 패턴 기록, exp_02(binary 0.752 / macro 0.556), exp_03(0.765 / 0.618) 결과 반영 |
| 7. 오류 분석 | 진행중 | [docs/07_error_analysis.md](docs/07_error_analysis.md) — exp_00 기준 8개 오류 유형 × 3사례, 정량 패턴(빈 alt 79% 적절/21% 불충분형 등), 8단계 가설 H1~H6. exp_01 결과로 보강 예정 |
| 8. 개선 | 진행중 | [docs/08_improvements.md](docs/08_improvements.md) — imp_02(빈 alt 라벨 보정)·imp_03(파일명 규칙) 오프라인 결과 나옴(둘 다 val 한정 효과, 근거·한계 명시), imp_01(빈 alt 설명 프롬프트)은 실행 결과 실패(빈 alt 147건에서 적절 예측 0→2건)로 채택 안 함. imp_04(시스템 프롬프트를 가이드라인 v1.1로 갱신)는 실행 결과 부분 채택(사전 기준 4개 중 2개: macro 0.091→0.106, 단 빈 alt 적절 6/103·무관형 16건 미해결). imp_05(중복형 구조 규칙)는 exp_02 예측에 적용했으나 val에서 0건 발동해 기각(규칙 근거가 2개 페이지 클러스터), exp_03(클래스 가중 손실)은 실행 완료·채택(macro F1 0.556→0.618, 중복형 F1 0→0.571, 대가로 무의미형 F1 0.933→0.483) |
| 9. 최종 서비스화 | 진행중 | [docs/09_deployment.md](docs/09_deployment.md) — FastAPI `POST /v1/judge` + 데모 페이지(`scripts/serve.py`), 실패 처리 표, 테스트 15건 통과(2026-10-29). 지연시간은 T4 평가 실측 평균 약 2.5초/건. 리더보드 제출용 `notebooks/04_test_inference.ipynb`와 `scripts/make_submission.py` 준비 완료. test 600건 추론 완료(2026-10-30, `experiments/test_submission/submission_exp03.csv`). 제출 CSV 채점 완료. **리더보드(2026-10-30): 이진 0.7716 / macro 0.3667 / 종합 0.5691, 11팀 중 9위**(대회 베이스라인 종합 0.627 미달, macro가 val 0.618에서 하락). imp_07 사이트별 분해 완료(test 파일명형 예측 29건이 한 페이지, 20건이 가이드라인 위반 추정). imp_08(번호 접두 파일명형 규칙) 채택: 리더보드 종합 0.5691→0.6134(이진 0.7775 / macro 0.4494), 9위 유지. **제출 완료(2026-10-30): CSV(imp_08), 문서자료 zip, 모델자료 zip.** imp_09(가이드라인 규칙 추가 탐색)는 채택 규칙 없음으로 종료. 서버 후처리 옵션·README·TODO 정리, GPU 서버 실측 완료(Kaggle T4, 노트북 05). exp_04(train+val 재학습) 채택: **리더보드 이진 0.7500 / macro 0.4987 / 종합 0.6243, 19팀 중 18위** (`experiments/test_submission/submission_exp04_imp08.csv`, 이진 -0.028 / macro +0.049). 제출 자료(모델·문서 zip)를 exp_04 기준으로 갱신함. exp_05(seed 앙상블: exp_03 + exp_04 + seed 7 재학습의 다수결) **채택: 3모델 다수결 앙상블 리더보드 이진 0.7836 / macro 0.5368 / 종합 0.6602, 23팀 중 19위** (`experiments/test_submission/submission_ensemble_exp03_04_05.csv`, 대회 baseline 0.627 초과). 모델자료 zip은 어댑터 3개 + 앙상블 절차 매뉴얼로 재구성함. **미완**: 실모델 화면 스크린샷 |

데이터 도착 후 할 일과 주차별 로드맵은 [TODO.md](TODO.md) 참고.
