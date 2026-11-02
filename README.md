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

### 결과 요약 (2026-11-02, 최종)

| 항목 | 내용 |
|---|---|
| 최종 모델 | Qwen2.5-VL-7B-Instruct 4bit + LoRA(QLoRA, 클래스 가중 손실) 어댑터 3개(exp_03, exp_04, exp_05)의 **레코드별 다수결 앙상블** + 후처리 규칙 1개(imp_08). exp_04와 exp_05는 검증 520건까지 합친 2,400건으로 학습, exp_05는 exp_04와 seed만 다름 |
| 대회 리더보드 | **이진 F1 0.7836 / macro F1 0.5368 / 종합 0.6602, 23팀 중 19위** (대회 제로샷 베이스라인 종합 0.627 초과, 1위 0.8892) |
| 리더보드 추이 | exp_03 0.5691 → +imp_08 0.6134 → exp_04(train+val 재학습) 0.6243 → 3모델 앙상블 0.6602 (이진 / macro: 0.7775 / 0.4494 → 0.7500 / 0.4987 → 0.7836 / 0.5368) |
| 내부 검증(520건, exp_03 기준) | 이진 0.765 / macro 0.618 (제로샷 0.481 / 0.091). exp_04·exp_05는 검증을 학습에 썼으므로 검증 점수가 없다 |
| 핵심 발견 | 제로샷은 상수 예측기 수준, 파인튜닝으로 이진 F1 +0.27. 다만 검증의 macro F1이 평가 데이터에서 크게 낮아졌고(0.618 → 0.367), 원인 하나가 학습에 없던 한 페이지 템플릿의 군집 오류였다(imp_08로 교정) |
| 한계 | macro F1(0.5368)이 베이스라인(0.566)에 못 미침. 장식오용형·중복형 등 소수 클래스가 약함. 단일 제출이라 앙상블 향상(+0.036)을 우연과 구분할 수 없음. 상위권(이진 0.87~0.94)과 격차가 큼. 상세는 [docs/07_error_analysis.md](docs/07_error_analysis.md) |
| 서비스 | FastAPI `/v1/judge` + 데모 페이지(어댑터 1개 서빙, 앙상블 서빙은 미구현). Kaggle T4 실측: 평균 2.77초, 첫 요청 7.7초, 모델 로드 189초, 동시 요청은 직렬 처리 |
| 제출물 | 결과 CSV(`experiments/test_submission/submission_ensemble_exp03_04_05.csv`), 모델자료 zip(어댑터 3개 + 절차 매뉴얼), 문서자료 zip — 모두 제출 완료 |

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
├── notebooks/           # Kaggle 실행 노트북 (01~07), 커밋 실행용 생성 스크립트는 scripts/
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

### 3. 학습 → 추론 → 앙상블 → 서비스 (실제로 한 흐름)

1. **학습(Kaggle 무료 T4)**: 어댑터마다 노트북을 Save & Run All(커밋 실행)로 실행한다. 각 약 4~5시간.
   - exp_03: `notebooks/03_class_weight_commit_run.ipynb` (학습 1,880건, 470스텝)
   - exp_04: `notebooks/06_full_data_commit_run.ipynb` (학습+검증 2,400건, 600스텝, test 추론과 제출 CSV까지)
   - exp_05: `notebooks/07_seed_member_commit_run.ipynb` (exp_04와 seed만 다름)
2. **평가 데이터 추론과 구성원 CSV**: exp_03은 `notebooks/04_test_inference.ipynb`, exp_04·exp_05는 위 노트북이 직접 만든다. 후처리는
   `scripts/apply_rules_to_predictions.py --rules numbered_prefix`, CSV 검증·생성은 `scripts/make_submission.py`.
3. **앙상블**: `python scripts/ensemble_vote.py --inputs submission_exp04_imp08.csv submission_exp03_imp08.csv submission_exp05_imp08.csv --out submission_ensemble.csv`
   (2표 이상 라벨, 모두 다르면 첫 입력 라벨). 최종 제출본은 이 결과다.
4. **서비스(어댑터 1개)**: `pip install fastapi uvicorn python-multipart`, 이어서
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

- 종합 점수 = 0.5 × 이진 F1(적절/부적절) + 0.5 × 7범주 macro-F1 ([src/alteye/metrics/scoring.py](src/alteye/metrics/scoring.py) 참고)
- 목표: 제로샷 VLM 베이스라인 상회 (평가셋 기준 macro-F1 0.566 / 이진 F1
  0.689 / 종합 0.627, `data/raw/docs/베이스라인_20261013.md` 참고). **결과: 종합 0.6602와 이진 F1 0.7836은 상회, macro-F1 0.5368은 미달**
- 사람 라벨러 간 일치율(Cohen's κ ≈ 0.75)이 성능 상한

## 진행 상황

9단계 파이프라인 기준 (자세한 문서는 [docs/](docs/)):

| 단계 | 상태 | 비고 |
|---|---|---|
| 1. 문제 정의 | 완료 | [docs/01_problem_definition.md](docs/01_problem_definition.md) — 문제·난점·기존 방법의 한계·성공 기준·변경 이력(2026-10-30 소급 작성) |
| 2. 데이터 분석(EDA) | 완료(1차) | [docs/02_eda.md](docs/02_eda.md) — 1차 분석 후 오류 분석(07)과 사이트별 분해에서 추가 분석 수행 |
| 3. 전처리 | 완료(데이터 업데이트 2회 대응 v1.0→v1.1: val 분할 고정, 2026-10-27) | [docs/03_preprocessing.md](docs/03_preprocessing.md) — 이미지 정규화(SVG/AVIF/손상 PNG), 텍스트 패턴 피처, page 단위 train/val 분할 |
| 4. 모델 선정 이유 | 완료 | [docs/04_model_selection.md](docs/04_model_selection.md) — Qwen2.5-VL-7B-Instruct 확정(`configs/model.yaml`), VARCO-VISION-2.0-1.7B 비교 실험용 2순위 |
| 5. 실험 | **완료** | [docs/05_experiments.md](docs/05_experiments.md) — 제로샷(exp_00/01), QLoRA(exp_02), 클래스 가중 손실(exp_03), train+val 재학습(exp_04), seed 앙상블(exp_05). 모든 실험을 ID·가설·설정·사전 등록 기준·결과로 기록. 학습·추론은 Kaggle T4 |
| 6. 성능 비교 | **완료** | [docs/06_results_comparison.md](docs/06_results_comparison.md) — 제로샷 대비 모든 실험·제출을 한 표로 누적. 리더보드 종합 0.5691 → 0.6134 → 0.6243 → 0.6602, 인과/우연 구분의 한계를 함께 기록 |
| 7. 오류 분석 | **완료** | [docs/07_error_analysis.md](docs/07_error_analysis.md) — 유형별 오분류 사례와 가설 H1~H17, 리더보드 macro F1 하락 분석(사이트별 분해, 한 페이지 템플릿 외삽 오류). 평가 데이터 라벨별 F1은 정답이 없어 알 수 없음 |
| 8. 개선 | **완료** | [docs/08_improvements.md](docs/08_improvements.md) — imp_01~09(성공·실패 모두 기록)와 exp_03~05. 채택: 클래스 가중 손실, 번호 접두 규칙(imp_08), train+val 재학습, 3모델 앙상블. 기각: 빈 alt 프롬프트(imp_01), 중복형 구조 규칙(imp_05), 가이드라인 규칙 추가 탐색(imp_09) |
| 9. 최종 서비스화 | **완료** | [docs/09_deployment.md](docs/09_deployment.md) — FastAPI `POST /v1/judge` + 데모 페이지, 실패 처리 표, Kaggle T4 서버 실측, 결과 CSV·모델자료 zip·문서자료 zip 제출 완료. **최종 리더보드: 이진 0.7836 / macro 0.5368 / 종합 0.6602, 23팀 중 19위.** 미수행: 실모델 화면 스크린샷, 앙상블 서빙 |

데이터 도착 후 할 일과 주차별 로드맵은 [TODO.md](TODO.md) 참고.
