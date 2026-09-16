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

### 채택 접근: 2단계 파이프라인

1. **역할 분류 (1단계)** — `in_link` / `link_dest` / `heading_path` /
   `context_text`로 이미지가 기능적(링크) / 정보전달(본문 삽화) / 장식적
   무엇인지 먼저 판정한다. ([src/alteye/role_classifier](src/alteye/role_classifier))
2. **정합성 판정 (2단계)** — 역할별로 다른 평가 기준을 멀티모달 모델에
   입력해 7범주 중 하나를 최종 판정하고 판정 근거 1문장을 함께 생성한다.
   ([src/alteye/consistency](src/alteye/consistency))

베이스 모델은 오픈소스 VLM(Qwen2-VL, InternVL 계열 등) 중 로컬 GGUF 서빙이
가능한 모델을 우선 후보로 검토 중이며, 아직 확정되지 않았다.

## 디렉토리 구조

```
alteye/
├── data/
│   ├── raw/            # 대회 측 원본 데이터 (git 미추적, 도착 시 배치)
│   ├── sample/          # 샘플 299쌍
│   └── processed/       # 전처리/분할 산출물
├── src/alteye/
│   ├── data/            # KoAltQ 스키마 + 로더 (schema.py, loader.py)
│   ├── labels/          # 7범주 라벨 enum, 이진 접기 맵, 역할 enum
│   ├── role_classifier/ # 1단계: 이미지 역할 분류 (base + heuristic 베이스라인)
│   ├── consistency/     # 2단계: (이미지, alt, 문맥) 정합성 판정 인터페이스
│   ├── models/          # 판정기 백엔드 (dummy, Ollama VLM 자리 표시)
│   ├── metrics/         # 이진 F1 / 7범주 macro-F1 계산
│   └── pipeline.py       # 1단계 -> 2단계 오케스트레이션
├── scripts/
│   └── eval_zeroshot.py # 제로샷 베이스라인 평가 (백엔드 교체 가능)
├── configs/              # model.yaml, qlora.yaml (자리 표시, 값 미확정)
├── notebooks/            # Colab/Kaggle 학습 노트북 (데이터 도착 후 작성)
├── tests/                # 더미 데이터 기반 단위 테스트
├── requirements.txt
├── pyproject.toml
└── TODO.md               # 데이터 도착 후 할 일 + 주차별 로드맵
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

### 3. 실제 학습 → 로컬 추론 흐름 (데이터 도착 후)

1. **Colab/Kaggle (무료 T4 GPU)**: `notebooks/`에서 QLoRA로 파인튜닝
   (peft + bitsandbytes + trl). 별도 유료 GPU 서버는 사용하지 않는다.
2. **GGUF 변환**: 파인튜닝된 어댑터를 병합 후 GGUF로 양자화.
3. **Ollama 등록**: `ollama create alteye-<model> -f Modelfile`로 로컬에
   등록해 GPU 없이도 로컬 노트북에서 재현 가능하게 한다.
4. **평가**: `python scripts/eval_zeroshot.py --backend ollama --model
   alteye-<model> --metadata data/raw/metadata.jsonl --labels
   data/raw/labels.csv`

## 데이터 (KoAltQ, 가칭)

- 이미지(PNG/JPG) + 메타데이터(JSON Lines) + 라벨(CSV)
- 샘플 299쌍(~36MB), 전체 3,000쌍
- 스키마: `record_id`, `image_file`/`image_url`, `alt_text`, `page_title`,
  `context_text`(최대 500자), `in_link`, `link_dest`, `heading_path`,
  `kogl_marker`, `label`(7범주)
- 자세한 필드 정의: [src/alteye/data/schema.py](src/alteye/data/schema.py)

## 평가

- 이진 F1(적절/부적절) + 7범주 macro-F1 가중 합산 (가중치는 공식 규정
  발표 전까지 자리 표시값 0.5/0.5, [src/alteye/metrics/scoring.py](src/alteye/metrics/scoring.py) 참고)
- 목표: 제로샷 VLM 베이스라인 상회
- 사람 라벨러 간 일치율(Cohen's κ ≈ 0.75)이 성능 상한

## 진행 상황

데이터 도착 후 할 일과 주차별 로드맵은 [TODO.md](TODO.md) 참고.
