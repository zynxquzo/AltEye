# 04. 모델 선정 이유

**최종 수정일**: 2026-09-20
**상태**: 완료

전제 조건(변하지 않는 제약): QLoRA 파인튜닝은 **Colab/Kaggle 무료 T4
(VRAM 16GB)** 에서 돌린다(`configs/qlora.yaml` 주석, README "로컬 실행
가이드" 3절). 4bit 양자화를 써도 32B 이상급 모델은 학습은커녕 추론
배치도 어렵다고 보고, 이 문서의 후보는 처음부터 **7~14B 이하**로
좁혀서 비교한다. 대회 규정에 모델 라이선스 관련 별도 제약은 없음을
확인했다(사용자 확인, 2026-09-20).

## 1. 후보 비교표

| 후보 | 파라미터 | 한국어 지원 | 추론 속도(T4 기준 체감) | VRAM(QLoRA 4bit) | QLoRA 난이도 | 라이선스 |
|---|---|---|---|---|---|---|
| Qwen2-VL-7B-Instruct | 7B | 중~상 (다국어 사전학습, 한국어 벤치마크 공개 적음) | 보통 | ~8-9GB | 낮음(peft/trl 예제 풍부) | Apache 2.0 |
| **Qwen2.5-VL-7B-Instruct** | 7B | 상 (Qwen2.5 LLM 백본이 다국어/instruction-following 전반 개선, OCR·문서 이해 강화) | 보통 | ~8-9GB | 낮음(Qwen2-VL과 동일 계열, HF/Ollama 지원 성숙) | **Apache 2.0** |
| InternVL2.5-8B (internlm2_5-7b-chat 백본) | 8B | 중 (영어권 벤치마크 중심, 한국어 자체 평가 자료 적음) | 보통 | ~9-10GB | 중간(InternVL 자체 학습 스크립트, HF 생태계는 Qwen만큼 크지 않음) | **Apache 2.0**(internlm2 백본 기준) |
| InternVL2.5-4B(Qwen2.5-3B 백본) | 4B | 중 | 빠름 | ~6GB | 중간 | **불명확** — Qwen2.5-3B가 Qwen RESEARCH LICENSE라 InternVL 자체 MIT 표기와 충돌 이슈가 커뮤니티에서 제기됨(OpenGVLab/InternVL#900). 후보에서 제외 사유로 기록. |
| VARCO-VISION-2.0-14B (NCSOFT) | 14B | **최상** (한국어 문화 맥락·OCR 특화 튜닝, OpenCompass 동급 8위) | 느림(T4 QLoRA 빠듯) | ~12-13GB (여유 적음) | 높음(문서화·커뮤니티 지원이 Qwen 대비 적음) | **CC-BY-NC-4.0**[^varco-license] |
| VARCO-VISION-2.0-1.7B (NCSOFT, 경량) | 1.7B | **최상**(2.0-14B와 동일 학습 파이프라인, 한국어 특화) | 매우 빠름 | ~2-3GB (T4에 압도적으로 여유) | 낮음(모델 자체가 작아 4bit 없이도 가능) | **CC-BY-NC-4.0**[^varco-license] |

라이선스 검토 완료. Qwen2.5-VL-7B-Instruct는 Apache 2.0으로 제약이
없다. VARCO-VISION-2.0 계열은 커스텀 라이선스가 아니라 표준
**CC-BY-NC-4.0**(Creative Commons Attribution-NonCommercial 4.0)이며,
정확한 의미는 다음과 같다 — 자세한 근거는
[^varco-license] 참고.

- **"연구용 한정"의 정확한 의미**: CC-BY-NC-4.0은 "학습/파인튜닝은
  되지만 배포는 안 됨"처럼 **단계별로 나뉘는 라이선스가 아니다**.
  파인튜닝(Adapted Material 생성)과 공유/배포(Share) 둘 다
  허용하되, 그 전체가 **"주로 상업적 이익이나 금전적 보상을 목적으로
  하지 않을 것"**(NonCommercial 정의, 법조문 원문은 각주 참고)이라는
  단일 조건 하나로 묶여 있다. 즉 Qwen2.5-VL(Apache 2.0)과의 실질적
  차이는 "학습 단계 vs 배포 단계"가 아니라 **"상업적 목적 여부"**라는
  축 하나다.
- **비영리 대회 참가·결과물 공개**: 포함된다. 대회 출품, 코드/문서
  공개, 포트폴리오 게시는 금전적 보상이나 상업적 이익을 주된 목적으로
  하지 않으므로 CC-BY-NC-4.0 범위 안에 든다. 다만 모델 사용 시
  NCSOFT에 대한 **저작자표시(Attribution)**는 필요하다(대회 규정에
  모델 관련 제약이 없음을 확인했다는 전제, 09단계 데모/README에
  "NCSOFT VARCO-VISION-2.0 기반" 표기 추가 예정).
- **09단계 최종 서비스화(FastAPI+React 데모)와의 관계**: "실험/비교
  단계까지만 되고 서비스화 단계는 안 된다"는 식의 단계 구분은
  라이선스 조항에 없다. 09단계 데모가 **비상업·학술/포트폴리오
  목적**(광고·유료화·상업적 배포 없음)으로 유지되는 한 VARCO-VISION을
  써도 문제없다. 반대로 이 프로젝트를 상업 서비스로 전환하는 시점이
  오면 VARCO-VISION 계열 전체(파인튜닝 여부 무관)를 재검토해야 한다 —
  이 경우엔 Apache 2.0인 Qwen2.5-VL-7B-Instruct로 교체하는 것이
  안전하다.
- **Qwen2.5-VL-7B-Instruct(Apache 2.0)와의 실질적 차이**: Apache 2.0은
  상업적 이용·재배포·서비스화에 제약이 없고 저작자표시도 필수는
  아니다(NOTICE 유지 정도). CC-BY-NC-4.0은 상업적 목적이 전혀 없어야
  하고 저작자표시가 필수라는 점에서 더 제한적이다. 이 프로젝트(비상업
  대회)에서는 실질적 차이가 크지 않지만, 향후 상업화 옵션을 열어두고
  싶다면 Qwen2.5-VL이 더 안전한 선택이다 — 그래서 1순위로 Qwen2.5-VL을
  유지하고 VARCO-VISION은 어디까지나 "비교 실험용" 2순위로 둔다(3절).

[^varco-license]: 라이선스 태그는 NCSOFT/VARCO-VISION-2.0-14B,
    NCSOFT/VARCO-VISION-2.0-1.7B 모델 카드에 `cc-by-nc-4.0`으로
    명시되어 있다(Hugging Face, 2026-09-20 확인,
    https://huggingface.co/NCSOFT/VARCO-VISION-2.0-14B ,
    https://huggingface.co/NCSOFT/VARCO-VISION-2.0-1.7B). 모델
    카드 자체에는 별도 커스텀 조항 없이 CC-BY-NC-4.0 표준 라이선스를
    그대로 참조하고 있어, 전문은 Creative Commons 공식 법조문을
    따른다(https://creativecommons.org/licenses/by-nc/4.0/legalcode).
    핵심 정의(Section 1): "NonCommercial means not primarily intended
    for or directed towards commercial advantage or monetary
    compensation." 파생물 관련 조항(Section 2): 라이선스는
    "produce, reproduce, and Share Adapted Material for NonCommercial
    purposes only"를 허용한다 — 즉 파인튜닝(Adapted Material)과
    공유/배포(Share) 모두 허용 범위이며, 조건은 오직 "주된 목적이
    비상업적인가"이다. VARCO-VISION-14B(1.0) 모델도 동일하게
    cc-by-nc-4.0이 확인된다
    (https://huggingface.co/NCSOFT/VARCO-VISION-14B/blob/main/LICENSE.txt).

## 2. 이 문제 특성과의 적합성 판단

### 2-1. 왜 "비전 성능"보다 "한국어 언어 이해"가 우선인가

01_problem_definition.md와 02_eda.md·03_preprocessing.md를 관통하는
결론은 이 과제가 이미지 캡셔닝이 아니라 **(이미지, alt_text, 문맥) 3자
정합성 판정**이라는 것이다. 이걸 벤치마크 인용이 아니라 우리 데이터로
뒷받침하면:

- 02_eda.md 2절: alt_text 길이는 라벨과 무관하다. 즉 "얼마나 잘
  묘사했는가"(순수 캡셔닝 품질)가 판정 기준이 아니라 "이 alt가 이
  맥락에서 적절한 발화인가"를 판단해야 한다 — 이건 시각 인식보다
  국어 화용론(pragmatics)에 가깝다.
- 03_preprocessing.md 2-2절: 순수 텍스트 패턴(반복문자 81.8% 정밀도,
  파일명패턴 58.8% 정밀도)만으로도 상당수 부적절 사례가 갈린다. 즉
  모델이 풀어야 할 "어려운" 잔여 사례들(불충분형/장식오용형/무관형)도
  최종 판단은 "이 한국어 문장이 이 문맥에서 정보를 주는가"라는
  언어적 판단이지, 이미지 내 객체를 더 정확히 인식하는 문제가 아니다.
- 02_eda.md 4절: in_link(9.3% vs 0.9%)가 중복형을 가르는 핵심 신호다.
  이는 시각 정보가 아니라 **구조적 메타데이터**이므로, 좋은 VLM이란
  "이미지를 더 잘 보는 모델"이 아니라 "긴 한국어 instruction(이미지 +
  alt + heading_path + in_link 여부를 모두 프롬프트에 욱여넣은 형태)을
  정확히 따라가며 판단하는 모델"이다.

결론: 벤치마크상 COCO/VQA류 순수 비전 성능 1위 모델보다, 한국어
instruction-following이 검증된 모델(Qwen2.5-VL 계열, 또는 한국어
특화 VARCO-VISION)을 우선한다.

### 2-2. 클래스 불균형(최소 클래스 22건)과 모델 크기의 관계

02_eda.md 1절·03_preprocessing.md 4-3절에서 확인했듯 무의미형(22건)·
파일명형(26건)·장식오용형(26건)은 학습 데이터 전체의 1% 안팎이고,
페이지 단위 그룹 분할 특성상 val 표본도 매우 적다(무의미형 val 7건).
이 조건에서:

- **대형 모델(32B+) + 소수 데이터 파인튜닝**은 과적합보다는 오히려
  "그 클래스를 거의 못 봐서 항상 다수 클래스로 예측"하는 붕괴가 더
  큰 위험이다 — 파라미터 수가 문제가 아니라 gradient step 자체가
  적어서 생기는 문제이므로, 모델을 키운다고 해결되지 않는다.
- 반대로 LoRA 파인튜닝은 원래 파라미터의 극히 일부(r=16, 대상 모듈만)
  만 갱신하므로, 모델이 커질수록 오히려 업데이트되는 유효 파라미터
  비율은 작아져 **소수 클래스 신호가 기존 사전학습 분포에 묻힐
  위험**이 커진다. 이 데이터셋 규모(train 1,880건)에서는 7B급 정도의
  "중간 크기 + 강한 정규화(class-weighted loss, 03_preprocessing.md
  5절 후보)"가 78B급 "대형 + few-shot"보다 안전하다고 판단한다 —
  후자는애초 QLoRA로 파인튜닝할 VRAM 예산도 없다(1절 제약).
- 같은 이유로, VARCO-VISION-2.0-1.7B처럼 더 작은 모델도 함께 실험할
  가치가 있다: 파라미터가 작을수록 소수 클래스 22건짜리 gradient
  신호가 전체 가중치에서 차지하는 "상대적 영향력"이 커서, 오히려 작은
  데이터셋에 더 잘 적응할 수 있다는 가설을 5단계에서 검증한다(아래
  "다음 단계" 참고).

### 2-3. 구조적 신호(HeuristicRoleClassifier가 이미 잡아낸 것)를 VLM에 어떻게 넘길까

`HeuristicRoleClassifier`(03_preprocessing.md 3절)는 `in_link` +
`link_dest`만으로 role을 1차 분류한다. 이 신호와 heading_path 최상위
카테고리(03_preprocessing.md 2-3절, heading_path 없음 62.7% 부적절 vs
전체 32.7%)는 이미지 자체에서 재추출할 수 없는 정보이므로, VLM에는
**텍스트 프롬프트로 명시적으로 주입**해야 한다. 예:

```
[문맥]
페이지 제목: {page_title}
카테고리: {top_level_category 또는 "카테고리 없음"}
이 이미지는 링크 안에 있음: {in_link}
링크의 표시 텍스트: {link_dest 또는 "없음"}
주변 텍스트: {context_text}

[판정 대상]
alt 텍스트: "{alt_text_raw}"

위 alt 텍스트가 이 이미지·문맥에서 적절한지 7범주 중 하나로 판정하라.
```

- role(FUNCTIONAL/INFORMATIVE)은 `HeuristicRoleClassifier` 출력을
  프롬프트 앞단에 "이 이미지는 기능적(링크)/정보전달용으로
  추정됨"처럼 힌트로 제공하되, 최종 라벨은 VLM이 7범주 전체를 직접
  출력하게 한다(역할 분류가 100% 정확하지 않으므로 하드 게이팅은
  하지 않음 — 이미 03단계에서 kogl_marker 규칙처럼 부정확한 규칙을
  하드 게이트로 쓰면 역효과임을 확인했다).
- `has_filename_pattern`/`has_repeated_char_pattern`(03_preprocessing.md
  2-2절)은 정밀도가 100%가 아니므로(각 58.8%, 81.8%) 프롬프트에
  "규칙상 파일명 패턴으로 의심됨" 같은 보조 힌트로만 넣고, VLM이
  최종 판단을 내리게 한다.

## 3. 최종 추천

1. **1순위: Qwen2.5-VL-7B-Instruct** — Apache 2.0(제약 없음), T4
   QLoRA에 여유 있게 들어가는 VRAM, Qwen2-VL 대비 개선된 한국어/
   instruction-following, GGUF 변환 및 Ollama 배포(09단계 목표와
   직결) 생태계가 세 후보 중 가장 성숙하다. 2-1·2-2절 판단 기준을
   모두 충족하는 기본 베이스라인으로 채택한다.
2. **2순위(비교 실험용): VARCO-VISION-2.0-1.7B** — 한국어 특화
   학습으로 문화적 맥락 이해가 강점이고, 모델이 작아 2-2절의 "소수
   클래스 22건에 더 민감하게 반응할 수 있다"는 가설을 검증하기
   좋다. CC-BY-NC-4.0(비상업 목적 한정)이지만 대회 출품·비상업 데모는
   범위 안이라 문제 없음[^varco-license]. 5단계에서 Qwen2.5-VL-7B와
   나란히 제로샷·파인튜닝 성능을 비교하고, 09단계 데모에 포함할
   경우 NCSOFT 저작자표시를 남긴다.
3. InternVL2.5-8B(internlm2_5 백본)는 라이선스는 깨끗하지만 한국어
   자체 검증 자료가 두 후보 대비 부족하고 생태계 지원도 약해 이번
   1차 후보에서는 제외하되, Qwen2.5-VL 결과가 기대에 못 미칠 경우의
   백업 후보로 기록해 둔다.

## 4. configs/model.yaml 확정

```yaml
base_model: "Qwen/Qwen2.5-VL-7B-Instruct"
quantization: "q4_k_m"
ollama_model_name: "alteye-qwen25vl"
```

(실제 다운로드/실행은 하지 않음 — 설정값만 확정)

## 다음 단계로 넘기는 것 (→ 05_experiments.md)

- 베이스라인 제로샷 평가: Qwen2.5-VL-7B-Instruct, VARCO-VISION-2.0-1.7B
  두 후보 모두 제로샷으로 평가셋(train val 520건 또는 별도 held-out)에
  돌려 `data/raw/docs/베이스라인_20260917.md`의 macro-F1 0.513 / 이진
  F1 0.687과 비교(2026-10-13 대회 측이 기준선을 0.566 / 0.689로 갱신했다. 05_experiments.md 2-16절)
- `configs/prompts/`에 2-3절 프롬프트 템플릿 실제 작성(role 힌트,
  heading_path, 패턴 플래그 포함 버전 vs 미포함 버전 ablation)
- QLoRA `target_modules`를 Qwen2.5-VL 실제 아키텍처(q_proj/v_proj 등)에
  맞게 `configs/qlora.yaml`에 채움
- 소형(1.7B) vs 중형(7B) 모델의 소수 클래스 macro-F1 비교로 2-2절 가설
  검증
- AVIF 디코딩(03_preprocessing.md 1-4절)을 Qwen2.5-VL/VARCO-VISION
  실제 입력 파이프라인(HF processor 또는 Ollama)에서 재확인
