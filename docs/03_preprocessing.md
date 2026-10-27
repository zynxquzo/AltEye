# 03. 전처리

**최종 수정일**: 2026-10-27
**상태**: 완료 (이미지 정규화, 텍스트 정규화/패턴 피처, HeuristicRoleClassifier
재검토, train/val 분할까지 1차 완료. 클래스 불균형 대응은 후속 단계로 이관)

대상 데이터: `data/raw/train/records.jsonl`(2,400건, 라벨 포함),
`data/raw/test/records.jsonl`(600건, 라벨 없음). 구현 코드는
[`src/alteye/preprocessing/`](../src/alteye/preprocessing), 실행 스크립트는
[`scripts/preprocess_data.py`](../scripts/preprocess_data.py)와
[`scripts/ablation_role_classifier.py`](../scripts/ablation_role_classifier.py)에
있다. 전처리 산출물은 `data/processed/<split>/`에 쌓이며 `.gitignore`로
커밋 제외된다(용량 문제로 원본도 그렇듯 동일 원칙 적용).

## 1. 이미지 전처리

### 1-1. SVG 74장 래스터화 — resvg-py 선택 이유

02_eda.md 3절에서 Pillow가 벡터 포맷을 지원하지 않아 SVG 74장이 열기
실패로 잡혔다. 처음 검토한 후보는 요청에 명시된 cairosvg였지만, 실제
설치 후 실행해 보니 로컬 개발 환경(Windows)에서 다음 오류로 즉시
실패했다:

```
OSError: no library called "cairo-2" was found
```

cairosvg는 GTK 계열 네이티브 라이브러리(libcairo)에 의존하는데, Windows에
기본으로 없고 별도 GTK 런타임 설치가 필요하다. 학습은 Colab/Kaggle(Linux)
에서 하지만, 로컬 검증·데모 실행(README "로컬 실행 가이드" 3절)까지 동일
코드 경로로 동작해야 한다는 원칙에 따라, 네이티브 의존성이 없는
**resvg-py**(Rust로 빌드된 self-contained prebuilt wheel)로 결정했다.
SVG 74장 전수 래스터화 테스트에서 실패 0건, PNG로 정상 디코딩까지
확인했다(`scripts/preprocess_data.py` 실행 결과: `rasterized: 74건`).

### 1-2. 손상 PNG 1장(`0f11b24fae2a3a05.png`) — 원인 확인 및 복구

PNG 청크 구조를 직접 파싱해 원인을 특정했다:

| 청크 | 길이 | CRC |
|---|---|---|
| IHDR (538×170, RGBA) | 13 | 정상 |
| zTXt, iTXt, bKGD, pHYs, tIME | - | 정상 |
| **iCCP (ICC 컬러 프로필)** | 388 | **불일치** |
| IDAT ×3 (실제 픽셀 데이터) | 20,914 | 정상 |
| IEND | 0 | 정상 |

파일은 트렁케이트(잘림)되지 않았다(마지막 바이트까지 IEND로 정확히
끝남). PNG 청크 타입의 첫 글자가 대문자면 critical(IHDR/PLTE/IDAT/IEND,
디코딩 필수), 소문자면 ancillary(iCCP/tEXt/pHYs 등, 없어도 디코딩 가능한
메타데이터)다. 손상된 iCCP는 ancillary이고 IDAT(픽셀 데이터)는 CRC까지
멀쩡했으므로, iCCP 청크만 제거하면 픽셀 손실 없이 복구될 것으로 판단해
실제로 제거해 봤더니 538×170 RGBA로 정상 디코딩됨을 확인했다.

**처리 방식(2026-09-19 사용자 확인 완료)**: iCCP 청크 제거 후 복구.
컬러 프로필 정보만 사라지고(색 표현이 sRGB 기본값으로 처리됨) 픽셀
데이터는 손실 없음. `image_io.strip_bad_crc_ancillary_chunks()`가 PNG
전체에 일반화된 형태로 구현되어 있다 — 이 파일 하나에 하드코딩하지 않고,
critical 청크는 절대 건드리지 않고 CRC가 깨진 ancillary 청크만 제거하는
일반 로직이므로 향후 유사 손상 파일에도 재사용 가능하다.

### 1-3. 확장자 없음/`.do`/`.es`/`.php` 정규화 — 매직바이트 판별

396건(확장자 없음 82 + `.do` 267 + `.es` 38 + `.php` 9)이 서버 스크립트
경로를 그대로 파일명으로 쓰고 있었다. `image_io.sniff_image_format()`으로
전수 검사한 결과 전부 PNG 또는 JPG로 판별됐다(확장자 없음: jpg 72/png 10,
`.do`: png 149/jpg 118, `.es`: jpg 38, `.php`: jpg 9). 매직바이트 기반으로
표준 확장자(`.png`/`.jpg`)를 부여해 `data/processed/<split>/images/`에
`<record_id>.<ext>`로 저장한다.

### 1-4. 추가로 발견한 문제: AVIF 4건 (`.jpg`로 위장)

02_eda.md에는 없던 문제를 전처리 구현 중 발견했다. `scripts/preprocess_data.py`
1차 실행에서 `.jpg` 확장자인데 매직바이트가 어느 것과도 안 맞는 4건이
나왔다 — 확인해보니 전부 `i.ytimg.com`(유튜브 썸네일) 출처이고 실제
포맷은 **AVIF**(ISOBMFF 컨테이너, `ftyp` 박스에 `avif` 브랜드)였다. 이
4건은 Pillow 12.1(현재 프로젝트 환경)이 네이티브로 디코딩 가능해서
02_eda.md의 Pillow 오픈 테스트에서는 실패로 안 잡혔었다(그래서 02_eda.md
3절의 "열기 실패 75건"에는 포함되지 않음 — EDA 당시엔 문제로 드러나지
않았던 케이스). `sniff_image_format()`에 AVIF 시그니처 판별을 추가하고
표준 확장자 `.avif`로 정규화했다. 이후 버전의 Pillow나 배포 환경에
libavif가 없을 수도 있으므로, 4단계(모델 선정) 이후 실제 VLM 입력
파이프라인에서 AVIF 디코딩 가능 여부를 재확인할 필요가 있다.

### 1-5. 전체 처리 결과

`scripts/preprocess_data.py --split train` 실행 결과 (2,400건):

| 상태 | 건수 | 비율 |
|---|---|---|
| ok (원본 그대로 디코딩 성공) | 2,325 | 96.9% |
| rasterized (SVG → PNG) | 74 | 3.1% |
| repaired (손상 청크 제거 후 복구) | 1 | 0.04% |
| failed | 0 | 0% |

`--split test`(600건)도 동일하게 ok 590 + rasterized 10, 실패 0건.
**전체 3,000건 중 이미지 처리 실패 0건**을 검증 스크립트로 확인했다
(`scripts/validate_incoming_data.py --processed-dir ...`의 `[이미지
디코딩 검증]` 항목).

## 2. 텍스트 전처리

### 2-1. alt_text 정규화

`preprocessing/text.py: normalize_alt_text()` — 유니코드 NFC 정규화 +
연속 공백 압축 + 앞뒤 공백 제거만 수행한다. **02_eda.md 2절에서 길이와
라벨이 무관함을 확인했으므로 길이 기반 필터링(예: 짧은 alt 제외)은
전혀 하지 않는다.** 원본 alt_text는 `alt_text_raw`로 그대로 보존하고,
정규화 결과는 `alt_text_normalized`로 별도 필드에 저장해 원본 손실 없이
둘 다 이후 단계에서 쓸 수 있게 했다. 2,400건 중 246건(10.25%)이
정규화로 실제 값이 바뀌었다(공백/유니코드 정규화 대상).

### 2-2. 패턴 기반 이상 탐지 (길이 대신)

02_eda.md 5절에서 지목한 두 패턴을 정규식으로 구현하고, 실데이터로
정밀도를 확인했다.

**`has_filename_pattern`** (확장자 포함 또는 `코드_번호` 형태): 34건
플래그, 그중 파일명형 20건(58.8%), 불충분형 8건(23.5%), 적절 6건
(17.6%). 파일명형 전체(26건)의 77%를 이 정규식 하나로 포착 — 가이드라인
문서가 "판별이 기계적인 유형"이라고 명시한 것과 일치한다(02_eda.md 5절).

**`has_repeated_char_pattern`** (동일 문자 4회 이상 연속, 또는 전체가
단일 문자): 22건 플래그, 그중 불충분형 11건(50.0%), 무의미형 7건
(31.8%) — 합쳐서 81.8%가 "부적절" 계열. 무의미형 전체(22건)의 32%를
포착.

두 플래그 모두 4단계(모델 선정)에서 규정할 하이브리드 전략의 "정규식
기반 사전 필터" 후보로 쓸 수 있음을 확인했다(02_eda.md 5절 시사점과
일치). 다만 100% 정밀도는 아니므로(예: nonempty에도 적절 케이스 존재)
최종 판정을 대체하는 하드 필터가 아니라, VLM 입력 전 우선순위 신호
또는 앙상블 피처로 쓸 것을 권장한다 — 4단계에서 결정.

### 2-3. heading_path 최상위 카테고리 파생 피처

`top_level_category()` — 이미 파싱된 `heading_path`(list[str])의 첫
항목만 추출한다. 실데이터로 유용성을 확인했다: 고유 카테고리 192개로
매우 sparse하지만(대부분 한 페이지짜리 사이트 구조), **`heading_path`가
아예 없는 레코드(482건, 20.1%)의 부적절 비율이 62.7%로 전체 평균
32.7%의 거의 2배**다. heading_path 유무 자체가 강한 신호이므로, 파생
피처로 채택하고 `records_processed.jsonl`의 `top_level_category`
필드(값 없으면 `null`)로 저장한다. 카테고리별 부적절 비율도 0%~62%로
편차가 커서(예: `'대구시 운영서비스'` 0% vs `'유성구청'` 61.8%), 사이트/
페이지 유형이 라벨과 연관됨을 시사한다 — 4단계에서 피처로 검토.

## 3. HeuristicRoleClassifier 재검토

`scripts/ablation_role_classifier.py`로 검증했다. 이 데이터셋에는
ImageRole(functional/informative/decorative) 자체의 정답 라벨이 없으므로,
가이드라인 규칙을 그대로 프록시로 삼아(FUNCTIONAL: 링크 텍스트에 이미
있는 내용이면 중복형→부적절, DECORATIVE: alt가 비어있지 않으면
장식오용형→부적절) role 예측을 실제 7범주 라벨로 채점하는 방식을 썼다.

### 3-1. kogl_marker → DECORATIVE 규칙: 제거

- **표면적 ablation 결과**: 규칙 포함 시 프록시 이진 F1 0.5261, 제거 시
  0.4853 — 포함 쪽이 더 높아 보인다.
- **그런데 규칙이 실제로 적용되는 부분집합**(kogl_marker=True이면서
  FUNCTIONAL 조건 미해당, 225건)을 직접 뜯어보면 딴판이다:
  - 빈 alt (52건): 부적절 57.7% / 적절 42.3% — 규칙은 "빈 alt=적절"로
    예측하지만 실제 다수는 **부적절**.
  - 비어있지 않은 alt (173건): 적절 61.3% / 부적절 38.7% — 규칙은
    "비어있지 않으면 부적절"로 예측하지만 실제 다수는 **적절**.
  - 즉 규칙의 예측 방향이 실제 다수 라벨과 **정반대**다.
- F1이 오른 이유는 이진 F1(양성 클래스=부적절)의 특성상, 규칙이 없으면
  이 부분집합 전체를 "적절"로만 예측해 재현율에 전혀 기여하지 못하던
  것을, 규칙이 (부정확한 방향이라도) 일부를 "부적절"로 찍어 재현율을
  끌어올리기 때문이다(TP 67건 확보, 대신 FP 106건도 같이 늘어남). 즉
  정밀도를 희생해 재현율만 늘리는 부작용이지, 실제 신호가 아니다.
- 02_eda.md 4절의 원래 발견(kogl_marker는 라벨과 무상관, 66~68% 양쪽
  다 비슷)과 이번 심층 분석이 같은 결론을 강화한다: **kogl_marker는
  장식 여부의 신뢰할 수 있는 신호가 아니다.**
- **결정**: `kogl_marker → DECORATIVE` 규칙을 `heuristic.py`에서
  제거했다. kogl_marker=True인 레코드는 이제 (in_link/link_dest 조건에
  안 걸리면) 기본값인 INFORMATIVE로 분류된다.

### 3-2. in_link 기반 규칙 추가 검토 → 이미 반영되어 있음, 변경 불필요

"중복형이 링크 안에서만 발생한다"(02_eda.md 4절, in_link=True에서 9.3%
vs in_link=False에서 0.9%)는 이미 현재 `heuristic.py`의
`if record.in_link and record.link_dest: return ImageRole.FUNCTIONAL`
조건에 반영돼 있다. `link_dest`(링크 안 다른 텍스트)를 함께 요구하는
이유도 가이드라인과 일치한다 — "이미지가 링크의 유일한 콘텐츠면 중복
낭독이 없으므로 중복형이 아니다"(가이드라인 3-3절). 즉 in_link만으로는
안 되고 link_dest가 같이 있어야 중복 위험이 생긴다는 조건이 이미 맞게
구현돼 있었다. 별도 규칙을 추가하지 않고 현행 유지로 결론냈다.

## 4. train/val 분할

### 4-1. page_url 단위 그룹 분할이 필요한 이유

원본 검사 결과 2,400건이 **고유 페이지 306개**에서 나왔고, 페이지당
레코드 수 편차가 매우 크다(최대 143건짜리 페이지 1개 포함, 192개
페이지가 2건 이상 보유해 전체 2,286건/2,400건이 여기 속함). 같은
페이지의 레코드가 train/val에 쪼개지면 heading_path·context_text·
디자인 패턴을 모델이 train에서 암기해 val 성능이 부풀려질 수 있어,
`page_url`을 그룹으로 묶어 페이지 전체가 한쪽에만 들어가게 했다
(`preprocessing/split.py: group_stratified_split`,
`verify_no_group_leakage`로 사후 검증).

### 4-2. 방법: GroupShuffleSplit + 근사 stratify

sklearn에 "그룹 보존 + 라벨 stratify"를 동시에 만족하는 단일 API가
없다(StratifiedGroupKFold는 임의 val 비율 불가, GroupShuffleSplit은
stratify 미지원). 그래서 GroupShuffleSplit을 여러 시드(300개)로 시도한
뒤, 다음 우선순위로 후보를 선택하는 "근사 stratify" 방식을 썼다:

1. **레코드 수 기준** val 비율이 목표(20%)에서 5%p 이내인 후보만 남긴다
   — GroupShuffleSplit의 `test_size`는 그룹(페이지) 수 기준이라, 페이지당
   레코드 수 편차가 큰 이 데이터에서는 그룹 수만 맞추면 레코드 수 기준
   비율이 크게 벌어질 수 있다(초기 시도에서 val이 전체의 34.5%까지
   벌어진 사례 확인).
2. 그중 **최소 클래스**(무의미형 22건)가 val에 기대치 대비 0.5~1.8배
   범위 안에 드는 후보를 우선한다.
3. 남은 후보 중 라벨별 절대 비율 편차 평균이 가장 작은 것을 최종
   선택한다.

### 4-3. 실제 분할 결과 (2026-09-19, seed=187)

train 1,880건 / val 520건 (레코드 기준 val 비율 21.7%), 페이지 누출
0건 확인.

| 라벨 | 전체 | train | val |
|---|---|---|---|
| 적절 | 67.3% | 67.4% | 66.9% |
| 불충분형 | 22.0% | 21.5% | 23.7% |
| 중복형 | 6.0% | 7.2% | 1.7% |
| 무관형 | 1.6% | 1.5% | 1.7% |
| 파일명형 | 1.1% | 0.4% | 3.7% |
| 장식오용형 | 1.1% | 1.1% | 1.0% |
| 무의미형 | 0.9% | 0.8% | 1.3% |

최소 클래스(무의미형, 전체 22건) 체크: val에 7건 배정(기대값 4.4건,
1.6배) — band(0.5~1.8배) 안에 든다.

**한계**: 중복형(train 7.2% vs val 1.7%)과 파일명형(train 0.4% vs val
3.7%)은 상대적으로 편차가 크다. 원인은 페이지 단위 그룹핑 자체의
한계다 — 예를 들어 무의미형 22건은 고유 페이지 단 9개에만 분산돼
있고(그중 2개 페이지가 각각 7건/6건 보유), 이런 소수 클래스는 어느
페이지가 train/val 어디로 가느냐에 따라 통째로 쏠릴 수밖에 없다. 위
알고리즘은 "레코드 수 비율"과 "최소 클래스"는 명시적으로 방어했지만,
그 다음으로 작은 클래스(파일명형·장식오용형)까지 동시에 완벽히
맞추기는 어려웠다. 5단계(실험)에서 학습 시 이 편차를 감안해 val 지표를
해석해야 한다(특히 파일명형 macro-F1은 val 표본이 적어 노이즈가 클 수
있음).

## 5. 클래스 불균형 대응 후보 (구현은 다음 단계로 이관)

아래는 후보 나열만 하고 지금 구현하지 않는다. 4단계(모델 선정)/5단계
(실험)에서 실제 베이스라인 대비 효과를 비교해 선택한다.

- **class weight**: 손실 함수에서 소수 클래스(특히 무의미형 22건,
  파일명형 26건, 장식오용형 26건)에 더 큰 가중치. `configs/qlora.yaml`에
  이미 `class_weighted_loss` 자리 표시가 있음.
- **oversampling**: 소수 클래스 레코드를 train에서 복제/증강. 이미지
  증강(밝기·크롭 등)과 결합 시 alt_text·문맥은 그대로 복제되므로 과적합
  위험을 함께 고려해야 함.
- **focal loss**: 어려운(경계) 샘플에 자동으로 더 큰 가중치를 주는
  손실 — 클래스 빈도보다 "얼마나 헷갈리는 샘플인가"를 기준으로 하므로
  class weight와 상호 보완적일 수 있음.
- **7범주 → 2단계 계층적 분류**: 이진(적절/부적절) 분류를 먼저 하고,
  부적절로 판정된 것만 6범주로 재분류 — 불균형이 상대적으로 덜한
  하위 문제로 쪼개는 효과.

`configs/qlora.yaml`에 이미 반영된 `upsample_minority_classes` 값도
이 목록과 함께 5단계에서 확정한다.

## 6. 입력 형식: records.csv 로딩 경로 추가 (2026-09-24)

**배경**: Kaggle Dataset(`zynxquzo/alteye-data`)에는 `records.jsonl` 없이
`records.csv`만 올라가 있다(사용자가 `os.walk`로 확인). 기존 로더
(`load_records`)는 JSONL만 읽었고, CSV는 라벨 병합용(`record_id,label`)으로만
썼다. 그대로면 Kaggle에서 전처리·평가 모두 실행할 수 없다.

**결정**: `alteye.data.loader.iter_raw_rows`가 확장자로 형식을 판별해 CSV도
JSONL 한 줄과 같은 dict로 돌려준다. `load_records`, `scripts/preprocess_data.py`
(`resolve_records_path`: jsonl 우선, 없으면 csv), `scripts/make_val_subset.py`가
모두 이 함수를 거친다.

- CSV 파싱 규칙: `utf-8-sig`(파일이 BOM으로 시작), `csv` 모듈로 읽음
  (page_title에 줄바꿈이 들어 있어 줄 단위 split 금지), `kogl_marker`/`in_link`는
  `"True"`/`"False"` 문자열 → bool (그 외 값은 에러). 빈 문자열은 JSONL에서도
  빈 문자열이므로 null로 바꾸지 않는다.
- **대안**: (a) Kaggle에 JSONL을 추가 업로드 — 데이터셋을 다시 올려야 하고
  로컬/Kaggle 입력이 계속 달라질 여지가 남음. (b) 노트북에서 CSV→JSONL 변환
  셀 추가 — 변환 코드가 노트북에만 있어 테스트되지 않음. 로더에서 처리하는
  쪽이 테스트(`tests/test_data_loader.py::test_load_records_from_csv_matches_jsonl`)
  로 고정되고 로컬·Kaggle이 같은 코드 경로를 쓴다.
- **누출 관점**: 형식 변환만 하고 값은 건드리지 않으므로 새 누출 경로 없음.
  train/val 분할은 여전히 page_url 그룹 기준(4절)이며, CSV 입력으로 다시 돌린
  `records_processed.jsonl`이 JSONL 입력 결과와 **바이트 단위로 동일**함을
  확인했다(md5 `a0f911ac…`, seed=187, val 520건).

**검증** (`scripts/check_records_csv.py`, 로컬 `data/raw/`):

| 항목 | train | test |
|---|---|---|
| CSV 헤더 | 12개 컬럼 = `RECORD_CSV_COLUMNS` | 11개 (label 없음) |
| KoAltQRecord 검증 | 2,400/2,400 통과 | 600/600 통과 |
| JSONL과 record_id 집합 | 동일 | 동일 |
| JSONL과 필드값·타입 (bool 변환 후) | 차이 0건 | 차이 0건 |
| image_file 존재 | 2,400/2,400 | 600/600 |
| records.csv md5 | `e9c08c49…` | `e8367af0…` |

컬럼 순서: `record_id, page_url, page_title, kogl_marker, image_url, image_file,
alt_text, context_text, in_link, link_dest, heading_path, label`.
Kaggle 사본이 로컬과 같은 파일인지는 노트북 1-1절에서 md5로 확인한다
(같으면 위 대조 결과가 Kaggle에도 그대로 성립).

**sample_submission.csv 중복**: 최상위(`alteye-data/`)와
`koaltq_test_public/koaltq_test_public/` 두 곳에 있다. 로컬 원본 두 사본은
md5 `95cf6252…`로 동일하며(600행, `record_id,label`, test records.csv와
record_id 순서까지 일치), 노트북은 test 데이터와 같은 폴더의 사본
(`TEST_DIR/sample_submission.csv`)만 참조한다 — test 폴더 하나만 보면
제출에 필요한 파일이 다 있도록 하기 위함. 최상위 사본은 1-1절에서 동일성
확인에만 쓴다.

**인코딩 규칙 (2026-09-26 보강)**: 읽을 때는 CSV·JSONL 모두 `utf-8-sig`, 쓸 때는
BOM 없는 `utf-8`.
- `utf-8-sig`로 읽으면 BOM이 있으면 떼고, 없으면 `utf-8`과 똑같이 읽는다. 그래서
  기존 파일에는 부작용이 없다. JSONL을 Windows 메모장 등으로 열었다 저장하면 BOM이
  붙는데, 그러면 첫 줄 `json.loads`가 `Unexpected UTF-8 BOM`으로 실패한다. 이를
  막으려고 JSONL 읽기(`loader.iter_raw_rows`, `make_val_subset.py`,
  `validate_incoming_data.py`)도 `utf-8-sig`로 바꿨다
  (`test_load_records_from_jsonl_with_bom`).
- 쓰기(`records_processed.jsonl`, `val_only.jsonl`, 예측 jsonl)는 `utf-8`로 유지한다.
  JSONL 표준은 BOM이 없고, 다른 도구(`jq`, pandas `read_json`)와도 호환된다.
- 로컬 `data/processed/train/*.jsonl` 첫 3바이트를 확인한 결과 전부 `7b 22 72`
  (`{"r`)였고 BOM은 없었다. BOM은 원본 `records.csv`(`ef bb bf`)에만 있다.

## 7. 데이터 v1.0 업데이트와 val 분할 고정 (2026-10-08)

**상황**: 2026-10-07 데이터셋이 업데이트됐다(가이드라인 v1.0, 학습 라벨 37건 정정, 이미지·테스트는 변경 없음). 상세 대조는
05_experiments.md 2-15절.

**문제**: 4절의 분할은 `GroupShuffleSplit`을 여러 시드로 돌려 val의 **라벨 분포가 전체와 가장 가까운 시드**를 고른다. 즉 분할이
라벨에 의존한다. 라벨 37건이 바뀌면 선택되는 시드가 달라져, 새 라벨로 전처리를 다시 돌린 val 515건 중 **기존 val과 겹치는
것은 137건뿐**이었다. 이대로면 라벨이 한 번 수정될 때마다 val이 바뀌어 이전 실험과 비교할 수 없다(누수와는 별개의 비교 가능성
문제).

**결정**: 기존 val 520개 record_id를 `configs/splits/val_ids.json`에 고정하고, `preprocess_data.py`가 이 파일이 있으면 그
목록을 그대로 쓴다(`--recompute-split`으로만 재분할). 대안으로 "새 라벨로 재분할하고 모든 실험을 다시 돌린다"를 검토했으나 Kaggle
GPU 비용(약 3시간 이상)이 크고, 바뀐 라벨이 val에서 5건뿐이라 기존 val을 유지하고 정답만 교체하는 쪽이 낫다고 판단했다.
- **누수 방지**: page_url 그룹 단위 분리 검사는 고정 분할에서도 그대로 수행한다(`verify_no_group_leakage`). 고정 목록의 ID가
  데이터에 없으면 조용히 줄지 않고 즉시 실패한다.
- **전/후 비교**: 고정 분할로 전처리를 다시 돌려 val/train ID 집합이 기존과 동일하고, 바뀐 필드는 `label` 37건뿐임을 확인했다.
  val 라벨 분포(v0.8→v1.0): 적절 348→343, 불충분형 123→127, 중복형 9→10, 나머지 동일.
- **재현**: `records_processed.jsonl` md5 `ca8d9e9c9a48e23f2f373cdc042d8b57`(v1.0 라벨, 고정 val). 이전 산출물은
  `records_processed_v0.8labels.jsonl`로 보관했다.

**2차 업데이트 (2026-10-27, 가이드라인 v1.1)**: 2026-10-13 업데이트로 학습 라벨 23건(무관형 → 적절/불충분형/무의미형)이 더 바뀌었다. 고정 분할 덕분에
`preprocess_data.py`를 새 라벨로 다시 돌려도 val/train ID가 그대로였고(바뀐 필드는 `label` 23건뿐), 라벨 분포(val)만 달라졌다(적절 343→348, 무관형 9→4).
고정 분할이 없었다면 두 번째 업데이트에서도 val이 다시 바뀌었을 것이다. 새 md5: `records_processed.jsonl` `3df77a257fc8da94431ceb7a30c90ffc`(Windows CRLF 기준, LF 정규화 시 `e54cf2e87e9fcc89baf292afc1fd8501`이고 Kaggle 실측과 일치)(이전 산출물은
`records_processed_v1.0labels.jsonl`). 상세는 05_experiments.md 2-16절.

## 다음 단계로 넘기는 것 (→ 04_model_selection.md / 05_experiments.md)

- AVIF 4건의 실제 서빙 환경(Ollama/GGUF) 디코딩 가능 여부 재확인 필요
- 파일명형/반복문자 패턴 플래그를 규칙 기반 사전 필터로 쓸지, 모델
  입력 피처로만 쓸지 결정
- `top_level_category`를 모델 피처로 포함할지(sparse함에 유의)
- 클래스 불균형 대응 방법 확정(5절 후보 중 선택 + 비교 실험)
- 파일명형/중복형의 val 표본 편차를 감안한 macro-F1 해석 방식 합의
