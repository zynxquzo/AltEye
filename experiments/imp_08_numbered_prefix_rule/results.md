# imp_08_numbered_prefix_rule — 결과

설정과 사전 등록 기준: [config.yaml](config.yaml). 규칙: `src/alteye/consistency/postprocess.py`의 `numbered_prefix_rule`. 테스트 3건 추가(`tests/test_postprocess.py`, 18건 통과).

## 상태: 구현·적용 완료, 리더보드 결과 대기 (2026-10-30)

### 기준 (1) val: 부작용 없음
exp_03 val 520건에 적용했을 때 **발동 0건, 점수 불변**(binary 0.7649, macro 0.6180, weighted 0.6914). 학습·val에 "N페이지_"로 시작하는 alt가 없어 val은 이 규칙의 효과를 보여주지 못한다. 확인된 것은 부작용이 없다는 것뿐이다. **충족.**

### 기준 (2) test: 발동 범위
`scripts/apply_rules_to_predictions.py`로 exp_03 test 예측 600건에 적용: **21건이 파일명형 -> 적절**로 바뀌었다. 전부 `N페이지_설명 사진` 형태(앞에 슬래시가 붙은 1건 포함)이고 한 페이지(`archivesRestoreData.do`)다. `N-N 이름_..._수정` 형태 8건은 파일명형으로 남았다. 다른 라벨은 바뀌지 않았다. **충족.** 규칙 적용 전후 CSV는 21행만 다르다(ID와 행 수 동일, 600행).

| | 원본 | imp_08 |
|---|---|---|
| 적절 | 401 | 422 |
| 파일명형 | 29 | 8 |
| 불충분형 | 154 | 154 |
| 무의미형 / 장식오용형 / 무관형 / 중복형 | 10 / 3 / 2 / 1 | 동일 |

파일: `experiments/test_submission/submission_exp03_imp08.csv`(제출용), `experiments/predictions/predictions_test_exp03_imp08.jsonl`.

### 기준 (3) 리더보드: 결과 대기
원본 제출 점수는 이진 0.7716 / macro 0.3667 / 종합 0.5691. imp_08 CSV를 제출해 종합이 0.5691보다 오르면 채택, 내리면 기각하고 원본을 유지한다. 점수를 보고 규칙을 고치지 않는다.

### 예상과 위험(결과를 보기 전에 적어 둔다)
- 21건의 정답이 적절이면: 파일명형 정밀도와 적절 재현율이 오르고 이진 F1도 오른다.
- 21건의 정답이 불충분형이면: 파일명형 쪽 macro는 오르지만 부적절을 적절로 바꾸므로 이진 F1이 내려간다.
- 21건이 한 페이지라 리더보드 변화 전체가 이 한 페이지의 정답 라벨로 결정된다. 규칙이 옳은지가 아니라 그 페이지의 정답이 무엇인지를 확인하는 셈이다.
