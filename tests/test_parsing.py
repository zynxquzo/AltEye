from alteye.consistency.parsing import parse_judge_response
from alteye.labels.taxonomy import AltLabel


def test_parses_clean_json():
    result = parse_judge_response('{"label": "적절", "rationale": "정보 전달함"}')
    assert result.label == AltLabel.APPROPRIATE
    assert result.rationale == "정보 전달함"


def test_parses_json_wrapped_in_code_fence_and_prose():
    text = '설명입니다.\n```json\n{"label": "무관형", "rationale": "이미지와 alt 불일치"}\n```\n끝.'
    result = parse_judge_response(text)
    assert result.label == AltLabel.IRRELEVANT


def test_ignores_echoed_schema_placeholder_before_real_answer():
    # 모델이 시스템 프롬프트의 출력 형식 예시(placeholder)를 답변과 함께
    # 그대로 반복한 경우: 첫 `{...}`는 진짜 라벨이 아니므로 건너뛰고,
    # 그 뒤에 나오는 실제 답변 JSON을 찾아야 한다.
    text = (
        '아래 JSON 형식으로만 답하라: '
        '{"label": "<7종 라벨 중 정확히 하나>", "rationale": "<판정 근거 한 문장>"}\n'
        '{"label": "파일명형", "rationale": "확장자를 그대로 옮김"}'
    )
    result = parse_judge_response(text)
    assert result.label == AltLabel.FILENAME


def test_falls_back_to_text_scan_when_no_valid_json():
    result = parse_judge_response("이 alt는 파일명형에 해당합니다 (JSON 생성 실패)")
    assert result.label == AltLabel.FILENAME


def test_falls_back_to_insufficient_when_nothing_matches():
    result = parse_judge_response("횡설수설")
    assert result.label == AltLabel.INSUFFICIENT
