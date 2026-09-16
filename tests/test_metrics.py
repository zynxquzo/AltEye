from alteye.labels.taxonomy import AltLabel
from alteye.metrics.scoring import binary_f1, macro_f1_7class, competition_score


def test_perfect_prediction_scores_one():
    # macro-F1은 7범주 전체에 걸쳐 계산되므로, 한 라벨이라도 y에 없으면
    # 해당 라벨의 F1이 0으로 잡혀 만점이 나오지 않는다. 여기서는 7범주를
    # 모두 포함시켜 완벽 예측이 실제로 만점이 되는지 확인한다.
    y = list(AltLabel)
    scores = competition_score(y, y)
    assert scores["binary_f1"] == 1.0
    assert scores["macro_f1_7class"] == 1.0
    assert scores["weighted_score"] == 1.0


def test_binary_f1_folds_subtypes_together():
    y_true = [AltLabel.MEANINGLESS, AltLabel.FILENAME]
    y_pred = [AltLabel.DUPLICATE, AltLabel.INSUFFICIENT]
    # 세부 유형은 다르지만 전부 '부적절'이므로 이진 F1은 만점.
    assert binary_f1(y_true, y_pred) == 1.0
    # 7범주 macro-F1은 유형이 틀렸으므로 만점이 아님.
    assert macro_f1_7class(y_true, y_pred) < 1.0
