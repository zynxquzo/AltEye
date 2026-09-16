from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import ImageRole
from alteye.role_classifier.heuristic import HeuristicRoleClassifier


def test_in_link_classified_functional():
    clf = HeuristicRoleClassifier()
    record = KoAltQRecord(
        record_id="r1",
        image_file="a.png",
        alt_text="x",
        in_link=True,
        link_dest="https://example.com",
    )
    assert clf.predict(record) == ImageRole.FUNCTIONAL


def test_plain_image_classified_informative():
    clf = HeuristicRoleClassifier()
    record = KoAltQRecord(record_id="r2", image_file="b.png", alt_text="x")
    assert clf.predict(record) == ImageRole.INFORMATIVE
