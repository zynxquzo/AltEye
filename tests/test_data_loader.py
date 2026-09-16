import csv
import json

from alteye.data.loader import KoAltQDataset, load_records
from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import AltLabel


def test_dummy_dataset_matches_schema():
    dataset = KoAltQDataset.dummy(5)
    assert len(dataset) == 5
    for record in dataset:
        assert isinstance(record, KoAltQRecord)
        assert record.alt_text
        assert record.image_file or record.image_url


def test_record_requires_image_source():
    try:
        KoAltQRecord(record_id="bad", alt_text="x")
    except ValueError:
        pass
    else:
        raise AssertionError("image_file/image_url 없이 생성되면 안 됨")


def test_load_records_from_jsonl_and_csv(tmp_path):
    metadata_path = tmp_path / "metadata.jsonl"
    labels_path = tmp_path / "labels.csv"

    row = {
        "record_id": "r1",
        "image_file": "r1.png",
        "alt_text": "설명 텍스트",
        "page_title": "타이틀",
        "context_text": "문맥",
        "in_link": False,
        "link_dest": None,
        "heading_path": ["A", "B"],
        "kogl_marker": False,
    }
    metadata_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    with open(labels_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["record_id", "label"])
        writer.writerow(["r1", AltLabel.APPROPRIATE.value])

    records = load_records(metadata_path, labels_path)
    assert len(records) == 1
    assert records[0].label == AltLabel.APPROPRIATE
