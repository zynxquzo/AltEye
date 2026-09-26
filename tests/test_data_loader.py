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
        "link_dest": "",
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


def test_load_records_from_csv_matches_jsonl(tmp_path):
    """Kaggle Dataset은 records.csv만 있으므로 CSV 경로가 JSONL과 같은 레코드를 만들어야 함."""
    from alteye.data.loader import RECORD_CSV_COLUMNS

    row = {
        "record_id": "r1",
        "page_url": "https://example.com/",
        "page_title": "제목\n  줄바꿈 포함",
        "kogl_marker": True,
        "image_url": "https://example.com/a.png",
        "image_file": "a.png",
        "alt_text": "",
        "context_text": "문맥",
        "in_link": False,
        "link_dest": "",
        "heading_path": "A > B",
        "label": AltLabel.APPROPRIATE.value,
    }
    jsonl_path = tmp_path / "records.jsonl"
    jsonl_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    csv_path = tmp_path / "records.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RECORD_CSV_COLUMNS)
        writer.writeheader()
        writer.writerow({k: str(v) if isinstance(v, bool) else v for k, v in row.items()})

    from_csv = load_records(csv_path)
    from_jsonl = load_records(jsonl_path)
    assert from_csv == from_jsonl
    assert from_csv[0].kogl_marker is True and from_csv[0].in_link is False
    assert from_csv[0].heading_path == ["A", "B"]


def test_load_records_from_jsonl_with_bom(tmp_path):
    """Windows 편집기로 저장해 BOM이 붙은 JSONL도 읽혀야 함(첫 줄 json.loads가 BOM에서 실패하던 문제)."""
    row = {"record_id": "r1", "image_file": "r1.png", "alt_text": "설명", "label": AltLabel.APPROPRIATE.value}
    jsonl_path = tmp_path / "records.jsonl"
    jsonl_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8-sig")

    records = load_records(jsonl_path)
    assert records[0].record_id == "r1"
