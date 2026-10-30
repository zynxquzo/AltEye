"""서비스 엔진/API의 입력 검증과 실패 처리를 모델 없이 확인한다."""
import io

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from alteye.consistency.base import ConsistencyJudge, JudgeResult  # noqa: E402
from alteye.labels.taxonomy import AltLabel  # noqa: E402
from alteye.service.app import create_app  # noqa: E402
from alteye.service.engine import JudgeEngine  # noqa: E402


class StubJudge(ConsistencyJudge):
    def __init__(self, label=AltLabel.APPROPRIATE, rationale="(근거 없음)", boom=None):
        self.label, self.rationale, self.boom = label, rationale, boom
        self.seen = []

    def judge(self, record, role):
        if self.boom:
            raise self.boom
        # 요청한 이미지가 judge가 읽을 수 있는 위치에 있어야 한다
        assert (self._dir / record.image_file).exists()
        self.seen.append(record)
        return JudgeResult(self.label, self.rationale)


def make_client(tmp_path, **stub_kwargs):
    stub = StubJudge(**stub_kwargs)

    def factory(images_dir):
        stub._dir = images_dir
        return stub

    engine = JudgeEngine(factory, model_tag="stub")
    return TestClient(create_app(engine)), stub, engine


def png_bytes(size=(40, 30)):
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 30, 30)).save(buf, format="PNG")
    return buf.getvalue()


def post(client, image=None, **form):
    files = {"image": ("a.png", png_bytes() if image is None else image, "image/png")}
    return client.post("/v1/judge", files=files, data=form)


def test_health(tmp_path):
    client, _, _ = make_client(tmp_path)
    assert client.get("/health").json()["status"] == "ok"


def test_judge_returns_label_binary_and_cleans_temp_files(tmp_path):
    client, stub, engine = make_client(tmp_path, label=AltLabel.INSUFFICIENT)
    r = post(client, alt_text="사진", context_text="행사 안내", page_title="구청")
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "불충분형" and body["binary"] == "부적절" and body["model"] == "stub"
    assert body["warnings"] == []
    assert stub.seen[0].alt_text == "사진" and stub.seen[0].context_text == "행사 안내"
    assert list(engine._images_dir.iterdir()) == []


def test_empty_alt_and_missing_context_are_warned_not_rejected(tmp_path):
    client, _, _ = make_client(tmp_path)
    r = post(client, alt_text="")
    assert r.status_code == 200
    assert set(r.json()["warnings"]) == {"alt_empty", "context_missing"}


def test_long_alt_warns_truncation(tmp_path):
    client, _, _ = make_client(tmp_path)
    r = post(client, alt_text="가" * 501, context_text="x")
    assert "alt_truncated" in r.json()["warnings"]


def test_non_image_upload_is_422(tmp_path):
    client, stub, _ = make_client(tmp_path)
    r = post(client, image=b"not an image at all", alt_text="a")
    assert r.status_code == 422 and r.json()["error"] == "image_unreadable"
    assert stub.seen == []


def test_empty_image_is_422(tmp_path):
    client, _, _ = make_client(tmp_path)
    r = post(client, image=b"", alt_text="a")
    assert r.status_code == 422 and r.json()["error"] == "image_empty"


def test_oversized_image_is_413(tmp_path):
    client, _, _ = make_client(tmp_path)
    r = post(client, image=b"\x89PNG\r\n\x1a\n" + b"0" * (10 * 1024 * 1024 + 10), alt_text="a")
    assert r.status_code == 413 and r.json()["error"] == "image_too_large"


def test_truncated_png_is_422(tmp_path):
    client, _, _ = make_client(tmp_path)
    r = post(client, image=png_bytes()[:30], alt_text="a")
    assert r.status_code == 422 and r.json()["error"] == "image_unreadable"


def test_missing_image_field_is_422(tmp_path):
    client, _, _ = make_client(tmp_path)
    assert client.post("/v1/judge", data={"alt_text": "a"}).status_code == 422


def test_model_failure_returns_503_without_a_label(tmp_path):
    client, _, engine = make_client(tmp_path, boom=RuntimeError("CUDA out of memory"))
    r = post(client, alt_text="a", context_text="x")
    assert r.status_code == 503
    assert r.json()["error"] == "model_failure" and "label" not in r.json()
    assert list(engine._images_dir.iterdir()) == []


def test_parse_fallback_is_flagged(tmp_path):
    client, _, _ = make_client(tmp_path, label=AltLabel.INSUFFICIENT, rationale="[파싱 실패, 기본값] ???")
    r = post(client, alt_text="a", context_text="x")
    assert "parse_fallback" in r.json()["warnings"]


def test_rules_are_off_by_default_and_applied_when_enabled(tmp_path):
    stub = StubJudge(label=AltLabel.INSUFFICIENT)

    def factory(images_dir):
        stub._dir = images_dir
        return stub

    on = TestClient(create_app(JudgeEngine(factory, model_tag="s", rules=["filename_ext"])))
    r = post(on, alt_text="IMG_001.jpg", context_text="x").json()
    assert r["label"] == "파일명형" and r["rules_applied"] == ["filename_ext"]

    off, _, _ = make_client(tmp_path, label=AltLabel.INSUFFICIENT)
    r = post(off, alt_text="IMG_001.jpg", context_text="x").json()
    assert r["label"] == "불충분형" and r["rules_applied"] == []


def test_svg_is_rasterized(tmp_path):
    pytest.importorskip("resvg_py")
    client, _, _ = make_client(tmp_path)
    svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"><rect width="20" height="20" fill="red"/></svg>'
    r = client.post("/v1/judge", files={"image": ("a.svg", svg, "image/svg+xml")}, data={"alt_text": "a", "context_text": "x"})
    assert r.status_code == 200 and "image_rasterized" in r.json()["warnings"]


def test_demo_page_is_served(tmp_path):
    client, _, _ = make_client(tmp_path)
    r = client.get("/")
    assert r.status_code == 200 and "AltEye" in r.text


def test_unknown_rule_name_is_rejected_at_startup():
    with pytest.raises(ValueError):
        JudgeEngine(lambda d: StubJudge(), model_tag="s", rules=["nope"])


def test_numbered_prefix_rule_via_service_reports_only_rules_that_fired(tmp_path):
    stub = StubJudge(label=AltLabel.FILENAME)

    def factory(images_dir):
        stub._dir = images_dir
        return stub

    client = TestClient(create_app(JudgeEngine(factory, model_tag="s", rules=["filename_ext", "numbered_prefix"])))
    r = post(client, alt_text="5페이지_오디오릴테이프 사진", context_text="x").json()
    assert r["label"] == "적절" and r["rules_applied"] == ["numbered_prefix"]      # filename_ext는 발동하지 않았다
    r = post(client, alt_text="2-2 사발통문_복제본_수정", context_text="x").json()
    assert r["label"] == "파일명형" and r["rules_applied"] == []                    # 편집 접미사가 있으면 유지
