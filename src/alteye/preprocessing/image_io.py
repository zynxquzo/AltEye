"""이미지 포맷 판별/래스터화/복구 유틸.

02_eda.md에서 확인된 세 가지 문제를 다룬다:
1. 확장자 없음/`.do`/`.es`/`.php` 82+267+38+9=396건 — 실제로는 JPG/PNG인데
   서버 스크립트 확장자로 저장됨. 파일 시그니처(magic bytes)로 실제 포맷을
   판별해 표준 확장자로 정규화한다.
2. SVG 74건 — Pillow가 벡터 포맷을 지원하지 않아 열기 실패. VLM 입력 전
   래스터화가 필요하다.
3. 손상 PNG 1건(`0f11b24fae2a3a05.png`) — iCCP(컬러 프로필) 청크 CRC가
   깨져 PIL이 파일 전체를 거부한다. IDAT(픽셀 데이터)는 CRC까지 정상이므로
   손상된 ancillary 청크만 제거하면 픽셀 손실 없이 복구된다(사용자 확인 완료,
   2026-09-19).

라이브러리 선택: SVG 래스터화는 cairosvg 대신 resvg-py를 쓴다. cairosvg는
libcairo 네이티브 라이브러리(GTK 계열)에 의존하는데, 이 프로젝트의 로컬
개발 환경(Windows)에는 해당 라이브러리가 없어 `OSError: no library called
"cairo-2" was found`로 즉시 실패했다(2026-09-19 확인). resvg-py는 Rust로
빌드된 self-contained 휠(win_amd64 prebuilt)이라 네이티브 의존성이 없고,
동일 SVG 74건 전수 래스터화 테스트에서 실패 0건이었다. 학습은 Colab/Kaggle
(Linux)에서 하므로 cairosvg도 거기선 동작하겠지만, 로컬 검증·데모 실행까지
동일 코드 경로로 동작해야 하므로 resvg-py로 통일한다.
"""

from __future__ import annotations

import io
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import resvg_py
from PIL import Image

CANONICAL_EXT: dict[str, str] = {
    "png": ".png",
    "jpg": ".jpg",
    "gif": ".gif",
    "bmp": ".bmp",
    "webp": ".webp",
    "svg": ".svg",
    "avif": ".avif",
}

_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def sniff_image_format(data: bytes) -> str | None:
    """파일 시그니처(magic bytes)로 실제 이미지 포맷을 판별.

    확장자를 신뢰하지 않고 데이터 자체를 본다. `.do`/`.es`/`.php`/확장자
    없음 케이스가 전부 이 함수로 png/jpg 둘 중 하나로 정규화됨을
    실데이터 396건 전수 검사로 확인했다(2026-09-19).

    AVIF: `.jpg` 확장자인데 실제로는 AVIF인 레코드 4건(모두 i.ytimg.com
    유튜브 썸네일)을 발견했다. ISOBMFF 컨테이너라 PNG/JPEG처럼 고정
    바이트로 시작하지 않고, 4~11바이트 위치의 `ftyp` 박스 다음에 브랜드
    코드 `avif`/`avis`가 온다.
    """
    head = data[:16]
    if head.startswith(_PNG_SIG):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if head.startswith(b"GIF87a") or head.startswith(b"GIF89a"):
        return "gif"
    if head[:2] == b"BM":
        return "bmp"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[4:8] == b"ftyp" and head[8:12] in (b"avif", b"avis"):
        return "avif"
    stripped = data[:256].lstrip()
    if stripped.startswith(b"<?xml") or stripped.startswith(b"<svg") or b"<svg" in data[:512]:
        return "svg"
    return None


def strip_bad_crc_ancillary_chunks(data: bytes) -> tuple[bytes, list[str]]:
    """CRC가 깨진 PNG ancillary(보조) 청크를 제거해 복구를 시도.

    PNG 청크 타입의 첫 글자가 소문자면 ancillary(없어도 디코딩에 지장 없는
    메타데이터, 예: iCCP/tEXt/pHYs)이고 대문자면 critical(IHDR/PLTE/IDAT/
    IEND)이다. Critical 청크의 CRC가 깨진 경우는 픽셀 데이터 손실이므로
    복구하지 않고 그대로 둔다(호출자가 실패로 처리).
    """
    if not data.startswith(_PNG_SIG):
        return data, []

    out = bytearray(data[:8])
    dropped: list[str] = []
    pos = 8
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8].decode("latin1")
        chunk_end = pos + 8 + length + 4
        if chunk_end > len(data):
            break
        crc_stored = struct.unpack(">I", data[pos + 8 + length : chunk_end])[0]
        crc_calc = zlib.crc32(data[pos + 4 : pos + 8 + length]) & 0xFFFFFFFF
        is_ancillary = ctype[0].islower()
        if crc_stored != crc_calc and is_ancillary:
            dropped.append(ctype)
        else:
            out += data[pos:chunk_end]
        pos = chunk_end
        if ctype == "IEND":
            break
    return bytes(out), dropped


def rasterize_svg(svg_path: Path) -> bytes:
    """SVG를 PNG 바이트로 래스터화 (resvg-py 사용)."""
    png_bytes = resvg_py.svg_to_bytes(svg_path=str(svg_path))
    return bytes(png_bytes)


@dataclass
class ProcessResult:
    record_id: str
    status: str  # "ok" | "rasterized" | "repaired" | "failed"
    output_path: Path | None
    detected_format: str | None
    reason: str = ""


def process_image(record_id: str, src_path: Path, out_dir: Path) -> ProcessResult:
    """단일 이미지를 판별/래스터화/복구하여 `out_dir`에 표준 확장자로 저장.

    확장자와 무관하게 매직바이트로 실제 포맷을 판별한다. SVG는 PNG로
    래스터화하고, PNG는 손상된 ancillary 청크가 있으면 제거를 시도한 뒤
    Pillow로 최종 디코딩 가능 여부를 검증한다.
    """
    if not src_path.exists():
        return ProcessResult(record_id, "failed", None, None, "파일 없음")

    raw = src_path.read_bytes()
    fmt = sniff_image_format(raw)
    if fmt is None:
        return ProcessResult(record_id, "failed", None, None, "알 수 없는 포맷(매직바이트 불일치)")

    out_dir.mkdir(parents=True, exist_ok=True)

    if fmt == "svg":
        try:
            png_bytes = rasterize_svg(src_path)
            Image.open(io.BytesIO(png_bytes)).load()
        except Exception as e:  # noqa: BLE001 - 실패 사유를 그대로 기록
            return ProcessResult(record_id, "failed", None, "svg", f"래스터화 실패: {e}")
        out_path = out_dir / f"{record_id}.png"
        out_path.write_bytes(png_bytes)
        return ProcessResult(record_id, "rasterized", out_path, "svg")

    out_path = out_dir / f"{record_id}{CANONICAL_EXT[fmt]}"

    try:
        Image.open(io.BytesIO(raw)).load()
        out_path.write_bytes(raw)
        return ProcessResult(record_id, "ok", out_path, fmt)
    except Exception:
        pass

    if fmt == "png":
        repaired, dropped = strip_bad_crc_ancillary_chunks(raw)
        if dropped:
            try:
                Image.open(io.BytesIO(repaired)).load()
            except Exception as e:  # noqa: BLE001
                return ProcessResult(record_id, "failed", None, fmt, f"복구 후에도 실패: {e}")
            out_path.write_bytes(repaired)
            return ProcessResult(
                record_id, "repaired", out_path, fmt, f"손상 청크 제거: {', '.join(dropped)}"
            )

    return ProcessResult(record_id, "failed", None, fmt, "Pillow 디코딩 실패, 복구 불가")


def resolve_processed_image_path(record_id: str, images_dir: Path) -> Path | None:
    """전처리 산출물 디렉토리(`data/processed/<split>/images/`)에서
    `record_id`에 해당하는 파일을 표준 확장자 무관하게 찾는다.

    `process_image()`가 원본 확장자를 표준화(png/jpg/gif/bmp/webp/avif)해
    저장하므로, 호출자는 실제 확장자를 미리 알 필요가 없다.
    """
    matches = sorted(images_dir.glob(f"{record_id}.*"))
    return matches[0] if matches else None


def load_rgb_resized(image_path: Path, max_side: int | None) -> Image.Image:
    """RGB로 열고 긴 변이 max_side를 넘으면 종횡비를 유지한 채 줄인다(확대는 안 함).

    추론(`HFVLMJudge`)과 파인튜닝(`alteye.training`)이 같은 입력을 쓰도록 한 곳에 둔다.
    """
    image = Image.open(image_path).convert("RGB")
    if max_side is not None and max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return image
