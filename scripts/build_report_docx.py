"""docs/report/AltEye_설명문서.md를 Word(.docx)로 변환하고, 제출용 문서자료 zip을 만든다.

    python scripts/build_report_docx.py

산출물: submission/문서자료/AltEye_설명문서.docx, submission/AltEye_문서자료.zip(docx + 원본 md)
지원하는 마크다운: #/##/### 제목, - 목록, 표, **굵게**, `코드`, 일반 문단. 그 밖의 문법은 쓰지 않는다.
"""

from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "report" / "AltEye_설명문서.md"
OUT_DIR = ROOT / "submission" / "문서자료"
OUT_DOCX = OUT_DIR / "AltEye_설명문서.docx"
OUT_ZIP = ROOT / "submission" / "AltEye_문서자료.zip"
FONT = "맑은 고딕"

_INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")


def set_font(run, size=None, bold=None, mono=False):
    name = "Consolas" if mono else FONT
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def add_inline(paragraph, text, size=10.5):
    for part in _INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            set_font(paragraph.add_run(part[2:-2].replace("`", "")), size, bold=True)  # 굵게 안의 코드 표시는 기호만 뗀다
        elif part.startswith("`") and part.endswith("`"):
            set_font(paragraph.add_run(part[1:-1]), size - 0.5, mono=True)
        else:
            set_font(paragraph.add_run(part), size)


def add_table(doc, rows):
    header, body = rows[0], rows[1:]
    table = doc.add_table(rows=1 + len(body), cols=len(header))
    table.style = "Table Grid"
    for r, row in enumerate([header] + body):
        for c in range(len(header)):
            cell = table.cell(r, c)
            cell.text = ""
            p = cell.paragraphs[0]
            add_inline(p, row[c] if c < len(row) else "", size=9.5)
            if r == 0:
                for run in p.runs:
                    run.bold = True
    doc.add_paragraph()


def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def convert(md_text: str) -> Document:
    doc = Document()
    for style in ("Normal", "Heading 1", "Heading 2", "Title"):
        st = doc.styles[style]
        st.font.name = FONT  # rPr/rFonts가 없는 스타일에서도 만들어 준다
        st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
        elif line.startswith("# "):
            doc.add_heading(line[2:], level=0)
            i += 1
        elif line.startswith("## "):
            doc.add_heading(line[3:], level=1)
            i += 1
        elif line.startswith("### "):
            doc.add_heading(line[4:], level=2)
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = split_row(lines[i])
                if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            add_table(doc, rows)
        elif line.lstrip().startswith("- "):
            # 들여쓴 줄(2칸 이상)은 하위 목록으로 만든다
            while i < len(lines) and lines[i].lstrip().startswith("- "):
                raw = lines[i].rstrip()
                nested = len(raw) - len(raw.lstrip()) >= 2
                add_inline(doc.add_paragraph(style="List Bullet 2" if nested else "List Bullet"), raw.lstrip()[2:])
                i += 1
        else:
            para = []
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|")) and not lines[i].lstrip().startswith("- "):
                para.append(lines[i].strip())
                i += 1
            add_inline(doc.add_paragraph(), " ".join(para))
    return doc


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    convert(SRC.read_text(encoding="utf-8")).save(OUT_DOCX)
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(OUT_DOCX, f"문서자료/{OUT_DOCX.name}")
        z.write(SRC, f"문서자료/{SRC.name}")
    print(f"저장: {OUT_DOCX}")
    print(f"저장: {OUT_ZIP} ({OUT_ZIP.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    sys.exit(main())
