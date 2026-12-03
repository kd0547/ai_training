"""Convert the LaTeX-built PDF book to Markdown using font info.

Line kinds (decided per visual line):
  code    : listing lines, font size ~9 (SourceCodePro 9.0 / NanumGothic 8.5)
  output  : program output box, SourceCodePro 10.9 / NanumGothic 10.4 only
  heading : font size >= 13  (38 = chapter number, 24.8 = section, 20.7 = subsection)
  text    : everything else
Running header (top) and page number (bottom) are dropped.
Code indentation is rebuilt from x positions. Paragraphs are split on vertical gaps.
PDF line breaks inside a paragraph are kept (Korean line breaks can fall mid-word,
so they can't be joined safely).
"""
import re
import sys
from collections import Counter

from pypdf import PdfReader

sys.stdout.reconfigure(encoding="utf-8")

src, dst = sys.argv[1], sys.argv[2]
first = int(sys.argv[3]) if len(sys.argv) > 3 else 5   # 1-based first page (skip cover/TOC)
last = int(sys.argv[4]) if len(sys.argv) > 4 else None

reader = PdfReader(src)
last = last or len(reader.pages)

HEADER_Y = 760
FOOTER_Y = 45
PARA_GAP = 22      # normal line pitch is ~17.6pt
CODE_CHAR_W = 5.4  # SourceCodePro 9pt advance width


def seg_kind(font, size):
    f = font or ""
    if size >= 13:
        return "heading"
    if size < 9.5:
        # listings use SourceCodePro (+ NanumGothic for Korean); other small text is footnotes
        return "code" if ("SourceCodePro" in f or "NanumGothic" in f) else "text"
    if "SourceCodePro" in f or ("NanumGothic" in f and 10.2 <= size <= 10.6):
        return "output"
    return "text"


def page_lines(page, page_no):
    segs = []

    def visit(text, cm, tm, fd, fs):
        if not text or not text.strip("\n"):
            return
        x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
        y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
        size = fs * abs(cm[3]) if cm[3] else fs
        font = fd.get("/BaseFont") if fd else None
        segs.append((y, x, text.replace("\n", ""), font, round(size, 1)))

    page.extract_text(visitor_text=visit)

    lines = {}
    for y, x, t, f, s in segs:
        key = next((k for k in lines if abs(k - y) <= 2), y)
        lines.setdefault(key, []).append((x, t, f, s))

    out = []
    for y in sorted(lines, reverse=True):
        parts = sorted(lines[y], key=lambda p: p[0])
        text = "".join(t for _, t, _, _ in parts)
        if y >= HEADER_Y:
            continue
        if y < FOOTER_Y and text.strip().isdigit():
            continue
        kinds = Counter()
        for x, t, f, s in parts:
            if t.strip():
                kinds[seg_kind(f, s)] += len(t.strip())
        if not kinds:
            continue
        size = max(s for _, _, _, s in parts)
        if kinds["heading"]:
            kind = "heading"
        elif kinds["code"] and not kinds["text"] and not kinds["output"]:
            kind = "code"
        elif kinds["output"] and not kinds["text"]:
            kind = "output"
        else:
            kind = "text"
        out.append(dict(kind=kind, x=parts[0][0], y=y, page=page_no, text=text, size=size))
    return out


L = []
for i in range(first - 1, last):
    L.extend(page_lines(reader.pages[i], i + 1))

md = []
i = 0
pending_chapter = None
while i < len(L):
    ln = L[i]
    kind = ln["kind"]

    if kind in ("code", "output"):
        j = i
        while j < len(L) and L[j]["kind"] == kind:
            j += 1
        block = L[i:j]
        base = min(b["x"] for b in block)
        if md and md[-1].strip() == "실행 결과":
            md.pop()
        md += ["", "실행 결과" if kind == "output" else None, "```c" if kind == "code" else "```text"]
        md = [m for m in md if m is not None]
        for b in block:
            indent = max(int(round((b["x"] - base) / CODE_CHAR_W)), 0)
            md.append(" " * indent + b["text"].strip())
        md += ["```", ""]
        i = j
        continue

    if kind == "heading":
        size = ln["size"]
        text = ln["text"]
        j = i + 1
        while j < len(L) and L[j]["kind"] == "heading" and L[j]["size"] == size:
            text += " " + L[j]["text"]
            j += 1
        text = re.sub(r"\s+", " ", text).strip()
        i = j
        if size >= 30 and text.isdigit():          # big chapter number
            pending_chapter = text
            continue
        if pending_chapter:
            md += ["", f"# 제 {pending_chapter} 장 {text}", ""]
            pending_chapter = None
        elif size >= 22:
            md += ["", f"## {text}", ""]
        else:
            md += ["", f"### {text}", ""]
        continue

    # text line: blank line before it when there's a paragraph gap
    prev = L[i - 1] if i > 0 else None
    if prev and prev["kind"] == "text" and prev["page"] == ln["page"] and prev["y"] - ln["y"] > PARA_GAP:
        md.append("")
    t = ln["text"].strip()
    if t.startswith("•"):
        if md and md[-1] != "" and not md[-1].startswith("- "):
            md.append("")
        t = "- " + t[1:].strip()
    md.append(t)
    i += 1

text = "\n".join(md)
text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
open(dst, "w", encoding="utf-8").write(text)
print("wrote", dst, len(text), "chars")
