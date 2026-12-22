"""Automatic layout check of a BabelDOC bilingual PDF: finds the spots a reader should look at.

Formulas themselves are never translated: inline formulas travel as {vN} placeholders (the proxy verifies every
one comes back exactly once) and BabelDOC redraws the original glyphs; display formulas are left untouched. What
can still go wrong is the *layout* BabelDOC produces, so this module compares each translated page with its
original and reports:

  scatter   a big horizontal hole inside a translated text row where the original has continuous text
            (BabelDOC glued distant formula pieces into one formula and drew them at their old offsets)
  overlap   glyphs drawn on top of each other
  shrink    a translated paragraph whose font is much smaller than the body text (text did not fit its box)
  english   a paragraph left in English (not counting the bibliography, which is kept on purpose)

    uv run python -m app.pdf_check paper.pdf [--alternating]
"""
from __future__ import annotations

import re
import statistics as st
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

CJK = re.compile(r"[　-鿿＀-￯]")
LATIN_WORD = re.compile(r"[A-Za-z]{2,}")
KIND_ZH = {"scatter": "公式碎片散開", "overlap": "文字重疊", "shrink": "字型縮得太小", "english": "段落未翻譯"}


@dataclass
class Issue:
    page: int  # 1-based page of the output PDF
    kind: str
    rect: pymupdf.Rect  # on the output page
    detail: str


def _chars(page: pymupdf.Page, x0: float, x1: float) -> list[dict]:
    out = []
    for b in page.get_text("rawdict")["blocks"]:
        for line in b.get("lines", []):
            if abs(line["dir"][1]) > 0.01:  # rotated text (arXiv side stamp, axis labels): not body text
                continue
            for s in line["spans"]:
                for c in s["chars"]:
                    if c["c"].strip() and x0 <= c["bbox"][0] < x1:
                        out.append({"c": c["c"], "bbox": pymupdf.Rect(c["bbox"]), "size": s["size"], "font": s["font"]})
    return out


def _rows(chars: list[dict]) -> list[list[dict]]:
    """Group glyphs into visual rows by vertical centre (tolerance: a third of the font size)."""
    rows: list[list[dict]] = []
    for ch in sorted(chars, key=lambda c: (c["bbox"].y0 + c["bbox"].y1) / 2):
        cy = (ch["bbox"].y0 + ch["bbox"].y1) / 2
        if rows:
            r = rows[-1]
            ry = st.median((c["bbox"].y0 + c["bbox"].y1) / 2 for c in r)
            if abs(cy - ry) <= max(ch["size"], 4) / 3:
                r.append(ch)
                continue
        rows.append([ch])
    return [sorted(r, key=lambda c: c["bbox"].x0) for r in rows]


def _covered(orig: list[dict], x0: float, x1: float, y0: float, y1: float, need: float = 0.6) -> bool:
    """Does the original page have text running through [x0, x1] at this height (i.e. no hole there)?"""
    xs = sorted((c["bbox"].x0, c["bbox"].x1) for c in orig if c["bbox"].y1 > y0 and c["bbox"].y0 < y1
                and c["bbox"].x1 > x0 and c["bbox"].x0 < x1)
    if not xs:
        return False
    span, cur = 0.0, None
    for a, b in xs:
        a, b = max(a, x0), min(b, x1)
        if cur and a <= cur[1] + 6:
            cur[1] = max(cur[1], b)
        else:
            if cur:
                span += cur[1] - cur[0]
            cur = [a, b]
    span += cur[1] - cur[0]
    return span >= need * (x1 - x0)


def _source_glyph(orig: list[dict], g: dict, shift: float) -> dict | None:
    """The original glyph a kept (non-translated) glyph was copied from: same character, same x, nearest y."""
    x = g["bbox"].x0 - shift
    cands = [c for c in orig if c["c"] == g["c"] and abs(c["bbox"].x0 - x) < 1.5]
    return min(cands, key=lambda c: abs(c["bbox"].y0 - g["bbox"].y0)) if cands else None


def _gutters(orig: list[dict], x0: float, x1: float) -> list[tuple[float, float]]:
    """Empty vertical bands between text columns of the original (x ranges), found from a glyph histogram."""
    bins = [0] * (int((x1 - x0) / 2) + 1)
    for c in orig:
        for k in range(int((c["bbox"].x0 - x0) / 2), int((c["bbox"].x1 - x0) / 2) + 1):
            if 0 <= k < len(bins):
                bins[k] += 1
    top = max(bins) or 1
    out, start = [], None
    for k, n in enumerate(bins + [top]):
        mid = 0.2 * len(bins) <= k <= 0.8 * len(bins)
        if n <= 0.08 * top and mid:  # titles, figures and footers cross the gutter a little
            start = k if start is None else start
        else:
            if start is not None and (k - start) * 2 >= 6:
                out.append((x0 + start * 2, x0 + k * 2))
            start = None
    return out


def _run_len(row: list[dict], i: int, step: int, size: float) -> int:
    """Number of consecutive non-Chinese glyphs from row[i] in direction `step` (stops at Chinese or a big gap)."""
    n = 0
    while 0 <= i < len(row) and not CJK.match(row[i]["c"]):
        n += 1
        j = i + step
        if 0 <= j < len(row):
            a, b = (row[i], row[j]) if step > 0 else (row[j], row[i])
            if b["bbox"].x0 - a["bbox"].x1 > 2 * size:
                break
        i = j
    return n


def check_pair(orig_page: pymupdf.Page, ox: float, trans_page: pymupdf.Page, tx: float, width: float,
               out_page_no: int, doc_gutters: list[tuple[float, float]] | None = None) -> list[Issue]:
    """Compare original text (x in [ox, ox+width) of orig_page) with its translation (x in [tx, tx+width))."""
    orig = _chars(orig_page, ox, ox + width)
    trans = _chars(trans_page, tx, tx + width)
    if not orig or sum(bool(CJK.match(c["c"])) for c in trans) < 20:  # page not translated (outside --pages)
        return []
    shift = tx - ox
    issues: list[Issue] = []
    body = st.median(c["size"] for c in orig)
    gutters = _gutters(orig, ox, ox + width) or [(g0 + ox, g1 + ox) for g0, g1 in (doc_gutters or [])]

    # scatter: big hole in a translated row, where the original has continuous text at that height
    for row in _rows(trans):
        if sum(bool(CJK.match(c["c"])) for c in row) < 2:  # only text rows (skip sub/superscripts, display math)
            continue
        for k, (a, b) in enumerate(zip(row, row[1:])):
            gap = b["bbox"].x0 - a["bbox"].x1
            size = max(a["size"], b["size"])
            if gap > 4 * size and (not CJK.match(a["c"]) or not CJK.match(b["c"])):
                if any(a["bbox"].x1 - shift <= g1 and b["bbox"].x0 - shift >= g0 for g0, g1 in gutters):
                    continue  # the hole is just the space between two text columns
                piece = _run_len(row, k + 1, 1, size) if not CJK.match(b["c"]) else _run_len(row, k, -1, size)
                if piece > 6:  # long English (figure label, URL): not a formula fragment
                    continue
                y0, y1 = min(a["bbox"].y0, b["bbox"].y0), max(a["bbox"].y1, b["bbox"].y1)
                # Kept glyphs sit at their original x; look at the original *where that glyph came from*: a table
                # cell has empty space beside it there too, a formula piece torn out of a sentence does not.
                g = b if not CJK.match(b["c"]) else a
                src = _source_glyph(orig, g, shift)
                if src:  # the original right next to that glyph, on the side facing the hole
                    w = 2.5 * size
                    gx0, gx1 = (src["bbox"].x0 - w, src["bbox"].x0) if g is b else (src["bbox"].x1, src["bbox"].x1 + w)
                    torn = _covered(orig, gx0, gx1, src["bbox"].y0, src["bbox"].y1, need=0.4)
                else:
                    torn = _covered(orig, a["bbox"].x1 - shift, b["bbox"].x0 - shift, y0, y1)
                if torn:
                    r = pymupdf.Rect(row[0]["bbox"].x0, y0, row[-1]["bbox"].x1, y1)
                    issues.append(Issue(out_page_no, "scatter", r, "".join(c["c"] for c in row)[:60]))
                    break

    # overlap: glyph boxes intersecting by more than 35% of the smaller one
    for row in _rows(trans):
        for a, b in zip(row, row[1:]):
            inter = a["bbox"] & b["bbox"]
            if inter.is_empty:
                continue
            small = min(a["bbox"].get_area(), b["bbox"].get_area()) or 1
            # Latin kerning (f/i, W/.) overlaps a little by design: only collisions involving Chinese count
            if inter.get_area() > 0.35 * small and a["c"] != b["c"] and (CJK.match(a["c"]) or CJK.match(b["c"])):
                issues.append(Issue(out_page_no, "overlap", a["bbox"] | b["bbox"], f"{a['c']} / {b['c']}"))

    # shrink + english, per translated text block
    for b in trans_page.get_text("dict")["blocks"]:
        spans = [s for line in b.get("lines", []) for s in line["spans"]
                 if tx <= s["bbox"][0] < tx + width and s["text"].strip()]
        if not spans:
            continue
        text = "".join(s["text"] for s in spans)
        n_cjk = len(CJK.findall(text))
        rect = pymupdf.Rect(b["bbox"])
        if n_cjk >= 40:
            size = st.median(s["size"] for s in spans if CJK.search(s["text"])) if any(CJK.search(s["text"]) for s in spans) else body
            if size < 0.8 * body:
                issues.append(Issue(out_page_no, "shrink", rect, f"{size:.1f}pt／內文 {body:.1f}pt"))
        elif n_cjk < 3 and len(LATIN_WORD.findall(text)) >= 12:
            from app.pdf_proxy import REF_VENUE_RE, YEAR_RE, looks_like_references
            if not looks_like_references(text) and not (YEAR_RE.search(text) and REF_VENUE_RE.search(text)):
                issues.append(Issue(out_page_no, "english", rect, text[:60]))
    return _dedupe(issues)


def _dedupe(issues: list[Issue]) -> list[Issue]:
    kept: list[Issue] = []
    for i in issues:
        if not any(k.kind == i.kind and k.page == i.page and k.rect.intersects(i.rect) for k in kept):
            kept.append(i)
    return kept


REF_HEAD = re.compile(r"^\s*(?:\d+\.?\s*)?(?:參考文獻|References|REFERENCES|Bibliography)\s*$")


def _refs_start(doc: pymupdf.Document) -> tuple[int, float] | None:
    """(page number, y) of the bibliography heading: English after it is expected (references kept as-is)."""
    for i, page in enumerate(doc):
        for b in page.get_text("dict")["blocks"]:
            text = "".join(s["text"] for line in b.get("lines", []) for s in line["spans"])
            if REF_HEAD.match(text):
                return i + 1, b["bbox"][1]
    return None


def check_pdf(path: str | Path, alternating: bool = False) -> list[Issue]:
    doc = pymupdf.open(str(path))
    issues: list[Issue] = []
    if alternating:  # original page, translated page, original page, ...
        for i in range(0, len(doc) - 1, 2):
            w = doc[i].rect.width
            issues += check_pair(doc[i], 0, doc[i + 1], 0, w, i + 2)
    else:  # side by side: original left half, translation right half
        # a page whose columns are bridged by a title or wide figure borrows the document's usual column gutter
        found = [tuple(_gutters(_chars(p, 0, p.rect.width / 2), 0, p.rect.width / 2)) for p in doc]
        common = Counter(g for g in found if g).most_common(1)
        doc_gutters = list(common[0][0]) if common else []
        for i, page in enumerate(doc):
            w = page.rect.width / 2
            issues += check_pair(page, 0, page, w, w, i + 1, doc_gutters)
    refs = _refs_start(doc)
    if refs:
        issues = [i for i in issues if not (i.kind == "english" and (i.page, i.rect.y0) > refs)]
    return issues


def summarize(issues: list[Issue]) -> str:
    if not issues:
        return "排版自動檢查：沒有發現公式散開、文字重疊、字型過小或漏翻的段落 ✅"
    by = {}
    for i in issues:
        by.setdefault(i.kind, []).append(i.page)
    parts = [f"{KIND_ZH[k]} {len(v)} 處（第 {'、'.join(map(str, sorted(set(v))))} 頁）" for k, v in by.items()]
    return "排版自動檢查：" + "；".join(parts) + "。下方是標出的位置，請對照原文確認。"


def snapshots(path: str | Path, issues: list[Issue], out_dir: Path, limit: int = 12) -> list[tuple[str, str]]:
    """Crop each issue (with some context) to a PNG, red box drawn on it; returns (png, caption) pairs."""
    doc = pymupdf.open(str(path))
    shots = []
    for n, i in enumerate(issues[:limit], 1):
        page = doc[i.page - 1]
        page.draw_rect(i.rect + (-2, -2, 2, 2), color=(1, 0, 0), width=1.2)
        clip = pymupdf.Rect(i.rect.x0 - 40, i.rect.y0 - 45, i.rect.x1 + 40, i.rect.y1 + 45) & page.rect
        clip.x0 = min(clip.x0, max(page.rect.x0, i.rect.x0 - 40))
        png = out_dir / f"check_{n:02d}.png"
        page.get_pixmap(dpi=130, clip=clip).save(str(png))
        shots.append((str(png), f"第 {i.page} 頁：{KIND_ZH[i.kind]}（{i.detail}）"))
    return shots


if __name__ == "__main__":
    found = check_pdf(sys.argv[1], alternating="--alternating" in sys.argv)
    print(summarize(found))
    for i in found:
        print(f"  p{i.page} {i.kind:8s} {[round(v) for v in i.rect]} {i.detail}")
