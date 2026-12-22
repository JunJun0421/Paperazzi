"""Gradio web UI: paste an English CS paper, get a Taiwan Traditional Chinese translation.

Run from the project root:  uv run python -m app.webui
Requires the local llama-server (start_server.bat) on http://127.0.0.1:8080.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import gradio as gr
from docx import Document
from docx.shared import Pt, RGBColor

from app.translator import (
    DEFAULT_URL, GLOSSARY_FILE, ROOT, Block, Translator, is_keep, load_glossary_file, parse_glossary, plan_annotations,
    segment, server_ok,
)

OUT_DIR = ROOT / "outputs"
TERM_STYLES = ["只寫中文", "首次出現寫成「中文（English）」"]
GLOSSARY_HINT = "每行一條，格式：english = 中文；要保留英文不翻就寫 english = 原文"
LATEX = [{"left": "$$", "right": "$$", "display": True}, {"left": "$", "right": "$", "display": False}]


# ---------------------------------------------------------------- rendering
def _merged(blocks: list[Block]) -> list[tuple[Block, str, str, list[str], bool]]:
    """Merge chunks of the same source paragraph back together: (first_block, src, out, issues, done)."""
    groups: dict[int, list[Block]] = {}
    for b in blocks:
        groups.setdefault(b.para_id, []).append(b)
    merged = []
    for bs in groups.values():
        merged.append((
            bs[0],
            " ".join(b.src for b in bs),
            "".join(b.out for b in bs),
            [i for b in bs for i in b.issues],
            all(b.done for b in bs),
        ))
    return merged


def render_translation(blocks: list[Block]) -> str:
    parts = []
    for first, src, out, issues, done in _merged(blocks):
        if not done:
            parts.append("*（翻譯中…）*")
        elif first.kind == "heading":
            parts.append("### " + out)
        elif first.kind == "raw":
            parts.append(src.replace("\n", "  \n"))
        else:
            parts.append(out + (" ⚠️" if issues else ""))
    return "\n\n".join(parts)


def render_bilingual(blocks: list[Block]) -> str:
    parts = []
    for first, src, out, issues, done in _merged(blocks):
        if first.kind == "raw":
            continue
        text = out if done else "*（翻譯中…）*"
        if first.kind == "heading":
            parts.append(f"### {text}\n<sub>{src}</sub>")
        else:
            warn = ("\n\n> ⚠️ " + "；".join(issues)) if issues else ""
            parts.append(f"<sub>{src}</sub>\n\n{text}{warn}")
    return "\n\n---\n\n".join(parts)


def render_report(blocks: list[Block], elapsed: float | None = None) -> str:
    merged = [m for m in _merged(blocks) if m[0].kind != "raw"]
    flagged = [m for m in merged if m[3]]
    head = f"共 {len(merged)} 段"
    if elapsed is not None:
        head += f"，耗時 {elapsed:.0f} 秒"
    if not flagged:
        return head + "，自動檢查全部通過 ✅\n\n自動檢查只能抓到數字、引用、公式、殘留英文與明顯過短的譯文，語意正確性仍需人工確認。"
    lines = [head + f"，**{len(flagged)} 段需要人工確認**（已自動重試仍未通過）：", ""]
    for i, (first, src, out, issues, _) in enumerate(flagged, 1):
        lines.append(f"**{i}.** {'；'.join(issues)}")
        lines.append(f"> {src[:300]}{'…' if len(src) > 300 else ''}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- export
def export_files(blocks: list[Block], title: str) -> list[str]:
    OUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = OUT_DIR / f"{title}-{stamp}"
    md_path = base.with_suffix(".md")
    md_path.write_text(render_translation(blocks).replace(" ⚠️", ""), encoding="utf-8")

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.element.rPr.rFonts.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia", "Microsoft JhengHei")
    style.font.size = Pt(11)
    for first, src, out, issues, _ in _merged(blocks):
        if first.kind == "heading":
            doc.add_heading(out, level=2)
            continue
        if first.kind == "raw":
            [doc.add_paragraph(line) for line in src.splitlines() if line.strip()]
            continue
        p = doc.add_paragraph()
        r = p.add_run(src)
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
        p2 = doc.add_paragraph(out)
        if issues:
            w = p2.add_run("  ⚠ " + "；".join(issues))
            w.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
            w.font.size = Pt(9)
    docx_path = base.with_name(base.name + "-雙語對照.docx")
    doc.save(docx_path)
    return [str(md_path), str(docx_path)]


# ---------------------------------------------------------------- main action
def run(text, extra_glossary, keep_refs, workers, retries, term_style):
    if not text or not text.strip():
        raise gr.Error("請先貼上要翻譯的論文內容")
    if not server_ok():
        raise gr.Error("找不到本機翻譯伺服器（127.0.0.1:8080），請先執行 start_webui.bat")

    glossary = load_glossary_file()
    glossary.update(parse_glossary(extra_glossary or ""))
    blocks = segment(text, keep_references=keep_refs)
    todo = [b for b in blocks if not b.done]
    if not todo:
        raise gr.Error("沒有找到可翻譯的段落")

    bilingual = term_style != TERM_STYLES[0]
    plan = plan_annotations([b.src if b.kind == "para" else "" for b in todo], glossary) if bilingual else [None] * len(todo)
    annotate = {id(b): a for b, a in zip(todo, plan)}
    translator = Translator()
    start = time.time()
    status = lambda n: f"翻譯中… {n}/{len(todo)} 段"
    yield status(0), render_translation(blocks), render_bilingual(blocks), "", None

    def work(b: Block):
        b.out, b.issues = translator.translate(b.src, glossary, heading=b.kind == "heading", retries=int(retries),
                                               annotate=annotate[id(b)])
        b.done = True

    finished = 0
    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        futures = [pool.submit(work, b) for b in todo]
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as e:  # keep going; show the error on the remaining blocks
                for b in todo:
                    if not b.done:
                        b.out, b.issues, b.done = "", [f"翻譯失敗：{e}"], True
            finished += 1
            yield status(finished), render_translation(blocks), render_bilingual(blocks), render_report(blocks), None

    elapsed = time.time() - start
    first_words = "-".join(todo[0].src.split()[:4])
    title = "".join(c for c in first_words if c.isalnum() or c == "-")[:40] or "paper"
    files = export_files(blocks, title)
    yield (f"完成：{len(todo)} 段，{elapsed:.0f} 秒", render_translation(blocks), render_bilingual(blocks),
           render_report(blocks, elapsed), files)


# ---------------------------------------------------------------- PDF (layout-preserving, via BabelDOC + our pipeline)
BABELDOC = ROOT / "tools/babeldoc/.venv/Scripts/babeldoc.exe"
PROXY_PORT = 8090
EXTRA_BABELDOC_ARGS: list[str] = []


def ensure_pdf_proxy():
    """Run app.pdf_proxy (BabelDOC -> our Translator) in a background thread of this process."""
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", PROXY_PORT)) == 0:
            return
    from app import pdf_proxy
    threading.Thread(target=pdf_proxy.serve, args=(PROXY_PORT,), daemon=True).start()
    time.sleep(0.5)


def _babeldoc(src: Path, out_dir: Path, pages: str, layout: str, font: str, what: str):
    """Run BabelDOC (through our proxy) on `src`; yields progress text, returns the dual PDF path."""
    from app import pdf_proxy
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(BABELDOC), "--files", str(src), "--lang-in", "en", "--lang-out", "zh-TW",
           "--openai", "--openai-model", "paperazzi", "--openai-base-url", f"http://127.0.0.1:{PROXY_PORT}/v1",
           "--openai-api-key", "local", "--no-auto-extract-glossary", "--disable-rich-text-translate",
           "--add-formula-placehold-hint", "--ignore-cache", "--no-mono",
           *EXTRA_BABELDOC_ARGS, "--qps", "20", "--pool-max-workers", "4", "--output", str(out_dir),
           "--primary-font-family", "sans-serif" if font.startswith("黑體") else "serif"]
    if pages and pages.strip():
        cmd += ["--pages", pages.strip()]
    if layout.startswith("交替"):
        cmd.append("--use-alternating-pages-dual")
    before = pdf_proxy.stats["paragraphs"]
    log_lines: list[str] = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", cwd=str(ROOT))
    threading.Thread(target=lambda: [log_lines.append(l) for l in proc.stdout], daemon=True).start()
    start = time.time()
    try:
        while proc.poll() is None:
            yield f"{what}… 已翻譯 {pdf_proxy.stats['paragraphs'] - before} 段，經過 {time.time() - start:.0f} 秒"
            time.sleep(1)
    finally:
        if proc.poll() is None:  # cancelled
            proc.kill()
    tail = "".join(log_lines[-15:])[-800:]
    if proc.returncode != 0:
        raise gr.Error(f"PDF 翻譯失敗（代碼 {proc.returncode}）。\n{tail}")
    hit = sorted(out_dir.glob("*.dual.pdf"))
    if not hit:
        raise gr.Error(f"PDF 排版引擎沒有產生輸出檔。最後的訊息：\n{tail}")
    return hit[0]


def _relay(gen, wrap):
    """`yield from` for a sub-generator whose progress messages need wrapping; returns its return value."""
    try:
        while True:
            try:
                msg = next(gen)
            except StopIteration as e:
                return e.value
            yield wrap(msg)
    finally:
        gen.close()  # cancelled from the UI: let the sub-generator kill BabelDOC


REPAIR_KINDS = {"scatter", "overlap"}  # what a fresh layout pass can fix (font shrink and English cannot)
MAX_REPAIR_PAGES = 8


def _repair(src: Path, out_dir: Path, pdf: Path, issues, layout: str, font: str, wrap):
    """Re-run BabelDOC on pages with scattered formulas / overlapping text and splice in better pages.

    BabelDOC groups formula pieces differently depending on which pages it processes together, so a page that came
    out scattered in the full run is often clean when redone on its own. First all bad pages in one run, then each
    still-bad page alone; a page is replaced only if the new one has fewer problems. Returns (fixed, still_bad)."""
    import pymupdf
    from app.pdf_check import check_pdf
    alternating = layout.startswith("交替")
    score = {}
    for i in issues:
        if i.kind in REPAIR_KINDS:
            score[i.page] = score.get(i.page, 0) + 1
    bad = sorted(score)[:MAX_REPAIR_PAGES]
    if not bad:
        return [], []
    orig_no = (lambda q: q // 2) if alternating else (lambda q: q)  # output page -> original page (1-based)
    doc = pymupdf.open(str(pdf))
    keep_open, fixed = [], set()
    rounds = [bad] + ([[q] for q in bad] if len(bad) > 1 else [])
    for n, group in enumerate(rounds, 1):
        todo = [q for q in group if score[q] > 0]
        if not todo:
            continue
        label = f"自動修復第 {'、'.join(str(orig_no(q)) for q in todo)} 頁（重新排版）"
        try:
            rdual = yield from _relay(_babeldoc(src, out_dir / f"repair{n}", ",".join(str(orig_no(q)) for q in todo),
                                                layout, font, label), wrap)
        except gr.Error:
            continue
        rdoc = pymupdf.open(str(rdual))
        if len(rdoc) != len(doc):
            continue
        keep_open.append(rdoc)
        new_issues = check_pdf(rdual, alternating=alternating)
        for q in todo:
            now = sum(1 for i in new_issues if i.page == q and i.kind in REPAIR_KINDS)
            if now < score[q]:
                doc.delete_page(q - 1)
                doc.insert_pdf(rdoc, from_page=q - 1, to_page=q - 1, start_at=q - 1)
                score[q] = now
                fixed.add(q)
    if fixed:
        tmp = pdf.with_suffix(".repaired.pdf")
        doc.save(str(tmp), garbage=4, deflate=True)  # garbage=4 merges the fonts each spliced page brought along
        doc.close()
        os.replace(tmp, pdf)
    else:
        doc.close()
    for d in keep_open:
        d.close()
    for d in out_dir.glob("repair*"):
        shutil.rmtree(d, ignore_errors=True)
    return sorted(fixed), [q for q in bad if score[q] > 0]  # output-PDF page numbers, like the check report


def run_pdf(pdf_path, pages, layout, font, extra_glossary, term_style, keep_refs=True, auto_repair=True):
    if not pdf_path:
        raise gr.Error("請先上傳論文 PDF")
    if not server_ok():
        raise gr.Error("找不到本機翻譯伺服器（127.0.0.1:8080），請先執行 start_webui.bat")
    if not BABELDOC.exists():
        raise gr.Error(f"找不到 PDF 排版引擎：{BABELDOC}")
    ensure_pdf_proxy()
    from app import pdf_proxy
    from app.pdf_check import check_pdf, snapshots, summarize
    pdf_proxy.glossary = {**load_glossary_file(), **parse_glossary(extra_glossary or "")}
    pdf_proxy.bilingual_terms = term_style != TERM_STYLES[0]
    pdf_proxy.seen_terms.clear()
    pdf_proxy.planned.clear()
    pdf_proxy.keep_references = bool(keep_refs)
    # Windows paths are limited to 260 characters and BabelDOC fails silently past that, so BabelDOC works on a short
    # copy ("_input.pdf") in a timestamp folder; the result is renamed to the original file name afterwards.
    name = "".join(c for c in Path(pdf_path).name if c not in '<>:"/\\|?*').strip() or "paper.pdf"
    if len(name) > 180:
        name = name[:176].rstrip(" .") + ".pdf"
    out_dir = OUT_DIR / "pdf" / datetime.now().strftime('%Y%m%d-%H%M%S')
    out_dir.mkdir(parents=True, exist_ok=True)
    src = out_dir / "_input.pdf"  # kept until auto-repair is done (it re-runs pages from it)
    shutil.copyfile(pdf_path, src)
    alternating = layout.startswith("交替")
    before = dict(pdf_proxy.stats)
    start = time.time()
    dual = yield from _relay(_babeldoc(src, out_dir, pages, layout, font, "排版分析與翻譯中"),
                             lambda m: (m, None, None, None))
    s = {k: pdf_proxy.stats[k] - before[k] for k in before}  # the first pass only (repairs re-translate pages)
    dst = out_dir / (name if name != src.name else "paper.pdf")  # same file name as the uploaded PDF
    shutil.move(str(dual), dst)
    files = [str(dst)]
    elapsed = time.time() - start
    yield f"翻譯完成（{elapsed:.0f} 秒），正在檢查排版…", files, None, None

    repair_note = ""
    try:
        issues = check_pdf(dst, alternating=alternating)
        if auto_repair and any(i.kind in REPAIR_KINDS for i in issues):
            fixed, still = yield from _repair(src, out_dir, dst, issues, layout, font,
                                              lambda m: (m, files, None, None))
            if fixed or still:
                repair_note = ("自動修復：" + (f"第 {'、'.join(map(str, fixed))} 頁已重新排版並替換" if fixed else "")
                               + ("；" if fixed and still else "")
                               + (f"第 {'、'.join(map(str, still))} 頁重排後仍有問題" if still else "") + "。\n\n")
            if fixed:
                issues = check_pdf(dst, alternating=alternating)
        shot_dir = Path(tempfile.mkdtemp(prefix="paperazzi_check_"))  # not next to the PDF: outputs keep only the PDF
        shots = snapshots(dst, issues, shot_dir)
        check_note = summarize(issues) + (f"（只顯示前 {len(shots)} 處）" if len(issues) > len(shots) else "")
    except gr.Error:
        raise
    except Exception as e:  # the check is advisory: never lose the translated PDF over it
        shots, check_note = [], f"排版自動檢查失敗：{e}"
    src.unlink(missing_ok=True)

    import pymupdf
    with pymupdf.open(str(dst)) as d:
        preview = str(out_dir / "preview.png")
        d[0].get_pixmap(dpi=80).save(preview)
    note = (f"完成：{s['paragraphs']} 段，{time.time() - start:.0f} 秒"
            + (f"；行內公式 {s['formulas']} 個原樣保留（不經翻譯）" if s["formulas"] else "")
            + (f"；{s['flagged']} 段自動檢查未完全通過" if s["flagged"] else "，自動檢查全部通過")
            + (f"；{s['partial_en']} 句因公式遺失而保留英文" if s["partial_en"] else "")
            + (f"；{s['fallback_en']} 段因公式遺失而保留英文" if s["fallback_en"] else "")
            + (f"；參考文獻 {s['references']} 段保留原文" if s["references"] else "")
            + "\n\n" + repair_note + check_note)
    yield note, files, preview, shots or None


def server_model() -> str:
    """Name of the GGUF (and LoRA) the running llama-server loaded, e.g. 'paperazzi-9b-Q4_K_M'."""
    try:
        import httpx
        from app.translator import DEFAULT_URL
        base = DEFAULT_URL.rsplit("/v1", 1)[0]
        name = Path(httpx.get(base + "/props", timeout=2).json().get("model_path", "")).stem
        loras = httpx.get(base + "/lora-adapters", timeout=2).json()
        return name + (" + LoRA" if loras else "") if name else "未知"
    except Exception:
        return "未知"


def status_text():
    ok = server_ok()
    g = load_glossary_file()
    n, k = len(g), sum(is_keep(en, zh) for en, zh in g.items())
    return (f"{'🟢 翻譯伺服器運作中' if ok else '🔴 翻譯伺服器未啟動，請執行 start_webui.bat'}"
            f"　｜　模型 {server_model() if ok else '—'}（本機）　｜　術語表 {n} 條{f'（其中 {k} 條保留原文）' if k else ''}（{GLOSSARY_FILE.relative_to(ROOT)}）")


# ---------------------------------------------------------------- layout
with gr.Blocks(title="Paperazzi 資工論文翻譯") as demo:
    gr.Markdown("# Paperazzi 資工論文翻譯（英 → 台灣繁中）\n貼上論文文字，或上傳 PDF 取得保留原排版的中英對照 PDF。模型在本機翻譯，內容不會上傳。")
    status = gr.Markdown(status_text())
    with gr.Tabs():
        with gr.Tab("貼上文字"):
            with gr.Row():
                with gr.Column(scale=1):
                    src = gr.Textbox(label="英文原文", lines=24, max_lines=40,
                                     placeholder="直接貼上論文內容。從 PDF 複製的斷行與連字號會自動處理；段落間有空行時切分最準確。")
                    with gr.Accordion("設定", open=False):
                        extra = gr.Textbox(label=f"本篇額外術語（{GLOSSARY_HINT}）", lines=4,
                                           placeholder="message passing = 訊息傳遞\nheterophily = 異質性\nattention = 原文")
                        term_style = gr.Radio(TERM_STYLES, value=TERM_STYLES[0], label="術語譯法",
                                              info="中英並列只在每個術語全文第一次出現時加英文；常用詞（資料、使用者…）不加")
                        keep_refs = gr.Checkbox(value=True, label="參考文獻（References 之後）保留原文不翻譯")
                        workers = gr.Slider(1, 4, value=4, step=1, label="同時翻譯段數")
                        retries = gr.Slider(0, 3, value=2, step=1, label="自動檢查未通過時重試次數")
                    with gr.Row():
                        go = gr.Button("翻譯", variant="primary")
                        stop = gr.Button("停止")
                        clear = gr.Button("清除")
                with gr.Column(scale=1):
                    progress = gr.Markdown("")
                    with gr.Tabs():
                        with gr.Tab("譯文"):
                            out_md = gr.Markdown(latex_delimiters=LATEX, height=640)
                        with gr.Tab("雙語對照"):
                            bi_md = gr.Markdown(latex_delimiters=LATEX, height=640)
                        with gr.Tab("檢查報告"):
                            report_md = gr.Markdown()
                    files = gr.File(label="下載（Markdown 譯文、Word 雙語對照）", file_count="multiple")

        with gr.Tab("PDF 檔案（保留原排版）"):
            gr.Markdown("上傳英文論文 PDF，輸出**保留原始排版**的中英對照 PDF（左原文、右中文），檔名與原檔相同。"
                        "圖表、公式留在原位；翻譯仍由本機模型完成，套用術語表與自動檢查。")
            with gr.Row():
                with gr.Column(scale=1):
                    pdf_in = gr.File(label="論文 PDF", file_types=[".pdf"], type="filepath")
                    with gr.Accordion("設定", open=False):
                        pdf_pages = gr.Textbox(label="只翻部分頁面（留空＝全部，例如 1-5 或 1,3,6-8）")
                        pdf_layout = gr.Radio(["左右並排（左原文、右中文）", "交替頁（原文頁、中文頁輪流）"],
                                              value="左右並排（左原文、右中文）", label="雙語對照版面")
                        pdf_font = gr.Radio(["明體（襯線）", "黑體（無襯線）"], value="明體（襯線）", label="中文字型")
                        pdf_extra = gr.Textbox(label=f"本篇額外術語（{GLOSSARY_HINT}）", lines=3,
                                               placeholder="attention = 原文")
                        pdf_keep_refs = gr.Checkbox(value=True, label="參考文獻保留原文不翻譯")
                        pdf_repair = gr.Checkbox(value=True, label="自動修復公式散開／文字重疊的頁（單獨重新排版，每頁約多 10～20 秒）")
                        pdf_term_style = gr.Radio(TERM_STYLES, value=TERM_STYLES[0], label="術語譯法",
                                                  info="中英並列會讓中文變長，窄欄位的字會縮小一些")
                    with gr.Row():
                        pdf_go = gr.Button("翻譯 PDF", variant="primary")
                        pdf_stop = gr.Button("停止")
                with gr.Column(scale=1):
                    pdf_progress = gr.Markdown("")
                    pdf_files = gr.File(label="下載（中英對照 PDF）", file_count="multiple")
                    pdf_check = gr.Gallery(label="排版檢查：標出的位置請對照原文確認", columns=1, height=420,
                                           object_fit="contain")
                    pdf_preview = gr.Image(label="第 1 頁預覽", height=420)

    event = go.click(run, [src, extra, keep_refs, workers, retries, term_style], [progress, out_md, bi_md, report_md, files])
    event.then(status_text, None, status)
    stop.click(None, None, None, cancels=[event])
    clear.click(lambda: ("", "", "", "", "", None), None, [src, progress, out_md, bi_md, report_md, files])
    pdf_event = pdf_go.click(run_pdf, [pdf_in, pdf_pages, pdf_layout, pdf_font, pdf_extra, pdf_term_style, pdf_keep_refs, pdf_repair],
                             [pdf_progress, pdf_files, pdf_preview, pdf_check])
    pdf_event.then(status_text, None, status)
    pdf_stop.click(None, None, None, cancels=[pdf_event])
    demo.load(status_text, None, status)


if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
