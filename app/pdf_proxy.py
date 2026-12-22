"""OpenAI-compatible proxy that lets BabelDOC (layout-preserving PDF translation) use OUR translation pipeline.

BabelDOC sends batches as a JSON array inside one prompt ({"id", "input", "layout_label"}), with formulas and
citations replaced by {v1}, {v2}, ... This proxy unpacks the batch and translates every paragraph with
app.translator.Translator (the fine-tuned model's own prompt format, glossary, QA checks and retries), mapping
{vN} <-> $formula$ (when BabelDOC's --add-formula-placehold-hint tells us the formula text) or ⟦MATH_N⟧ (the
placeholder style the model was trained to keep). Anything else is forwarded unchanged.

    uv run python -m app.pdf_proxy            # listens on 127.0.0.1:8090, upstream llama-server on :8080
"""
from __future__ import annotations

import ast
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.translator import (  # noqa: E402
    DEFAULT_URL, Translator, load_glossary_file, plan_annotations, split_sentences,
)

UPSTREAM = DEFAULT_URL.rsplit("/v1", 1)[0]
PORT = 8090
MARKER = "## Here is the input:"
PH_RE = re.compile(r"\{v(\d+)\}")
HEADING_LABELS = {"title", "doc_title", "paragraph_title", "section_title", "abstract_title"}

translator = Translator()
glossary = load_glossary_file()
pool = ThreadPoolExecutor(8)
stats = {"paragraphs": 0, "fallback_en": 0, "flagged": 0, "partial_en": 0, "references": 0, "formulas": 0}
lock = threading.Lock()
bilingual_terms = False  # 中文（English） on a term's first appearance; set per run by the web UI
seen_terms: set[str] = set()  # terms already annotated in this run (reset by the web UI)
planned: dict[str, set[str]] = {}  # paragraph text -> its annotations in this run (reset by the web UI)
keep_references = True  # bibliography blocks stay in English; set per run by the web UI


def needs_translation(text: str) -> bool:
    bare = PH_RE.sub("", text)
    return len(re.findall(r"[A-Za-z]{2,}", bare)) >= 1


# ---------------------------------------------------------------- references
# "Rajpurkar, P.;" / "D. Loreti," / "Ashish Vaswani," / venue words / "2017. ": a block made of these is a
# bibliography, kept in English (same default as the text tab).
REF_NAME_RE = re.compile(r"\b[A-Z][A-Za-z'’\-]+,\s(?:[A-Z]\.\s?){1,3}(?=[;,]|\s(?:and|&)\s|\s(?:19|20)\d{2})"
                         r"|\b(?:[A-Z]\.\s?){1,3}[A-Z][A-Za-z'’\-]+(?=,|\set\sal)"
                         r"|\b[A-Z][a-z]+(?:\s[A-Z]\.)?(?:\s[A-Z][A-Za-z'’\-]+){1,2},(?=\s?(?:and\s)?[A-Z])")
REF_VENUE_RE = re.compile(r"\bIn Proceedings\b|\bProc\.|\barXiv\b|\bDOI\b|\bdoi\b|\bpp\.\s?\d|\bvol\.\s?\d|\bin:\s"
                          r"|\bConference\b|\bJournal\b|\bTransactions\b|\bpreprint\b|\(Eds?\.\)|https?://"
                          r"|\bAssociation for\b|\bSymposium\b|\bWorkshop\b")
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}[a-z]?\b")


def looks_like_references(text: str) -> bool:
    words = len(text.split())
    hits = len(REF_NAME_RE.findall(text)) + len(REF_VENUE_RE.findall(text))
    if hits * 12 < words:
        return False
    return (hits >= 3 and bool(YEAR_RE.search(text))) or hits >= 6 or (hits >= 2 and words < 40 and bool(YEAR_RE.search(text)))


# ---------------------------------------------------------------- formulas
# With --add-formula-placehold-hint BabelDOC tells us what each {vN} contains ({'{v1}': 'τ ='}). Formula text is
# shown to the model as inline math ($τ =$), which it was trained to read and copy verbatim, so it knows that
# "{v1} 0.718" already says "τ = 0.718" (instead of guessing "{v1}為 0.718"). Bullets, URLs and unknown
# placeholders stay opaque (⟦MATH_N⟧).
MATH_CHARS = re.compile(r"[A-Za-z0-9Ͱ-Ͽ℀-⋿=<>±×÷·∆∇√∞^_|]")
SPAN_RE = re.compile(r"\$([^$]+)\$")
MATH_PH_RE = re.compile(r"⟦MATH_(\d+)⟧")


def parse_hint(hint) -> dict[str, str]:
    if isinstance(hint, dict):
        return {str(k): str(v) for k, v in hint.items()}
    try:
        d = ast.literal_eval(hint) if hint else {}
    except (ValueError, SyntaxError):
        return {}
    return {str(k): str(v) for k, v in d.items()} if isinstance(d, dict) else {}


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def encode(text: str, hint: dict[str, str], opaque: bool = False) -> tuple[str, dict[str, str | None]]:
    """{vN} -> $formula$ (known, math-like) or ⟦MATH_N⟧. Returns model input and {N: formula or None}."""
    use_math = not opaque and "$" not in PH_RE.sub("", text)  # a literal $ (US$5) would unbalance inline math
    kinds: dict[str, str | None] = {}

    def sub(m: re.Match) -> str:
        n = m.group(1)
        c = (hint.get("{v%s}" % n) or "").strip()
        if use_math and c and "$" not in c and len(c) <= 120 and MATH_CHARS.search(c) and "://" not in c:
            kinds[n] = c
            return f"${c}$"
        kinds[n] = None
        return f"⟦MATH_{n}⟧"

    return PH_RE.sub(sub, text), kinds


def decode(out: str, kinds: dict[str, str | None]) -> str | None:
    """Model output -> text with {vN}; None if a formula/placeholder was dropped or duplicated."""
    if sorted(MATH_PH_RE.findall(out)) != sorted(n for n, c in kinds.items() if c is None):
        return None
    free = [n for n, c in kinds.items() if c is not None]  # source order
    spans = list(SPAN_RE.finditer(out))
    assign: list[str | None] = []
    for m in spans:
        hit = next((n for n in free if _norm(kinds[n]) == _norm(m.group(1))), None)
        if hit:
            free.remove(hit)
        assign.append(hit)
    left = [i for i, a in enumerate(assign) if a is None]
    if len(left) != len(free):
        return None
    for i, n in zip(left, free):  # formula rewritten by the model (e.g. ∆W -> \Delta W): keep its position
        assign[i] = n
    parts, last = [], 0
    for m, n in zip(spans, assign):
        parts += [out[last:m.start()], "{v%s}" % n]
        last = m.end()
    parts.append(out[last:])
    return MATH_PH_RE.sub(lambda m: "{v%s}" % m.group(1), "".join(parts))


def halfwidth_ascii_parens(text: str) -> str:
    """（Chen et al. 2018） -> (Chen et al. 2018): saves width in fixed-size PDF boxes, so less font shrinking."""
    def rep(m: re.Match) -> str:
        pre = m.start() > 0 and re.match(r"[一-鿿A-Za-z0-9]", text[m.start() - 1])
        post = m.end() < len(text) and re.match(r"[一-鿿A-Za-z0-9]", text[m.end()])
        return (" " if pre else "") + f"({m.group(1)})" + (" " if post else "")
    return re.sub(r"（([\x20-\x7E]+)）", rep, text)


# ---------------------------------------------------------------- translation
def _attempt(text: str, hint: dict[str, str], heading: bool, annotate, tries: int):
    """`tries` rounds with formulas shown as $...$, then the same with opaque ⟦MATH_N⟧ (BabelDOC sometimes glues
    several formulas into one, e.g. 'k v o A B', which the model then splits up)."""
    for opaque in (False, True):
        src, kinds = encode(text, hint, opaque)
        for _ in range(tries):
            out, issues = translator.translate(src, glossary, heading=heading, annotate=annotate)
            dec = decode(out, kinds)
            if dec is not None:
                return dec, issues
        if all(c is None for c in kinds.values()):  # nothing was shown as math: the opaque round is the same
            break
    return None, None


# PDF text extraction sometimes drops the space after a function word ("Attacks on theDetector"); the glued word
# then looks like a name and the model keeps it in English. Only these prefixes: "onClick"/"toString" are code.
GLUED_RE = re.compile(r"(?<![A-Za-z])(the|of|and|with|from|via)([A-Z][a-z]{2,})(?![A-Za-z])")


def translate_one(text: str, label: str, hint=None) -> str:
    if not needs_translation(text):
        return text
    text = GLUED_RE.sub(r"\1 \2", text)
    if keep_references and looks_like_references(text):
        with lock:
            stats["references"] += 1
        return text
    hint = parse_hint(hint)
    heading = label in HEADING_LABELS and len(text.split()) <= 20
    annotate = None
    if bilingual_terms and not heading:  # first come, first annotated (BabelDOC sends pages roughly in order)
        with lock:
            if text in planned:  # a page re-laid out by auto-repair gets the same annotations as the first pass
                annotate = planned[text]
            else:
                annotate = plan_annotations([text], glossary)[0] - seen_terms
                seen_terms.update(annotate)
                planned[text] = annotate
    out, issues = _attempt(text, hint, heading, annotate, 2)
    lost = 0
    if out is None:  # a formula keeps getting lost: translate sentence by sentence, keep only failing ones English
        pieces = [] if heading else split_sentences(text)
        if len(pieces) > 1:
            outs, issues = [], []
            for piece in pieces:
                o, iss = _attempt(piece, hint, False, annotate, 1)
                if o is None:
                    lost += 1
                    o = piece + " "
                else:
                    issues += iss
                outs.append(o)
            out = "".join(outs).strip() if lost < len(pieces) else None
    if out is None:
        with lock:
            stats["fallback_en"] += 1
        return text
    with lock:
        stats["paragraphs"] += 1
        stats["formulas"] += len(set(PH_RE.findall(out)))
        stats["flagged"] += bool(issues)
        stats["partial_en"] += lost
    return halfwidth_ascii_parens(out)


DUMP = os.environ.get("AGT_PROXY_DUMP")  # debug: append every prompt and result to this jsonl file


def handle_batch(prompt: str) -> str:
    items = json.loads(prompt.split(MARKER, 1)[1])
    futs = [pool.submit(translate_one, it.get("input", ""), it.get("layout_label", ""), it.get("formula_placeholders_hint"))
            for it in items]
    result = [{"id": it["id"], "output": f.result()} for it, f in zip(items, futs)]
    if DUMP:
        with lock, open(DUMP, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"prompt": prompt, "items": items, "result": result}, ensure_ascii=False) + "\n")
    return json.dumps(result, ensure_ascii=False)


class Handler(BaseHTTPRequestHandler):
    def _send(self, data: bytes, code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._send(json.dumps({"status": "ok", **stats}).encode())
        else:
            self._send(b"{}", 404)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        req = json.loads(body)
        prompt = (req.get("messages") or [{}])[-1].get("content", "")
        if self.path.endswith("/chat/completions") and MARKER in prompt:
            try:
                content = handle_batch(prompt)
            except Exception as e:  # malformed batch: let the model answer BabelDOC's own prompt
                print("batch fallback:", e, flush=True)
                content = None
            if content is not None:
                resp = {"id": "proxy", "object": "chat.completion", "created": int(time.time()), "model": req.get("model"),
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": content}}],
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
                return self._send(json.dumps(resp, ensure_ascii=False).encode())
        up = urllib.request.Request(UPSTREAM + self.path, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(up, timeout=600) as r:
            self._send(r.read())

    def log_message(self, *a):
        pass


def serve(port: int = PORT):
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    print(f"pdf proxy on http://127.0.0.1:{PORT}/v1 -> {UPSTREAM}", flush=True)
    serve()
