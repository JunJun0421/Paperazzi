"""Core translation logic: paper text segmentation, glossary injection, local LLM calls and QA checks."""
from __future__ import annotations

import re
import json
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
GLOSSARY_FILE = ROOT / "glossary" / "cs_terms.tsv"
DEFAULT_URL = "http://127.0.0.1:8080/v1"

SYSTEM_PROMPT = """你是資工領域論文的專業譯者，負責把英文論文翻成台灣繁體中文。
規則：
1. 完整翻譯每一個句子與子句，不增不減，不加譯注或說明。除了第 2–4 條列出的項目，譯文中不可留下未翻譯的英文句子或片語。
2. 數字、單位符號（如 ms、GB、%）、變數、LaTeX 公式（$...$）、程式碼、函式名、URL 原樣保留。
3. 引用標記（如 [12]、(Smith et al., 2020)）原樣保留，位置跟著它支持的主張。
4. 模型名、資料集名、系統名不翻（如 ResNet、ImageNet、Transformer、Cora）。
5. 依提供的術語表翻譯。術語表未收錄的術語，只有少見、新提出或中文譯名不通用的，才在首次出現時寫成「中文（English）」；常見術語直接寫中文，不附英文。
6. 保留原文的不確定語氣（may、might、suggest、likely）與否定、例外條件。
7. 使用台灣繁體中文與台灣學術用語（資料、程式、演算法、網路、記憶體、執行緒、伺服器、預設、物件、介面、品質）。
8. 佔位符（如 ⟦MATH_3⟧、⟦CODE_1⟧）原樣保留。
只輸出譯文。"""


# ---------------------------------------------------------------- glossary
def parse_glossary(text: str) -> dict[str, str]:
    """Accept lines like `en = zh` or `en<TAB>zh[<TAB>note]`; `#` starts a comment."""
    terms: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" in line:
            parts = line.split("\t")
        elif "=" in line:
            parts = line.split("=", 1)
        else:
            continue
        en, zh = parts[0].strip(), parts[1].strip()
        if en and zh and en.lower() != "en":
            terms[en] = en if zh in KEEP_MARKERS else zh
    return terms


# A term whose translation is the English itself (or one of these markers) is kept untranslated.
KEEP_MARKERS = {"原文", "保留原文", "保留", "不翻", "="}


def is_keep(en: str, zh: str) -> bool:
    return zh.strip().lower() == en.strip().lower() or zh.strip() in KEEP_MARKERS


def load_glossary_file(path: Path = GLOSSARY_FILE) -> dict[str, str]:
    return parse_glossary(path.read_text(encoding="utf-8")) if path.exists() else {}


def _term_pattern(en: str) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z])" + re.escape(en) + r"(?:s|es)?(?![A-Za-z])", re.IGNORECASE)


def matching_terms(text: str, glossary: dict[str, str]) -> list[tuple[str, str]]:
    hits, covered = [], []
    for en in sorted(glossary, key=len, reverse=True):  # longest first: "tail latency" before "latency"
        for m in _term_pattern(en).finditer(text):
            if not any(a <= m.start() < b for a, b in covered):
                hits.append((en, glossary[en]))
                covered.append((m.start(), m.end()))
                break
    return hits


TERM_PH = "⟦TERM_{}⟧"
TERM_PH_RE = re.compile(r"⟦TERM_(\d+)⟧")


def protect_terms(src: str, keep: list[str]) -> tuple[str, list[str]]:
    """Replace keep-original terms by ⟦TERM_n⟧ placeholders (which the model copies verbatim, like ⟦MATH_n⟧);
    returns the protected text and the original spellings to put back."""
    saved: list[str] = []

    def sub(m: re.Match) -> str:
        saved.append(en)  # glossary spelling: "benchmarks" -> "benchmark", as Chinese text has no plural
        return TERM_PH.format(len(saved))

    for en in sorted(keep, key=len, reverse=True):
        src = _term_pattern(en).sub(sub, src)
    return src, saved


def restore_terms(out: str, saved: list[str]) -> str:
    return TERM_PH_RE.sub(lambda m: saved[int(m.group(1)) - 1] if 0 < int(m.group(1)) <= len(saved) else m.group(0), out)


# Everyday CS words every Taiwanese reader already knows: never annotated as 中文（English）.
ANNOTATE_SKIP = {
    "data", "user", "network", "software", "hardware", "server", "database", "dataset", "default", "interface",
    "module", "algorithm", "operating system", "byte", "packet", "router", "compiler", "query", "encryption",
    "computer vision", "natural language processing", "standard deviation", "neural network", "virtual machine",
    "framework", "optimization", "game", "game theory",
}


def plan_annotations(srcs: list[str], glossary: dict[str, str]) -> list[set[str]]:
    """For "中文（English）" mode: which glossary terms make their first appearance in each segment (document order).
    Pass "" for segments that should not carry annotations (headings); their terms are annotated later."""
    seen: set[str] = set()
    plan = []
    for s in srcs:
        new = {en for en, zh in matching_terms(s, glossary)
               if not is_keep(en, zh) and en.lower() not in ANNOTATE_SKIP} - seen
        seen |= new
        plan.append(new)
    return plan


def _zh_options(zh: str) -> list[str]:
    """Plain Chinese renderings in a glossary value: '邊（圖論）／邊緣（邊緣運算…）' -> ['邊緣'] (1-char ones skipped)."""
    opts = set()
    for part in zh.split("／"):
        part = re.sub(r"[（(][^（）()]*[）)]", "", part).split("；")[0]
        for o in re.split(r"[、，,]", part):
            o = o.strip()
            if re.fullmatch(r"[一-鿿]{2,}", o):
                opts.add(o)
    return sorted(opts, key=len, reverse=True)


def apply_annotations(out: str, pairs: list[tuple[str, str]]) -> str:
    """Make sure each (en, zh) term appears once as 中文（English）: keep the model's first tag and drop repeats;
    if the model gave none, insert one after the first Chinese rendering found."""
    for en, zh in pairs:
        word = r"(?<![A-Za-z])" + re.escape(en) + r"(?:s|es)?(?![A-Za-z])"
        tag_re = re.compile(r"[（(][^（）()]*?" + word + r"[^（）()]*[）)]", re.IGNORECASE)
        first = tag_re.search(out)
        if first:
            out = out[:first.end()] + tag_re.sub("", out[first.end():])
            continue
        if re.search(word, out, re.IGNORECASE):  # left in English anyway: nothing to annotate
            continue
        for o in _zh_options(zh):
            m = re.search(re.escape(o) + r"(?![（(])", out)
            if m:
                out = out[:m.end()] + f"（{en}）" + out[m.end():]
                break
    return out


# ---------------------------------------------------------------- segmentation
@dataclass
class Block:
    kind: str  # "heading" | "para" | "raw" (kept as-is, e.g. references)
    src: str
    para_id: int = 0
    out: str = ""
    issues: list[str] = field(default_factory=list)
    done: bool = False


LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "­": ""}
ABBREV = ["e.g.", "i.e.", "et al.", "etc.", "Fig.", "Figs.", "Eq.", "Eqs.", "Sec.", "Tab.", "vs.", "cf.", "approx.", "resp.", "No."]
REF_HEADING = re.compile(r"^(?:\d+\.?\s*)?(references|bibliography|參考文獻)\s*$", re.IGNORECASE)
NUMBERED_HEADING = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVX]+\.|[A-Z]\.)\s+\S")


def _clean(text: str) -> str:
    for k, v in LIGATURES.items():
        text = text.replace(k, v)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate words broken across lines


def _is_heading(block: str) -> bool:
    words = block.split()
    if not words or len(words) > 12 or block.rstrip()[-1:] in ".:;,?!":
        return False
    return bool(NUMBERED_HEADING.match(block)) or block.istitle() or block.isupper() or bool(REF_HEADING.match(block))


def _raw_paragraphs(text: str) -> list[str]:
    if re.search(r"\n\s*\n", text):
        return [" ".join(b.split()) for b in re.split(r"\n\s*\n", text) if b.strip()]
    # No blank lines (typical PDF copy): a short line ending a sentence closes a paragraph.
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if not lines:
        return []
    avg = sum(len(l) for l in lines) / len(lines)
    paras, cur = [], []
    for l in lines:
        if _is_heading(l) and not cur:
            paras.append(l)
            continue
        if _is_heading(l):
            paras.append(" ".join(cur))
            paras.append(l)
            cur = []
            continue
        cur.append(l)
        if l[-1:] in ".?!:" and len(l) < 0.75 * avg:
            paras.append(" ".join(cur))
            cur = []
    if cur:
        paras.append(" ".join(cur))
    return paras


def split_sentences(text: str) -> list[str]:
    protected = text
    for i, a in enumerate(ABBREV):
        protected = protected.replace(a, f"\x00{i}\x00")
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\[(\\$])", protected)
    out = []
    for p in parts:
        for i, a in enumerate(ABBREV):
            p = p.replace(f"\x00{i}\x00", a)
        out.append(p)
    return out


def segment(text: str, max_words: int = 220, keep_references: bool = True) -> list[Block]:
    blocks: list[Block] = []
    text = _clean(text)
    tail = None
    if keep_references:  # everything after the References heading is kept verbatim, line breaks included
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if REF_HEADING.match(line.strip()):
                text, tail = "\n".join(lines[:i]), (line.strip(), "\n".join(lines[i + 1:]).strip())
                break
    paras = _raw_paragraphs(text)
    for pid, para in enumerate(paras):
        if _is_heading(para):
            blocks.append(Block("heading", para, pid))
            continue
        if len(para.split()) <= max_words:
            blocks.append(Block("para", para, pid))
            continue
        chunk: list[str] = []
        for s in split_sentences(para):
            if chunk and len(" ".join(chunk + [s]).split()) > max_words:
                blocks.append(Block("para", " ".join(chunk), pid))
                chunk = []
            chunk.append(s)
        if chunk:
            blocks.append(Block("para", " ".join(chunk), pid))
    if tail:
        blocks.append(Block("heading", tail[0], len(paras)))
        if tail[1]:
            blocks.append(Block("raw", tail[1], len(paras) + 1, out=tail[1], done=True))
    return blocks


# ---------------------------------------------------------------- QA
NUM_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")  # "1,000" is one number, "[7,12]" is two
CITE_RE = re.compile(r"\[[\d,\s\-–]+\]")
MATH_RE = re.compile(r"\$[^$]+\$")
PAREN_RE = re.compile(r"[（(][^（）()]*[）)]")
EN_PHRASE_RE = re.compile(r"(?<![A-Za-z])[a-z]{2,}(?:[ \-][a-z]{2,})+(?![A-Za-z])")
ALLOWED_EN = {"et al"}
YEAR_RE = re.compile(r"(?:19|20)\d{2}[a-z]?")
AUTHOR_YEAR_RE = re.compile(r"\(([^()]*[A-Z][^()]*?(?:19|20)\d{2}[a-z]?[^()]*)\)")  # (Smith et al., 2021; Lee, 2020)
OUT_PAREN_RE = re.compile(r"[（(]([^（）()]*)[）)]")
WORD_RE = re.compile(r"(?<![A-Za-z\-])[A-Za-z]{3,}(?![A-Za-z\-])")
# English words the teacher translated in >=95% of the training segments where they appeared (>=8 times);
# one left in a translated heading means the student skipped it (e.g. "對Detector的攻擊").
TRANSLATED_WORDS = set(json.loads((Path(__file__).resolve().parent.parent / "glossary/translated_words.json")
                                  .read_text(encoding="utf-8")))


def _nums(s: str) -> Counter:
    return Counter(n.replace(",", "") for n in NUM_RE.findall(MATH_RE.sub(" ", s)))


DISPLAY_MATH_RE = re.compile(r"\$\$.+?\$\$", re.S)


def math_spans(text: str) -> list[str]:
    """Display math ($$...$$) first, then inline ($...$), whitespace-normalised, so $$ blocks don't break pairing."""
    spans = [m[2:-2] for m in DISPLAY_MATH_RE.findall(text)]
    spans += [m[1:-1] for m in MATH_RE.findall(DISPLAY_MATH_RE.sub(" ", text))]
    return [re.sub(r"\s+", "", m) for m in spans]


def check(src: str, out: str, keep: list[str] | tuple = ()) -> list[str]:
    """`keep`: glossary terms that must stay in English (not counted as untranslated, must be present)."""
    issues = []
    if not out.strip():
        return ["沒有輸出"]
    missing = _nums(src) - _nums(out)
    if missing:
        issues.append("缺少數字：" + "、".join(sorted(missing)))
    norm = lambda c: re.sub(r"\s", "", c)
    src_cites, out_cites = Counter(map(norm, CITE_RE.findall(src))), Counter(map(norm, CITE_RE.findall(out)))
    if src_cites - out_cites:
        issues.append("缺少引用：" + "、".join(sorted(src_cites - out_cites)))
    out_parens = [set(YEAR_RE.findall(p)) for p in OUT_PAREN_RE.findall(out)]
    lost_cites = [g for g in AUTHOR_YEAR_RE.findall(src)
                  if (ys := set(YEAR_RE.findall(g))) and not any(ys <= p for p in out_parens)]
    if lost_cites:
        issues.append("引用的括號被拿掉或改動：" + "、".join(f"({g})" for g in lost_cites))
    src_math, out_math = Counter(math_spans(src)), Counter(math_spans(out))
    if src_math - out_math:
        issues.append(f"公式被改動或遺漏 {sum((src_math - out_math).values())} 處")
    bare = PAREN_RE.sub(" ", MATH_RE.sub(" ", DISPLAY_MATH_RE.sub(" ", CITE_RE.sub(" ", re.sub(r"`[^`]*`|https?://\S+", " ", out)))))
    for en in keep:
        bare = _term_pattern(en).sub(" ", bare)
    leftovers = [m for m in EN_PHRASE_RE.findall(bare) if m not in ALLOWED_EN]
    if leftovers:
        issues.append("疑似未翻譯的英文：" + "、".join(dict.fromkeys(leftovers)))
    n_words = len(src.split()) - sum(len(en.split()) * len(_term_pattern(en).findall(src)) for en in keep)
    zh_chars = len(re.findall(r"[一-鿿]", out))
    if n_words >= 25 and zh_chars / n_words < 0.9:
        issues.append(f"譯文偏短（{zh_chars} 字／{n_words} 英文字），可能漏譯")
    lost = [en for en in keep if not _term_pattern(en).search(out)]
    if lost:
        issues.append("應保留原文的術語被翻譯了：" + "、".join(lost))
    return issues


def check_heading(src: str, out: str, keep: list[str] | tuple = ()) -> list[str]:
    """Headings skip the length/number checks; only catch ordinary English words left untranslated."""
    if not out.strip():
        return ["沒有輸出"]
    if not re.search(r"[一-鿿]", out):
        return []  # a heading kept wholly in English (a name) is fine
    bare = MATH_RE.sub(" ", re.sub(r"`[^`]*`|https?://\S+", " ", out))
    for en in keep:
        bare = _term_pattern(en).sub(" ", bare)
    left = [w for w in WORD_RE.findall(bare) if w.lower() in TRANSLATED_WORDS and not w.isupper() and w in src]
    return ["疑似未翻譯的英文：" + "、".join(dict.fromkeys(left))] if left else []


# ---------------------------------------------------------------- LLM calls
_opencc = None
_opencc_t2s = None
_opencc_lock = threading.Lock()


def _is_big5(ch: str) -> bool:
    try:
        ch.encode("cp950")
        return True
    except UnicodeEncodeError:
        return False


# Simplified characters that happen to exist in Big5/cp950 (so a Big5 test misses them) and are not normal
# Taiwan usage in CS papers. Ambiguous ones that are also correct Traditional (干 台 准 游 范 杰 里 采 佔/占 伙 ...)
# are deliberately left out.
SIMP_IN_BIG5 = set("万与丑丰么于云仆价优体儿党几厂厘吨听咨圣坏复夸宁尸岭帘并庄异忏怀怜惊愿扑扰挂据昵晒"
                   "机杠极构柜气洁洒洼涂淀炖痒确离种筑篱网肮胜腊腌苹茧荐虫虮虱蚕蚝蜡蝎触赶踊适余后恒泞")


def _needs_conversion(ch: str) -> bool:
    return ch in SIMP_IN_BIG5 or not _is_big5(ch)


def to_taiwan(text: str) -> str:
    """Convert stray Simplified characters only.
    - Phrase-level conversion (s2twp) is avoided: it rewrites correct text, e.g. 擴展至 -> 擴充套件至.
    - Valid Traditional characters are never touched (plain s2tw turns 干預 -> 幹預, 模仿 -> 模彷); only characters
      outside Big5 or in SIMP_IN_BIG5 are replaced, using OpenCC on the surrounding phrase so 复杂 -> 複雜."""
    global _opencc, _opencc_t2s
    idx = [i for i, c in enumerate(text) if _needs_conversion(c)]
    if not idx:
        return text
    try:
        with _opencc_lock:  # translations run in threads; build both converters before publishing either
            if _opencc is None:
                import opencc
                _opencc_t2s = opencc.OpenCC("t2s")
                _opencc = opencc.OpenCC("s2tw")
    except Exception:
        return text
    chars = list(text)
    for i in idx:
        lo = max(0, i - 3)
        window = _opencc_t2s.convert(text[lo:i + 4])  # rebuild the simplified phrase (复雜 -> 复杂) for OpenCC
        conv = _opencc.convert(window)
        if len(conv) == len(window) == len(text[lo:i + 4]):
            chars[i] = conv[i - lo]
    return "".join(chars)


# Unambiguous Mainland-China IT terms -> Taiwan usage (only words that are wrong in Taiwan in every CS context).
MAINLAND_TERMS = {
    "優化": "最佳化", "用戶": "使用者", "網絡": "網路", "內存": "記憶體", "信息": "資訊", "默認": "預設",
    "字節": "位元組", "寄存器": "暫存器", "智能體": "代理", "智慧體": "代理", "貪心": "貪婪",
    "互操作性": "互通性", "聚類": "分群", "魯棒": "穩健", "軟件": "軟體", "硬件": "硬體", "視頻": "影片",
    "鏈接": "連結", "服務器": "伺服器", "調用": "呼叫", "接口": "介面", "模塊": "模組", "線程": "執行緒",
    "緩存": "快取", "隊列": "佇列", "哈希": "雜湊", "散列": "雜湊", "字段": "欄位", "源碼": "原始碼", "社交媒體": "社群媒體",
    "帖子": "貼文", "反饋": "回饋", "打印": "列印", "屏幕": "螢幕", "芯片": "晶片", "樣本量": "樣本數",
    "數據集": "資料集", "數據庫": "資料庫", "泊松": "卜瓦松", "賦能": "賦予能力", "車間": "工廠",
    "刻畫": "刻劃", "全局": "全域", "窗口": "視窗", "信號": "訊號", "可視化": "視覺化", "身份": "身分",
    "樸素": "單純", "高精地圖": "高精度地圖", "表明": "顯示",
    "協方差": "共變異數", "博弈": "賽局", "演示稿": "簡報", "激活": "活化", "布林過濾器": "布隆過濾器",
    "最優": "最佳", "編程": "程式設計", "插值": "內插",
}
# contexts where the characters belong to other words (離線程式 = 離線 + 程式, 文字段落, 協調用, 使用戶外 ...)
_MAINLAND_GUARD = {"線程": r"(?<![離在])線程(?![式序])", "字段": r"(?<!文)字段", "調用": r"(?<![協強])調用",
                   "用戶": r"(?<!使)用戶(?![外端])", "信息": r"(?<!通)信息", "源碼": r"(?<!資)源碼",
                   "隊列": r"(?<!排)隊列", "接口": r"(?<!銜)接口", "表明": r"表明(?!顯)", "最優": r"最優(?![先秀惠質])"}
MAINLAND_PATTERNS = {w: re.compile(_MAINLAND_GUARD.get(w, re.escape(w)))
                     for w in sorted(MAINLAND_TERMS, key=len, reverse=True)}
_MAINLAND_RE = re.compile("|".join(_MAINLAND_GUARD.get(w, re.escape(w)) for w in MAINLAND_PATTERNS))
_DATA_RE = re.compile(r"數據(?!機)")


def mainland_terms(text: str) -> list[str]:
    """Return 'mainland→taiwan' hints for Mainland IT terms found in a translation."""
    found = {m.group(0) for m in _MAINLAND_RE.finditer(text)}
    hints = [f"{w}→{MAINLAND_TERMS[w]}" for w in sorted(found)]
    if _DATA_RE.search(text) and not found & {"數據集", "數據庫"}:
        hints.append("數據→資料")
    return hints


def server_ok(base_url: str = DEFAULT_URL) -> bool:
    try:
        r = httpx.get(base_url.rsplit("/v1", 1)[0] + "/health", timeout=2)
        return r.status_code == 200 and r.json().get("status") == "ok"
    except Exception:
        return False


RETRY_NOTE = "\n\n注意：上一次的譯文有這些問題，請重新完整翻譯並修正：\n- "


def build_message(src: str, glossary: dict[str, str] | None = None, heading: bool = False,
                  annotate: set[str] | None = None) -> str:
    """User message shared by the local model, the teacher and the SFT data, so all three see the same format.
    Without keep-original terms or `annotate` the message is exactly the training format."""
    terms = matching_terms(src, glossary or {})
    msg = ""
    if terms:
        msg += "術語：\n" + "\n".join(f"{en} = {zh}" for en, zh in terms) + "\n"
        if any("／" in zh for _, zh in terms):
            msg += "（含「／」的是多義詞，依原文語境只選一個譯法，不要附上括號說明）\n"
        keep = [en for en, zh in terms if is_keep(en, zh)]
        if keep:
            msg += "（譯法與英文相同的術語保留英文原文，不要翻譯：" + "、".join(keep) + "）\n"
        ann = [en for en, zh in terms if annotate and en in annotate and not is_keep(en, zh)]
        if ann:
            msg += ("（這些術語在本段第一次出現時寫成「中文（English）」，例如「訊息傳遞（message passing）」，"
                    "之後只寫中文：" + "、".join(ann) + "）\n")
        msg += "\n"
    if heading:
        msg += "（這是章節標題，保留編號，只輸出標題譯文）\n"
    return msg + "原文：\n" + src


class Translator:
    def __init__(self, base_url: str = DEFAULT_URL, model: str = "paperazzi"):
        self.client = OpenAI(base_url=base_url, api_key="local", timeout=600)
        self.model = model

    def _call(self, user_msg: str, temperature: float) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
            temperature=temperature,
            top_p=0.8,
            extra_body={"top_k": 20},
        )
        out = resp.choices[0].message.content or ""
        out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
        return to_taiwan(out)

    def translate(self, src: str, glossary: dict[str, str] | None = None, heading: bool = False,
                  retries: int = 2, annotate: set[str] | None = None) -> tuple[str, list[str]]:
        """`annotate`: glossary terms to write as 中文（English） in this segment (see plan_annotations)."""
        terms = matching_terms(src, glossary or {})
        keep = [en for en, zh in terms if is_keep(en, zh)]
        protected, saved = protect_terms(src, keep)
        msg = build_message(protected, glossary, heading, annotate)
        pairs = [(en, zh) for en, zh in terms if annotate and en in annotate and not is_keep(en, zh)]

        best_out, best_issues = "", ["沒有輸出"]
        note, temperature = "", 0.3
        for attempt in range(retries + 1):
            out = restore_terms(self._call(msg + note, temperature), saved)
            issues = check_heading(src, out, keep) if heading else check(src, out, keep)
            if not best_out or len(issues) < len(best_issues):
                best_out, best_issues = out, issues
            if not issues:
                break
            note = RETRY_NOTE + "\n- ".join(issues)
            temperature = 0.5
        if pairs:
            best_out = apply_annotations(best_out, pairs)
        return best_out, best_issues
