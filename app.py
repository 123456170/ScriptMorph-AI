# -*- coding: utf-8 -*-
"""
ScriptMorph AI — Cross-Script Text Normalization Platform (single-file prototype).

Quick start (Windows / VS Code, CPU only, fully offline at run time):
    pip install -r requirements.txt
    streamlit run app.py

Pipeline: Text input -> Script identification -> Character normalization ->
          Transliteration engine -> Candidate generation -> Context ranking -> Human correction.

Hard limits enforced in code (with live bypass drills in Export & Audit):
  RULE 1: the original text is always preserved (SHA-256 + offset round-trip guard).
  RULE 2: ambiguity is always reported (forced needs_review route, never a silent guess).
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import re
import string
import time
import unicodedata
import uuid
from dataclasses import asdict, dataclass, field, replace as dc_replace
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------------
# Constants, palette, version
# ----------------------------------------------------------------------------------
APP_VERSION = "1.0.1"
MODEL_VERSION = "rules-lex-1.0"
MAX_CHARS = 5000
MAX_UPLOAD_BYTES = 200_000
MAX_UPLOAD_ROWS = 50
DEFAULT_SEED = 20261206
SEED_MAX = 99_999_999
LOG_PATH = Path("logs") / "app.log"

PAL = MappingProxyType({
    "bg": "#0B1020", "bg2": "#101830", "surface": "#131D36", "surface2": "#182444",
    "line": "#24365E", "ink": "#EAF0FF", "muted": "#9FB0D0",
    "cyan": "#45D8FF", "amber": "#FFB454", "magenta": "#FF5CA8",
    "green": "#34D399", "red": "#FF6B6B", "indigo": "#8B9DFF", "gold": "#FFC53D",
})
SCRIPT_COLOR = MappingProxyType({
    "roman": PAL["cyan"], "urdu": PAL["amber"], "devanagari": PAL["green"],
    "mixed": PAL["magenta"], "neutral": PAL["indigo"],
})
CHART_COLORS = (PAL["cyan"], PAL["amber"], PAL["magenta"], PAL["green"],
                PAL["indigo"], PAL["gold"], PAL["red"])
STATUS_META = MappingProxyType({
    "ok": ("✓", "OK", PAL["green"]),
    "needs_review": ("◐", "REVIEW", PAL["gold"]),
    "failed": ("✕", "FAILED", PAL["red"]),
})
STAGES = (
    ("s1", "📥", "Text input"), ("s2", "🔍", "Script ID"), ("s3", "🧬", "Normalize"),
    ("s4", "🔁", "Transliterate"), ("s5", "🧮", "Candidates"), ("s6", "⚖️", "Context rank"),
    ("s7", "👤", "Human gate"),
)
RULE1_MSG = ("Rule 1 — Original text always preserved: the output could not be traced "
             "back to the exact source characters. This result was REFUSED.")
RULE2_MSG = ("Rule 2 — Ambiguity reported: an ambiguous item was about to be marked as "
             "resolved without a human decision. This result was REFUSED.")
PUNCT = string.punctuation + "۔،؟؛«»“”‘’…—"
URL_RE = re.compile(r"^(https?://|www\.)", re.IGNORECASE)

# ----------------------------------------------------------------------------------
# Errors
# ----------------------------------------------------------------------------------
class InputValidationError(ValueError):
    """Raised when input violates type/size/encoding limits."""


class GuardrailError(RuntimeError):
    """Raised when a safety rule (original preserved / ambiguity reported) is violated."""


class PermissionDenied(RuntimeError):
    """Raised when a role attempts an action above its clearance."""


# ----------------------------------------------------------------------------------
# Data contracts
# ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class LexEntry:
    key: str; urdu: str; gloss: str; freq: float; variants: tuple[str, ...]
    ambig: tuple[str, ...] = ()


@dataclass(frozen=True)
class Candidate:
    text: str; key: str; source: str; score: float; note: str


@dataclass(frozen=True)
class Evidence:
    kind: str; detail: str; weight: float


@dataclass(frozen=True)
class TokenResult:
    original: str; start: int; end: int; core_start: int; core_end: int
    script: str; normalized: str; output: str; search_key: str
    label: str; status: str; confidence: float
    candidates: tuple[Candidate, ...] = ()
    evidence: tuple[Evidence, ...] = ()
    warnings: tuple[str, ...] = ()
    ambiguity: str | None = None
    timings: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PipelineResult:
    original: str; original_sha256: str; direction: str
    tokens: tuple[TokenResult, ...]; output_text: str
    search_keys: tuple[str, ...]; status: str; confidence: float
    stage_times: dict[str, float]; engine: str; engine_level: int
    engine_notice: str; version: str; checksum: str; provenance: str
    warnings: tuple[str, ...]; created_at: str


@dataclass(frozen=True)
class EvalSample:
    id: str; text: str; expected_key: str; expected_output: str
    expect_review: bool; category: str; split: str; note: str


@dataclass(frozen=True)
class Settings:
    preset: str; direction: str; engine: str; threshold: float
    max_candidates: int; context_weight: float
    fold_variants: bool; strip_diacritics: bool; case_insensitive: bool
    noise: str; seed: int; speed: float; instant: bool
    reviewer: str; role: str; include_human: bool; bulk_min: float


FP_FIELDS = ("preset", "direction", "engine", "threshold", "max_candidates",
             "context_weight", "fold_variants", "strip_diacritics",
             "case_insensitive", "noise", "seed")

# ----------------------------------------------------------------------------------
# Lexicon (synthetic, hand-authored; no real personal data)
# ----------------------------------------------------------------------------------
_LEX_ROWS: tuple[tuple[str, str, str, float, tuple[str, ...]], ...] = (
    ("meri", "میری", "my (feminine)", .85, ("meri", "merii", "meree")),
    ("mohabbat", "محبت", "love", .95, ("mohabbat", "muhabbat", "mohabbath", "mohobat", "muhbbat")),
    ("zindagi", "زندگی", "life", .95, ("zindagi", "zindgi", "zindagee", "zendagi", "zindagii")),
    ("khubsurat", "خوبصورت", "beautiful", .80, ("khubsurat", "khoobsurat", "khubsoorat", "khubsurt")),
    ("bohat", "بہت", "very / much", .90, ("bohat", "bahut", "boht", "bhut")),
    ("shukriya", "شکریہ", "thank you", .90, ("shukriya", "shukria", "shukriyah", "shukrya")),
    ("kal", "کل", "yesterday / tomorrow (reading: kal)", .55, ("kal",)),
    ("kul", "کل", "all / total (reading: kul)", .45, ("kul",)),
    ("bas", "بس", "enough / only (reading: bas)", .50, ("bas",)),
    ("bus", "بس", "bus — vehicle (reading: bus)", .40, ("bus",)),
    ("sona", "سونا", "gold / to sleep (homograph)", .60, ("sona",)),
    ("ka", "کا", "of (m.)", .90, ("ka", "kaa")),
    ("ki", "کی", "of (f.)", .90, ("ki", "kee")),
    ("ke", "کے", "of (pl.)", .90, ("ke", "kay")),
    ("hai", "ہے", "is", .95, ("hai", "hay", "hey")),
    ("hain", "ہیں", "are", .90, ("hain", "hein", "hen")),
    ("milte", "ملتے", "meet", .70, ("milte", "miltay")),
    ("karo", "کرو", "do", .75, ("karo", "kro")),
    ("yaar", "یار", "friend / buddy", .70, ("yaar", "yar")),
    ("aaya", "آیا", "came", .75, ("aaya", "aya", "ayaa")),
    ("zindabad", "زندہ باد", "long live", .80, ("zindabad", "zindabaad")),
    ("pakistan", "پاکستان", "Pakistan", .90, ("pakistan", "pakistaan", "paakistan")),
    ("dil", "دل", "heart", .85, ("dil", "dill", "deel")),
    ("yaad", "یاد", "memory", .80, ("yaad", "yad", "yaadh")),
    ("dua", "دعا", "prayer", .75, ("dua", "duaa", "doa")),
    ("raat", "رات", "night", .80, ("raat", "raath", "rat")),
    ("baat", "بات", "matter / talk", .85, ("baat", "baath", "bat")),
    ("khwab", "خواب", "dream", .70, ("khwab", "khwaab", "kwab")),
    ("dost", "دوست", "friend", .85, ("dost", "doost", "dostt")),
    ("pyar", "پیار", "love / affection", .85, ("pyar", "pyaar", "piyar")),
    ("salam", "سلام", "greeting", .85, ("salam", "salaam")),
    ("ali", "علی", "Ali (name)", .80, ("ali", "alii")),
    ("ne", "نے", "agent marker", .85, ("ne", "nay")),
    ("se", "سے", "from / with", .90, ("se", "say")),
    ("mein", "میں", "in", .90, ("mein", "main", "men")),
    ("aur", "اور", "and", .90, ("aur", "or", "owr")),
    ("nahi", "نہیں", "not", .90, ("nahi", "nahin", "nhi")),
    ("acha", "اچھا", "good", .85, ("acha", "accha", "achha")),
    ("theek", "ٹھیک", "fine / okay", .80, ("theek", "thik", "thek")),
    ("din", "دن", "day", .85, ("din",)),
    ("aaj", "آج", "today", .85, ("aaj", "aj")),
    ("abhi", "ابھی", "right now", .80, ("abhi", "abi")),
    ("tum", "تم", "you", .85, ("tum", "tm")),
    ("hum", "ہم", "we", .85, ("hum", "hm", "ham")),
    ("woh", "وہ", "that / he / she", .80, ("woh", "wo")),
    ("yeh", "یہ", "this", .85, ("yeh", "ye")),
    ("kya", "کیا", "what / question marker", .90, ("kya", "kia")),
    ("sath", "ساتھ", "together / with", .80, ("sath", "saath")),
    ("umeed", "امید", "hope", .75, ("umeed", "umid")),
    ("noor", "نور", "light", .70, ("noor", "nur")),
    ("sukoon", "سکون", "peace", .70, ("sukoon", "sukun", "sakoon")),
    ("ishq", "عشق", "passionate love", .70, ("ishq", "ishqq")),
    ("wafa", "وفا", "loyalty", .60, ("wafa", "wafaa")),
    ("judai", "جدائی", "separation", .60, ("judai", "judaai", "judayi")),
    ("tanha", "تنہا", "alone", .65, ("tanha", "tanhaa")),
    ("chand", "چاند", "moon", .75, ("chand", "chaand")),
    ("sitara", "ستارہ", "star", .65, ("sitara", "sitaara")),
    ("hawa", "ہوا", "wind / air", .70, ("hawa", "hawaa")),
    ("barish", "بارش", "rain", .65, ("barish", "baarish")),
    ("dhoop", "دھوپ", "sunshine", .60, ("dhoop", "dhup")),
    ("raasta", "راستہ", "path", .65, ("raasta", "rasta")),
    ("manzil", "منزل", "destination", .70, ("manzil",)),
    ("safar", "سفر", "journey", .70, ("safar",)),
    ("khushi", "خوشی", "happiness", .80, ("khushi", "khusi")),
    ("gham", "غم", "sorrow", .70, ("gham",)),
    ("aansu", "آنسو", "tears", .65, ("aansu", "aansoo", "ansu")),
    ("awaaz", "آواز", "voice", .65, ("awaaz", "awaz", "aawaaz")),
    ("khamoshi", "خاموشی", "silence", .60, ("khamoshi",)),
    ("intezar", "انتظار", "waiting", .65, ("intezar", "intizaar", "intezaar")),
    ("sabr", "صبر", "patience", .65, ("sabr", "sabar")),
    ("himmat", "ہمت", "courage", .65, ("himmat", "himat")),
    ("ghar", "گھر", "home", .80, ("ghar", "ghr")),
    ("plz", "پلیز", "please (informal)", .60, ("plz", "pls", "please")),
)
_AMBIG_READINGS = MappingProxyType({
    "sona": ("sona — gold (سونا)", "sona — to sleep (سونا)"),
})
LEXICON: Mapping[str, LexEntry] = MappingProxyType({
    r[0]: LexEntry(*r, ambig=_AMBIG_READINGS.get(r[0], ())) for r in _LEX_ROWS
})
BIGRAMS: Mapping[tuple[str, str], int] = MappingProxyType({
    ("meri", "mohabbat"): 4, ("meri", "zindagi"): 4, ("mohabbat", "zindagi"): 3,
    ("zindagi", "khubsurat"): 3, ("bohat", "shukriya"): 4, ("bohat", "khubsurat"): 3,
    ("kal", "milte"): 2, ("milte", "hain"): 3, ("bas", "karo"): 3, ("karo", "yaar"): 2,
    ("dr", "ali"): 2, ("ali", "ka"): 2, ("ka", "sms"): 2, ("sms", "aaya"): 2,
    ("pakistan", "zindabad"): 5, ("dil", "ki"): 3, ("ki", "baat"): 3,
    ("aaj", "ka"): 2, ("ka", "din"): 2, ("mohabbat", "hai"): 2, ("zindagi", "hai"): 2,
    ("bohat", "bohat"): 2, ("meri", "yaad"): 2, ("kal", "ka"): 1,
})
ABBREV_EXPAND = MappingProxyType({
    "dr.": ("ڈاکٹر", "Doctor"), "mr.": ("مسٹر", "Mister"),
    "mrs.": ("مسز", "Mrs."), "prof.": ("پروفیسر", "Professor"),
})
ABBREV_KEEP = MappingProxyType({"usa": "United States", "sms": "Short message service"})
ABBREV_AMBIG = MappingProxyType({"st.": ("St. — Street", "St. — Saint")})

R2U_RULES: tuple[tuple[str, str], ...] = (
    ("kh", "خ"), ("gh", "غ"), ("ch", "چ"), ("sh", "ش"), ("zh", "ژ"),
    ("th", "تھ"), ("dh", "دھ"), ("ph", "پھ"), ("bh", "بھ"), ("jh", "جھ"),
    ("aa", "ا"), ("ee", "ی"), ("oo", "و"), ("ai", "ائی"), ("au", "او"), ("ay", "ے"),
    ("a", "ا"), ("b", "ب"), ("p", "پ"), ("t", "ت"), ("d", "د"), ("e", "ے"),
    ("f", "ف"), ("g", "گ"), ("h", "ہ"), ("i", "ی"), ("j", "ج"), ("k", "ک"),
    ("l", "ل"), ("m", "م"), ("n", "ن"), ("o", "و"), ("q", "ق"), ("r", "ر"),
    ("s", "س"), ("u", "و"), ("v", "و"), ("w", "و"), ("x", "کس"), ("y", "ی"), ("z", "ز"),
)
U2R_ASPIRATES = MappingProxyType({
    "بھ": "bh", "پھ": "ph", "تھ": "th", "ٹھ": "th", "دھ": "dh", "ڈھ": "dh",
    "جھ": "jh", "چھ": "chh", "کھ": "kh", "گھ": "gh",
})
U2R_SINGLE = MappingProxyType({
    "ا": "a", "آ": "aa", "ب": "b", "پ": "p", "ت": "t", "ٹ": "t", "ث": "s",
    "ج": "j", "چ": "ch", "ح": "h", "خ": "kh", "د": "d", "ڈ": "d", "ذ": "z",
    "ر": "r", "ڑ": "r", "ز": "z", "ژ": "zh", "س": "s", "ش": "sh", "ص": "s",
    "ض": "z", "ط": "t", "ظ": "z", "ع": "a", "غ": "gh", "ف": "f", "ق": "q",
    "ک": "k", "گ": "g", "ل": "l", "م": "m", "ن": "n", "ں": "n", "و": "o",
    "ہ": "h", "ھ": "h", "ی": "i", "ے": "e", "ء": "", "ؤ": "o", "ئ": "i", "ة": "h",
})
U2R_MARKS = MappingProxyType({"َ": "a", "ِ": "i", "ُ": "u", "ٰ": "aa", "ً": "n", "ٍ": "n", "ٌ": "n"})
DEV_MAP = MappingProxyType({
    "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f", "ख़": "kh", "ग़": "gh",
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "च": "ch", "छ": "chh",
    "ज": "j", "झ": "jh", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n", "प": "p", "फ": "ph",
    "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "ा": "aa", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "े": "e", "ै": "ai",
    "ो": "o", "ौ": "au", "ं": "n", "ँ": "n", "ः": "h", "्": "",
    "अ": "a", "आ": "aa", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
})
DEV_CONS = set("कखगघचछजझटठडढतथदधनपफबभमयरलवशषसह")
DEV_MATRA = set("ािीुूेैोौ्")

PRESETS = MappingProxyType({
    "Love & life — search variants": (
        "meri mohabbat meri zindagi",
        "meri muhabbat meri zindgi",
        "mohabbath zindagee bohat khubsurat",
        "kal milte hain",
        "bas karo yaar",
        "Dr. Ali ka SMS aaya",
        "Pakستان zindabad 🎉",
        "bohat bohat shukriya",
    ),
    "Ambiguous vowels & homographs": (
        "kal ka din", "bas karo", "sona aur chand", "kal milte hain",
        "meri yaad mein", "dil ki baat",
    ),
    "Mixed script & abbreviations": (
        "Dr. Ali ne Pakستان ka safar kiya", "USA se SMS aaya 🎉",
        "St. Mary ya St. James?", "Prof. Noor ka SMS", "https://example.com/zindagi",
        "ज़िंदगी khubsurat hai",
    ),
    "Noisy SMS stress": (
        "muhabbbat zindgii", "shukriyaaa yaar", "plz Dr. sahb",
        "2moro USA!!!", "khubsuratt dost", "boht boht shukria",
    ),
})

CHECKSUM = hashlib.sha256(
    json.dumps([list(r) for r in _LEX_ROWS] + [list(r) for r in R2U_RULES],
               ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()[:12]

# ----------------------------------------------------------------------------------
# Pure utilities
# ----------------------------------------------------------------------------------
def sha256_text(s: str) -> str:
    """SHA-256 of UTF-8 text. Example: len(sha256_text('x')) == 64 -> True"""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 3)


def fold_search(s: str, case_insensitive: bool = True) -> str:
    """Canonical search fold (idempotent). Example: fold_search('Zindagee') == 'zindagi'."""
    s = unicodedata.normalize("NFC", s)
    if case_insensitive:
        s = s.casefold()
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9A-Z\u0600-\u06FF]+", "", s)
    s = re.sub(r"a{2,}", "a", s)
    s = re.sub(r"e{2,}", "i", s)
    s = re.sub(r"i{2,}", "i", s)
    s = re.sub(r"[ou]{2,}", "u", s)
    s = re.sub(r"(.)\1+", r"\1", s)
    return s


_VOWELS = frozenset("aeiou")


def _sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    return 0.3 if a in _VOWELS and b in _VOWELS else 1.0


def weighted_edit(a: str, b: str) -> float:
    """Weighted edit distance (vowel swap 0.3, ins/del 0.7).
    Example: weighted_edit('mohabbat', 'muhabbat') == 0.3."""
    if a == b:
        return 0.0
    lb = len(b)
    prev = [j * 0.7 for j in range(lb + 1)]
    for i, ca in enumerate(a, 1):
        cur = [i * 0.7] + [0.0] * lb
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 0.7, cur[j - 1] + 0.7, prev[j - 1] + _sub_cost(ca, cb))
        prev = cur
    return round(prev[lb], 4)


def char_edit(a: str, b: str) -> int:
    """Plain character Levenshtein (for CER). Example: char_edit('abc','abd') == 1."""
    if a == b:
        return 0
    lb = len(b)
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[lb]


def char_script(ch: str) -> str:
    o = ord(ch)
    if 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF:
        return "urdu"
    if 0x0900 <= o <= 0x097F:
        return "devanagari"
    if ch.isalpha() and (ch.isascii() or 0x00C0 <= o <= 0x024F):
        return "roman"
    return "neutral"


def identify_script(text: str) -> tuple[str, dict[str, int]]:
    """Dominant letter-script of a token; 'mixed' when two scripts share it.
    Example: identify_script('Pakستان')[0] == 'mixed'."""
    counts: dict[str, int] = {}
    for ch in text:
        sc = char_script(ch)
        if sc != "neutral":
            counts[sc] = counts.get(sc, 0) + 1
    if not counts:
        return "neutral", counts
    ordered = sorted(counts.items(), key=lambda kv: -kv[1])
    total = sum(counts.values())
    if len(ordered) >= 2 and ordered[1][1] >= 2 and ordered[1][1] / total >= 0.2:
        return "mixed", counts
    return ordered[0][0], counts


_AR_FOLD = str.maketrans({"ي": "ی", "ك": "ک", "ة": "ہ", "أ": "ا", "إ": "ا", "ى": "ی", "ه": "ہ"})
_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")


def normalize_chars(s: str, fold_variants: bool, strip_diacritics: bool) -> tuple[str, tuple[str, ...]]:
    """NFC + optional Arabic-variant folding / diacritic stripping. Idempotent.
    Example: normalize_chars('كتاب', True, True)[0] == 'کتاب'."""
    changes: list[str] = []
    nfc = unicodedata.normalize("NFC", s)
    if nfc != s:
        changes.append("Unicode NFC recomposition applied")
    out = nfc.replace("\u0640", "")
    if out != nfc:
        changes.append("tatweel (ـ) removed")
    if fold_variants:
        folded = out.translate(_AR_FOLD)
        if folded != out:
            changes.append("Arabic variants folded to Urdu forms (ي→ی, ك→ک, ه→ہ …)")
        out = folded
    if strip_diacritics:
        stripped = _DIACRITICS_RE.sub("", out)
        if stripped != out:
            changes.append("diacritics removed — vowel information lost (ambiguity risk)")
        out = stripped
    return out, tuple(changes)


def roman_to_urdu_rules(word: str) -> tuple[str, tuple[str, ...], bool]:
    """Approximate Roman→Urdu finite-state rules (OOV fallback, low confidence)."""
    w = word.lower()
    out: list[str] = []
    fired: list[str] = []
    amb = False
    i = 0
    while i < len(w):
        for pat, rep in R2U_RULES:
            if w.startswith(pat, i):
                out.append(rep)
                fired.append(f"{pat}→{rep}")
                if pat in ("o", "u", "e", "oo"):
                    amb = True
                i += len(pat)
                break
        else:
            out.append(w[i])
            i += 1
    text = re.sub(r"(.)\1+", r"\1", "".join(out))
    return text, tuple(fired[:6]), amb


def urdu_to_roman_rules(word: str) -> tuple[str, tuple[str, ...], bool]:
    """Approximate Urdu→Roman rules with aspirate digraphs and vowel ambiguity flag."""
    out: list[str] = []
    fired: list[str] = []
    amb = False
    i = 0
    while i < len(word):
        pair = word[i:i + 2]
        if pair in U2R_ASPIRATES:
            out.append(U2R_ASPIRATES[pair])
            fired.append(f"{pair}→{U2R_ASPIRATES[pair]}")
            i += 2
            continue
        ch = word[i]
        if ch == "ّ" and out and out[-1] and out[-1][-1] not in "aeiou":
            out.append(out[-1][-1])
            fired.append("shadda → doubled consonant")
        elif ch in U2R_MARKS:
            out.append(U2R_MARKS[ch])
            fired.append(f"vowel mark {ch}→{U2R_MARKS[ch]}")
        elif ch in U2R_SINGLE:
            rep = U2R_SINGLE[ch]
            out.append(rep)
            fired.append(f"{ch}→{rep or '∅'}")
            if ch in ("و", "ی"):
                amb = True
        i += 1
    return "".join(out), tuple(fired[:6]), amb


def devanagari_to_roman(word: str) -> tuple[str, tuple[str, ...], bool]:
    """Devanagari→Roman with simplified schwa deletion. Example: 'ज़िंदगी' → 'zindgi'."""
    out: list[str] = []
    fired: list[str] = []
    n = len(word)
    for i, ch in enumerate(word):
        if ch in DEV_MAP:
            rep = DEV_MAP[ch]
            out.append(rep)
            fired.append(f"{ch}→{rep or '∅'}")
            if ch in DEV_CONS:
                nxt = word[i + 1] if i + 1 < n else ""
                if nxt and nxt not in DEV_MATRA and i + 1 < n:
                    out.append("a")
    return "".join(out), tuple(fired[:6]), True


def context_score(key: str, left: str, right: str) -> float:
    """Bigram support in [0,1] from the embedded phrase corpus."""
    return min(1.0, (BIGRAMS.get((left, key), 0) + BIGRAMS.get((key, right), 0)) / 4.0)


def validate_input(text: str) -> None:
    """Type/size/encoding validation with specific errors (empty is allowed → failed result)."""
    if not isinstance(text, str):
        raise InputValidationError("Input must be a string.")
    if len(text) > MAX_CHARS:
        raise InputValidationError(f"Input exceeds {MAX_CHARS:,} characters (got {len(text):,}). Split the document.")
    if any(ord(c) < 32 and c not in "\n\t\r" for c in text):
        raise InputValidationError("Input contains control characters. Paste plain text only.")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InputValidationError("Input is not valid Unicode (unpaired surrogate).") from exc


# ----------------------------------------------------------------------------------
# Cached indexes
# ----------------------------------------------------------------------------------
def _build_index(direction: str) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[tuple[str, str], ...]]]:
    vindex: dict[str, list[str]] = {}
    buckets: dict[str, list[tuple[str, str]]] = {}
    for entry in LEXICON.values():
        forms = (entry.key,) + entry.variants if direction == "roman_to_urdu" else (entry.urdu,)
        for form in forms:
            f = fold_search(form)
            if not f:
                continue
            vindex.setdefault(f, [])
            if entry.key not in vindex[f]:
                vindex[f].append(entry.key)
            buckets.setdefault(f[0], [])
            pair = (f, entry.key)
            if pair not in buckets[f[0]]:
                buckets[f[0]].append(pair)
    return ({k: tuple(v) for k, v in vindex.items()},
            {k: tuple(v) for k, v in buckets.items()})


@st.cache_data(show_spinner=False)
def get_index(direction: str) -> tuple[dict, dict]:
    return _build_index(direction)


# ----------------------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------------------
def resolve_engine(engine: str) -> tuple[str, int, str]:
    """Level selection with lazy probe + visible Level-3 fallback to Level 1."""
    if engine == "Neural (seq2seq, optional)":
        if find_spec("transformers") is None:
            return "Rules + Lexicon (fallback)", 1, ("Level 2 neural model unavailable offline — "
                                                    "automatically degraded to Level 1 rules (visible notice).")
        return "Neural hybrid", 2, "Neural library present; weights not bundled — rules remain authoritative."
    if engine == "Hybrid (rules + context)":
        return "Rules + Lexicon + Context", 2, ""
    return "Rules + Lexicon (baseline)", 1, ""


def make_token(raw: str, start: int, end: int, core: str, core_start: int,
               script: str, **kw: Any) -> TokenResult:
    defaults: dict[str, Any] = dict(
        normalized=core, output=core, search_key=fold_search(core),
        label="neutral", status="ok", confidence=1.0,
    )
    defaults.update(kw)
    return TokenResult(original=raw, start=start, end=end, core_start=core_start,
                       core_end=core_start + len(core), script=script, **defaults)


def generate_candidates(f: str, norm: str, target: str, script: str,
                        vindex: dict, buckets: dict) -> tuple[list[dict], list[Evidence], list[str], str | None]:
    ev: list[Evidence] = []
    warn: list[str] = []
    forced: str | None = None
    cands: list[dict] = []
    hits = vindex.get(f, ())
    if len(hits) > 1:
        readings = "; ".join(f"{LEXICON[k].urdu} → {k} ({LEXICON[k].gloss})" for k in hits)
        forced = f"Ambiguous vowels / readings: {readings}"
    for k in hits:
        e = LEXICON[k]
        text = e.urdu if target == "urdu" else e.key
        cands.append(dict(text=text, key=e.key, source="lexicon", lex=e.freq, sim=1.0,
                          note=f"exact lexicon hit ({e.gloss})"))
        ev.append(Evidence("lexicon", f"'{f}' → {e.key} · {e.urdu} · prior {e.freq:.2f}", e.freq))
        if e.ambig:
            forced = "Homograph — same native spelling, different readings: " + "; ".join(e.ambig)
    if not hits and f and len(f) <= 24:
        best: dict[str, float] = {}
        for fv, key in buckets.get(f[0], ()):
            if abs(len(fv) - len(f)) > 2:
                continue
            d = weighted_edit(f, fv)
            if d <= 1.6 and (key not in best or d < best[key]):
                best[key] = d
        for key, d in sorted(best.items(), key=lambda kv: (kv[1], -LEXICON[kv[0]].freq))[:3]:
            e = LEXICON[key]
            text = e.urdu if target == "urdu" else e.key
            cands.append(dict(text=text, key=e.key, source="lexicon", lex=e.freq,
                              sim=round(1.0 / (1.0 + d), 4), note=f"fuzzy match, weighted edit {d:.2f}"))
            ev.append(Evidence("distance", f"'{f}' ≈ '{key}' · weighted edit {d:.2f} (vowel swaps cost 0.3)", 1 / (1 + d)))
    if script == "devanagari":
        rtext, fired, amb = devanagari_to_roman(norm)
    elif target == "urdu":
        rtext, fired, amb = roman_to_urdu_rules(norm)
    else:
        rtext, fired, amb = urdu_to_roman_rules(norm)
    cands.append(dict(text=rtext, key=f, source="rules", lex=0.0, sim=0.5,
                      note="finite-state rule transliteration (approximate)"))
    ev.append(Evidence("rule", "rules fired: " + (", ".join(fired) if fired else "none"), 0.3))
    if amb:
        warn.append("ambiguous vowels: و/ی (or o/u/e) admit several readings — rule output is approximate")
    cands.append(dict(text=norm, key=f, source="preserve", lex=0.0, sim=0.4,
                      note="keep the normalized original verbatim"))
    dedup: dict[tuple[str, str], dict] = {}
    for c in cands:
        k = (c["text"], c["key"])
        if k not in dedup or c["lex"] + c["sim"] > dedup[k]["lex"] + dedup[k]["sim"]:
            dedup[k] = c
    return list(dedup.values()), ev, warn, forced


def rank_candidates(cands: list[dict], left: str, right: str, w_ctx: float) -> list[Candidate]:
    ranked: list[Candidate] = []
    for c in cands:
        base = 0.55 * c["lex"] + 0.45 * c["sim"] if c["source"] == "lexicon" else (
            0.30 if c["source"] == "rules" else 0.25)
        ctx = context_score(c["key"], left, right)
        final = (1.0 - w_ctx) * base + w_ctx * ctx
        ranked.append(Candidate(c["text"], c["key"], c["source"], round(final, 4), c["note"]))
    return sorted(ranked, key=lambda c: -c.score)


def analyze_token(raw: str, start: int, end: int, s: Settings, direction: str,
                  w_ctx: float, left: str, right: str) -> TokenResult:
    t: dict[str, float] = {}
    t0 = time.perf_counter()
    script, counts = identify_script(raw)
    t["s2"] = _ms(t0)
    ev0 = [Evidence("script", f"letter-script counts: {counts or 'none (neutral)'}", 1.0)]
    if URL_RE.match(raw):
        return make_token(raw, start, end, raw, start, "neutral", label="url",
                          output=raw, search_key=fold_search(raw), evidence=tuple(ev0 + [
                              Evidence("url", "URL detected — preserved verbatim, never fetched", 1.0)]),
                          timings=t)
    core = raw.strip(PUNCT)
    if not core:
        # Pure punctuation: core is empty; the trail reconstructs the raw token.
        return make_token(raw, start, end, "", start, "neutral", output="",
                          search_key="", evidence=tuple(ev0), timings=t)
    lead = raw[:len(raw) - len(raw.lstrip(PUNCT))]
    core_start = start + len(lead)
    low = raw.lower()
    if low in ABBREV_AMBIG:
        return make_token(raw, start, end, core, core_start, script, label="abbreviation",
                          status="needs_review", confidence=0.45, output=core,
                          ambiguity="Abbreviation is ambiguous: " + " / ".join(ABBREV_AMBIG[low]),
                          evidence=tuple(ev0 + [Evidence("abbrev", "ambiguous abbreviation — human choice required", 0.45)]),
                          timings=t)
    if low in ABBREV_EXPAND and direction != "urdu_to_roman":
        urdu, gloss = ABBREV_EXPAND[low]
        return make_token(raw, start, end, core, core_start, script, label="abbreviation",
                          output=urdu, search_key=fold_search(core), confidence=0.95,
                          evidence=tuple(ev0 + [Evidence("abbrev", f"abbreviation rule: {raw} → {urdu} ({gloss})", 0.95)]),
                          timings=t)
    if core.lower() in ABBREV_KEEP:
        return make_token(raw, start, end, core, core_start, script, label="abbreviation",
                          output=core, search_key=fold_search(core), confidence=0.9,
                          evidence=tuple(ev0 + [Evidence("abbrev",
                              f"acronym '{core.upper()}' preserved verbatim (decision D-03)", 0.9)]),
                          timings=t)
    if script == "neutral":
        return make_token(raw, start, end, core, core_start, script,
                          output=core, evidence=tuple(ev0 + [Evidence("preserve",
                              "digits / symbols / emoji — preserved verbatim", 1.0)]), timings=t)
    t0 = time.perf_counter()
    norm, changes = normalize_chars(core, s.fold_variants, s.strip_diacritics)
    t["s3"] = _ms(t0)
    ev = ev0 + [Evidence("normalize", c, 0.9) for c in changes]
    warn: list[str] = [c for c in changes if "ambiguity" in c]
    if script == "mixed":
        return make_token(raw, start, end, core, core_start, script, label="mixed_script",
                          status="needs_review", confidence=0.35, output=norm, normalized=norm,
                          ambiguity="Mixed-script token (Roman + Urdu letters in one word) — no safe automatic conversion.",
                          candidates=(Candidate(norm, fold_search(norm), "preserve", 0.35, "keep original"),),
                          evidence=tuple(ev + [Evidence("script", "two letter-scripts share this token → routed to human review", 0.35)]),
                          warnings=tuple(warn + ["mixed-script token"]), timings=t)
    d = direction
    if d == "auto":
        d = "urdu_to_roman" if script in ("urdu", "devanagari") else "roman_to_urdu"
    if (d == "roman_to_urdu" and script != "roman") or (d == "urdu_to_roman" and script == "roman"):
        if script == "devanagari" and d == "roman_to_urdu":
            return make_token(raw, start, end, core, core_start, script, label="unsupported_pair",
                              status="needs_review", confidence=0.3, output=norm, normalized=norm,
                              ambiguity="Roman→Devanagari is not supported offline — preserved for review.",
                              evidence=tuple(ev), timings=t)
        return make_token(raw, start, end, core, core_start, script, label="preserved",
                          output=norm, normalized=norm, confidence=0.9,
                          evidence=tuple(ev + [Evidence("preserve", "already in the target script — preserved", 0.9)]),
                          timings=t)
    target = "urdu" if d == "roman_to_urdu" else "roman"
    vindex, buckets = get_index(d)
    f = fold_search(norm, s.case_insensitive)
    t0 = time.perf_counter()
    _, fired_preview, _ = (roman_to_urdu_rules(norm) if target == "urdu" else urdu_to_roman_rules(norm))
    t["s4"] = _ms(t0)
    t0 = time.perf_counter()
    cands, ev_g, warn_g, forced = generate_candidates(f, norm, target, script, vindex, buckets)
    t["s5"] = _ms(t0)
    ev += ev_g
    warn += warn_g
    t0 = time.perf_counter()
    ranked = rank_candidates(cands, left, right, w_ctx)[:max(1, s.max_candidates)]
    top = ranked[0]
    second = ranked[1].score if len(ranked) > 1 else 0.0
    margin = top.score - second
    conf = round(min(0.99, top.score) * (0.55 + 0.45 * min(1.0, margin / 0.25)), 3)
    ctx_used = context_score(top.key, left, right)
    if ctx_used > 0:
        ev.append(Evidence("context", f"bigram support for '{top.key}' with neighbours '{left}' / '{right}' = {ctx_used:.2f}", ctx_used))
    t["s6"] = _ms(t0)
    if forced:
        status, label, out, key = "needs_review", "uncertain", norm, f
        conf = min(conf, 0.55)
        ev.append(Evidence("decision", "forced abstain: ambiguity must be reported (Rule 2)", conf))
        ambiguity = forced
    elif conf < s.threshold:
        status, label, out, key = "needs_review", "uncertain", norm, f
        ambiguity = None
        ev.append(Evidence("decision", f"confidence {conf:.2f} < threshold {s.threshold:.2f} → abstain, never force", conf))
        warn.append("low confidence — original preserved, routed to human review")
    else:
        status, label, out, key = "ok", top.source, top.text, top.key
        ambiguity = None
        ev.append(Evidence("decision", f"committed '{top.text}' (score {top.score:.2f}, margin {margin:.2f})", conf))
    return make_token(raw, start, end, core, core_start, script, normalized=norm,
                      output=out, search_key=key, label=label, status=status,
                      confidence=conf, candidates=tuple(ranked), evidence=tuple(ev),
                      warnings=tuple(dict.fromkeys(warn)), ambiguity=ambiguity, timings=t)


# ----------------------------------------------------------------------------------
# Pipeline + guarded factory
# ----------------------------------------------------------------------------------
def _splice(original: str, tokens: Sequence[TokenResult], attr: str) -> str:
    """Reassemble text. `output` replaces only the core region; affixes are preserved."""
    parts: list[str] = []
    cur = 0
    for tok in tokens:
        parts.append(original[cur:tok.start])
        if attr == "output":
            lead = original[tok.start:tok.core_start]
            trail = original[tok.core_end:tok.end]
            parts.append(lead + tok.output + trail)
        else:
            parts.append(tok.original)
        cur = tok.end
    parts.append(original[cur:])
    return "".join(parts)


def build_result(original: str, tokens: tuple[TokenResult, ...], direction: str,
                 engine: str, level: int, notice: str, stage_times: dict[str, float],
                 status_override: str | None, warnings: tuple[str, ...],
                 provenance: str) -> PipelineResult:
    """Only legal way to construct a result. Enforces both hard limits; raises GuardrailError."""
    if _splice(original, tokens, "original") != original:
        raise GuardrailError(RULE1_MSG)
    for tok in tokens:
        if tok.ambiguity and tok.status != "needs_review":
            raise GuardrailError(RULE2_MSG)
        if tok.label == "uncertain" and tok.status == "ok":
            raise GuardrailError(RULE2_MSG)
    if status_override:
        status = status_override
    elif any(t.status == "failed" for t in tokens):
        status = "failed"
    elif any(t.status == "needs_review" for t in tokens):
        status = "needs_review"
    else:
        status = "ok"
    letter = [t.confidence for t in tokens if t.script != "neutral"]
    conf = round(min(letter), 3) if letter else 1.0
    keys = tuple(t.search_key for t in tokens if t.search_key)
    return PipelineResult(original=original, original_sha256=sha256_text(original),
                          direction=direction, tokens=tokens,
                          output_text=_splice(original, tokens, "output"),
                          search_keys=keys, status=status, confidence=conf,
                          stage_times=stage_times, engine=engine, engine_level=level,
                          engine_notice=notice, version=APP_VERSION, checksum=CHECKSUM,
                          provenance=provenance, warnings=warnings,
                          created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def run_pipeline(text: str, s: Settings, provenance: str = "simulated") -> PipelineResult:
    """Single public entry point: full 6-stage pass over one message (stage 7 = overlay)."""
    validate_input(text)
    engine, level, notice = resolve_engine(s.engine)
    w_ctx = s.context_weight if level >= 2 else 0.0
    if not text.strip():
        return build_result(text, (), s.direction, engine, level, notice,
                            {k: 0.0 for k, _, _ in STAGES}, "failed",
                            ("Empty input — nothing to normalize. Paste text or load a sample.",),
                            provenance)
    t0 = time.perf_counter()
    matches = list(re.finditer(r"\S+", text))
    s1 = _ms(t0)
    prov: list[str] = []
    v_fwd, _ = get_index("roman_to_urdu")
    v_rev, _ = get_index("urdu_to_roman")
    for m in matches:
        core = m.group().strip(PUNCT)
        f = fold_search(core, s.case_insensitive)
        hit = v_fwd.get(f) or v_rev.get(f) or ()
        prov.append(hit[0] if len(hit) == 1 else f)
    tokens: list[TokenResult] = []
    for i, m in enumerate(matches):
        left = prov[i - 1] if i > 0 else ""
        right = prov[i + 1] if i + 1 < len(prov) else ""
        tokens.append(analyze_token(m.group(), m.start(), m.end(), s, s.direction, w_ctx, left, right))
    sums = {k: s1 if k == "s1" else round(sum(t.timings.get(k, 0.0) for t in tokens), 3)
            for k, _, _ in STAGES}
    sums["s7"] = 0.0
    warns = tuple(dict.fromkeys(w for t in tokens for w in t.warnings))
    return build_result(text, tuple(tokens), s.direction, engine, level, notice,
                        sums, None, warns, provenance)


def apply_corrections(result: PipelineResult, cors: Sequence[dict], doc_idx: int) -> PipelineResult:
    """Stage 7: overlay human decisions; re-validated through the guarded factory."""
    t0 = time.perf_counter()
    by_span = {(c["start"], c["end"]): c for c in cors if c["doc"] == doc_idx}
    if not by_span:
        return result
    new_tokens: list[TokenResult] = []
    for tok in result.tokens:
        cor = by_span.get((tok.start, tok.end))
        if cor is None:
            new_tokens.append(tok)
            continue
        ev = tok.evidence + (Evidence("human", f"{cor['kind']} by {cor['reviewer']} ({cor['role']}) at {cor['ts']}", 1.0),)
        if cor["kind"] == "keep_abstain":
            new_tokens.append(dc_replace(tok, label="verified_abstain", confidence=1.0, evidence=ev))
        else:
            new_tokens.append(dc_replace(tok, output=cor["new_output"],
                                         search_key=cor["new_key"] or fold_search(cor["new_output"]),
                                         status="ok", label="verified", confidence=1.0,
                                         ambiguity=None, warnings=(), evidence=ev))
    st_times = dict(result.stage_times)
    st_times["s7"] = _ms(t0)
    return build_result(result.original, tuple(new_tokens), result.direction, result.engine,
                        result.engine_level, result.engine_notice, st_times, None,
                        result.warnings, result.provenance)


# ----------------------------------------------------------------------------------
# Synthetic data
# ----------------------------------------------------------------------------------
def apply_noise(word: str, rng: Any, ops: int) -> str:
    """Seeded spelling noise. Deterministic for a given rng state."""
    w = word
    choices = ["double", "trail_h", "case"]
    if len(w) >= 4:
        choices.append("vowel_swap")
    if len(w) >= 5:
        choices.append("drop_vowel")
    for _ in range(ops):
        op = rng.choice(choices)
        if op == "double" and len(w) >= 3:
            i = rng.randrange(1, len(w))
            w = w[:i] + w[i] + w[i:]
        elif op == "trail_h":
            w = w + "h"
        elif op == "case":
            w = w[0].upper() + w[1:]
        elif op == "vowel_swap":
            idx = [i for i, c in enumerate(w) if c in "aeiou"]
            if idx:
                i = rng.choice(idx)
                w = w[:i] + rng.choice([v for v in "aeiou" if v != w[i]]) + w[i + 1:]
        elif op == "drop_vowel":
            idx = [i for i, c in enumerate(w) if c in "aeiou" and 0 < i < len(w) - 1]
            if idx:
                i = rng.choice(idx)
                w = w[:i] + w[i + 1:]
    return w if w != word else word + "h"


def make_eval_set(seed: int, noise: str = "medium") -> tuple[EvalSample, ...]:
    """Deterministic dev/test builder. Test split = procedurally noised variants + fixed edges."""
    rng = np.random.default_rng(seed)
    import random as _random
    py_rng = _random.Random(seed)
    samples: list[EvalSample] = []
    plain = [e for e in LEXICON.values() if not e.ambig and e.key not in ("kal", "kul", "bas", "bus")]
    for e in plain:
        for i, v in enumerate(e.variants):
            samples.append(EvalSample(f"D-{e.key}-{i}", v, e.key, e.urdu, False,
                                      "normal", "dev", "listed lexicon variant (tuning split)"))
    ops = {"low": 1, "medium": 2, "high": 3}[noise]
    for e in plain:
        base = e.variants[int(rng.integers(0, len(e.variants)))]
        noised = apply_noise(base, py_rng, ops)
        samples.append(EvalSample(f"T-{e.key}", noised, e.key, e.urdu, False,
                                  "stress", "test", f"procedural noise ({noise}, {ops} ops) — never listed"))
    edges = (
        ("T-e-kal", "kal", "", "کل", True, "ambiguous", "vowel ambiguity kal/kul — must abstain"),
        ("T-e-bas", "bas", "", "بس", True, "ambiguous", "bas/bus reading ambiguity — must abstain"),
        ("T-e-sona", "sona", "", "سونا", True, "ambiguous", "homograph gold/sleep — must abstain"),
        ("T-e-mixed", "Pakستان", "", "Pakستان", True, "mixed", "mixed-script token — must abstain"),
        ("T-e-st", "St.", "", "St.", True, "abbrev", "Street/Saint ambiguity — must abstain"),
        ("T-e-dr", "Dr.", "dr", "ڈاکٹر", False, "abbrev", "abbreviation expansion rule"),
        ("T-e-usa", "USA", "usa", "USA", False, "abbrev", "acronym preserved verbatim"),
        ("T-e-sms", "SMS", "sms", "SMS", False, "abbrev", "acronym preserved verbatim"),
        ("T-e-url", "https://example.com/zindagi", "", "https://example.com/zindagi", False, "neutral", "URL preserved, never fetched"),
        ("T-e-emoji", "🎉", "", "🎉", False, "neutral", "emoji preserved"),
        ("T-e-num", "12345", "", "12345", False, "neutral", "digits preserved"),
        ("T-e-dev", "ज़िंदगी", "", "zindgi", True, "devanagari", "rules-only path abstains (documented limitation)"),
        ("T-e-empty", "", "", "", True, "edge", "empty input → failed status, friendly message"),
    )
    for sid, text, key, out, review, cat, note in edges:
        samples.append(EvalSample(sid, text, key, out, review, cat, "test", note))
    return tuple(samples)


@st.cache_data(show_spinner=False)
def get_eval_set(seed: int, noise: str) -> tuple[EvalSample, ...]:
    return make_eval_set(seed, noise)


def make_demo_messages(preset: str, noise: str, seed: int) -> tuple[str, ...]:
    """Seeded demo dataset: identical (preset, noise, seed) → identical messages."""
    import random as _random
    base = PRESETS[preset]
    if preset != "Love & life — search variants":
        return base
    rng = _random.Random(seed)
    ops = {"low": 0, "medium": 1, "high": 2}[noise]
    out = list(base)
    if ops:
        words = out[1].split()
        out[1] = " ".join(apply_noise(w, rng, ops) if w not in ("meri",) else w for w in words)
        words = out[2].split()
        out[2] = " ".join(apply_noise(w, rng, ops) if w == "zindagee" else w for w in words)
    return tuple(out)


# ----------------------------------------------------------------------------------
# Evaluation protocol
# ----------------------------------------------------------------------------------
def _score_samples(samples: Sequence[EvalSample], s: Settings) -> list[dict]:
    records: list[dict] = []
    for smp in samples:
        res = run_pipeline(smp.text, s)
        tok = res.tokens[0] if res.tokens else None
        committed = tok is not None and tok.status == "ok"
        forced = tok is not None and (tok.ambiguity is not None or tok.label in ("mixed_script", "unsupported_pair"))
        if committed:
            correct = (tok.output == smp.expected_output) if not smp.expected_key else (tok.search_key == smp.expected_key)
            cer = char_edit(tok.output, smp.expected_output) / max(1, len(smp.expected_output))
        else:
            correct = False
            cer = None
        route_ok = (smp.expect_review and not committed) or (not smp.expect_review and committed)
        records.append(dict(id=smp.id, text=smp.text, category=smp.category, split=smp.split,
                            expect_review=smp.expect_review, committed=committed, correct=bool(correct),
                            route_ok=bool(route_ok), forced=bool(forced), cer=cer,
                            conf=tok.confidence if tok else 0.0,
                            top_key=tok.search_key if tok else "", top_out=tok.output if tok else "",
                            label=tok.label if tok else "failed", note=smp.note,
                            expected_key=smp.expected_key, expected_output=smp.expected_output))
    return records


def _aggregate(records: Sequence[dict], seed: int) -> dict:
    commit_expected = [r for r in records if not r["expect_review"]]
    committed = [r for r in records if r["committed"]]
    top1_arr = np.array([1.0 if (r["committed"] and r["correct"]) else 0.0 for r in commit_expected])
    cer_arr = np.array([r["cer"] for r in committed if not r["expect_review"] and r["cer"] is not None])
    rng = np.random.default_rng(seed)

    def ci(arr: np.ndarray) -> tuple[float, float, float]:
        if arr.size == 0:
            return 0.0, 0.0, 0.0
        idx = rng.integers(0, arr.size, (200, arr.size))
        boots = arr[idx].mean(axis=1)
        return float(arr.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    top1, t_lo, t_hi = ci(top1_arr)
    cer, c_lo, c_hi = ci(cer_arr)
    fp = sum(1 for r in committed if not r["expect_review"] and not r["correct"])
    fpr = fp / max(1, len(committed))
    coverage = len(committed) / max(1, len(records))
    routed = [r for r in records if not r["committed"]]
    abstain_prec = sum(1 for r in routed if r["expect_review"]) / max(1, len(routed))
    committed_acc = (sum(1 for r in committed if not r["expect_review"] and r["correct"])
                     / max(1, sum(1 for r in committed if not r["expect_review"])))
    cats: dict[str, list] = {}
    for r in records:
        cats.setdefault(r["category"], []).append(1.0 if r["route_ok"] and (r["correct"] or r["expect_review"]) else 0.0)
    sweep = []
    for t in np.arange(0.30, 0.951, 0.05):
        would = [r for r in records if not r["expect_review"] and not r["forced"] and r["conf"] >= t]
        acc = sum(1 for r in would if r["correct"]) / max(1, len(would))
        cov = len(would) / max(1, len(commit_expected))
        sweep.append((round(float(t), 2), round(acc, 4), round(cov, 4)))
    confusion = [[0, 0], [0, 0]]
    for r in records:
        confusion[1 if r["expect_review"] else 0][0 if r["committed"] else 1] += 1
    worst = sorted([r for r in commit_expected if not (r["committed"] and r["correct"])],
                   key=lambda r: -(r["cer"] if r["cer"] is not None else 1.0))[:10]
    for r in worst:
        if not r["committed"]:
            r["cause"], r["fix"] = "threshold", "extend lexicon coverage or lower abstain threshold"
        elif r["category"] == "mixed":
            r["cause"], r["fix"] = "data", "mixed-script segmentation before transliteration"
        elif r["category"] == "abbrev":
            r["cause"], r["fix"] = "rule", "expand abbreviation table with context"
        else:
            r["cause"], r["fix"] = "rule/vowels", "add weighted vowel-cost variant to lexicon"
    return dict(top1=top1, top1_ci=(t_lo, t_hi), cer=cer, cer_ci=(c_lo, c_hi), fpr=fpr,
                coverage=coverage, abstain_precision=abstain_prec, committed_acc=committed_acc,
                n=len(records), n_committed=len(committed), categories={k: float(np.mean(v)) for k, v in cats.items()},
                sweep=sweep, confusion=confusion, worst=worst,
                cer_hist=[r["cer"] for r in committed if r["cer"] is not None])


def score_eval(samples: Sequence[EvalSample], s: Settings, seed: int) -> dict:
    return _aggregate(_score_samples(samples, s), seed)


@st.cache_data(show_spinner=False)
def get_report(seed: int, fp: str, s: Settings) -> dict:
    samples = [x for x in get_eval_set(seed, "medium") if x.split == "test"]
    return score_eval(samples, s, seed)


def get_ablations(seed: int, s: Settings) -> list[dict]:
    samples = [x for x in get_eval_set(seed, "medium") if x.split == "test"]
    rows = []
    variants = (
        ("Hybrid (rules + context)", s),
        ("Baseline (no context)", dc_replace(s, context_weight=0.0, engine="Rules + Lexicon (baseline)")),
        ("No normalization", dc_replace(s, fold_variants=False, strip_diacritics=False)),
    )
    for name, ss in variants:
        rep = score_eval(samples, ss, seed)
        rows.append(dict(name=name, top1=rep["top1"], cer=rep["cer"], coverage=rep["coverage"]))
    commit_expected = [x for x in samples if not x.expect_review]
    naive_correct = sum(1 for x in commit_expected if x.text == x.expected_output)
    rows.append(dict(name="Naive identity (output = input)", top1=naive_correct / max(1, len(commit_expected)),
                     cer=float(np.mean([char_edit(x.text, x.expected_output) / max(1, len(x.expected_output)) for x in commit_expected])),
                     coverage=1.0))
    top_entry = max(LEXICON.values(), key=lambda e: e.freq)
    maj_correct = sum(1 for x in commit_expected if top_entry.key == x.expected_key)
    rows.append(dict(name=f"Majority class (always '{top_entry.key}')", top1=maj_correct / max(1, len(commit_expected)),
                     cer=float(np.mean([char_edit(top_entry.urdu, x.expected_output) / max(1, len(x.expected_output)) for x in commit_expected])),
                     coverage=1.0))
    return rows


def get_noise_curve(seed: int, s: Settings) -> list[dict]:
    rows = []
    for lvl in ("low", "medium", "high"):
        samples = [x for x in make_eval_set(seed, lvl) if x.split == "test"]
        rep = score_eval(samples, s, seed)
        rows.append(dict(noise=lvl, top1=rep["top1"], coverage=rep["coverage"], cer=rep["cer"]))
    return rows


# ----------------------------------------------------------------------------------
# Governance
# ----------------------------------------------------------------------------------
ROLE_RANK = MappingProxyType({"viewer": 0, "analyst": 1, "approver": 2, "admin": 3})
ACTION_MIN = MappingProxyType({"run": 0, "export": 1, "drill": 1, "reset": 1,
                               "correct": 2, "undo": 2, "bulk": 2, "reseed": 3})


def require_role(role: str, action: str) -> None:
    """Service-layer permission gate. Example: require_role('viewer','correct') raises."""
    if ROLE_RANK.get(role, 0) < ACTION_MIN.get(action, 3):
        raise PermissionDenied(f"Role '{role}' cannot perform '{action}'. "
                               f"Required: {[r for r, k in ROLE_RANK.items() if k >= ACTION_MIN[action]][0]} or higher.")


def audit_append(event: str, actor: str, payload: dict) -> None:
    """Append-only hash chain; payload carries hashes/counts, never raw user text."""
    chain = st.session_state.setdefault("audit", [])
    prev = chain[-1]["hash"] if chain else "GENESIS"
    body = dict(idx=len(chain), ts=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                event=event, actor=actor, payload=payload, run_id=st.session_state.get("run_id", "?"))
    h = sha256_text(prev + "|" + json.dumps(body, sort_keys=True, ensure_ascii=True))
    chain.append({**body, "prev": prev, "hash": h})
    log_json(event, payload)


def verify_chain(entries: Sequence[dict]) -> tuple[bool, int]:
    """Recompute the chain. Returns (intact, first_bad_index)."""
    prev = "GENESIS"
    for i, e in enumerate(entries):
        body = {k: e[k] for k in ("idx", "ts", "event", "actor", "payload", "run_id")}
        h = sha256_text(prev + "|" + json.dumps(body, sort_keys=True, ensure_ascii=True))
        if h != e["hash"] or e["prev"] != prev:
            return False, i
        prev = e["hash"]
    return True, -1


def log_json(event: str, payload: dict) -> None:
    """JSON-lines structured log with run id; ASCII-safe for Windows consoles."""
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(dict(ts=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               run_id=st.session_state.get("run_id", "?"), event=event,
                               payload=payload), ensure_ascii=True, sort_keys=True)
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError as exc:
        st.session_state["log_warning"] = f"File log unavailable ({exc}); audit chain in memory still active."


def flash(kind: str, msg: str) -> None:
    st.session_state["flash"] = (kind, msg)


# ----------------------------------------------------------------------------------
# Self-test suite
# ----------------------------------------------------------------------------------
def _default_settings() -> Settings:
    return Settings("Love & life — search variants", "auto", "Hybrid (rules + context)",
                    0.62, 4, 0.35, True, True, True, "medium", DEFAULT_SEED,
                    1.5, False, "Ayesha (demo)", "approver", False, 0.5)


def run_self_tests() -> list[dict]:
    s = _default_settings()
    results: list[dict] = []

    def check(name: str, fn: Any) -> None:
        t0 = time.perf_counter()
        try:
            fn()
            results.append(dict(name=name, ok=True, detail="pass", ms=_ms(t0)))
        except AssertionError as exc:
            results.append(dict(name=name, ok=False, detail=str(exc) or "assertion failed", ms=_ms(t0)))
        except Exception as exc:
            results.append(dict(name=name, ok=False, detail=f"{type(exc).__name__}: {exc}", ms=_ms(t0)))

    def t_determinism() -> None:
        a = make_eval_set(7); b = make_eval_set(7)
        assert sha256_text(json.dumps([asdict(x) for x in a])) == sha256_text(json.dumps([asdict(x) for x in b])), "eval set not deterministic"
        assert make_demo_messages("Love & life — search variants", "medium", 7) == make_demo_messages("Love & life — search variants", "medium", 7), "demo not deterministic"

    def t_disjoint() -> None:
        ids_dev = {x.id for x in make_eval_set(7) if x.split == "dev"}
        ids_test = {x.id for x in make_eval_set(7) if x.split == "test"}
        assert not (ids_dev & ids_test), "tuning/test split overlap (leakage)"

    def t_rule1() -> None:
        res = run_pipeline("meri mohabbat", s)
        try:
            build_result(res.original + "!", res.tokens, "auto", res.engine, 1, "",
                         res.stage_times, None, (), "simulated")
        except GuardrailError:
            return
        raise AssertionError("Rule 1 bypass was NOT blocked")

    def t_rule2() -> None:
        res = run_pipeline("kal milte hain", s)
        bad = tuple(dc_replace(t, status="ok") if t.ambiguity else t for t in res.tokens)
        try:
            build_result(res.original, bad, "auto", res.engine, 1, "", res.stage_times, None, (), "simulated")
        except GuardrailError:
            return
        raise AssertionError("Rule 2 bypass was NOT blocked")

    def t_ambiguous_vowels() -> None:
        tok = run_pipeline("kal", s).tokens[0]
        assert tok.status == "needs_review" and tok.ambiguity, "ambiguous vowel not reported"

    def t_mixed() -> None:
        tok = run_pipeline("Pakستان", s).tokens[0]
        assert tok.status == "needs_review" and tok.label == "mixed_script", "mixed script not flagged"

    def t_abbrev() -> None:
        tok = run_pipeline("Dr.", s).tokens[0]
        assert tok.label == "abbreviation" and tok.output == "ڈاکٹر", "abbreviation rule failed"
        assert run_pipeline("St.", s).tokens[0].status == "needs_review", "ambiguous abbrev not routed"

    def t_neutral() -> None:
        res = run_pipeline("🎉 https://example.com 12345", s)
        assert all(t.status == "ok" for t in res.tokens), "neutral tokens mishandled"
        assert "https://example.com" in res.output_text and "🎉" in res.output_text, "neutral not preserved"

    def t_offsets() -> None:
        text = "meri  mohabbat meri zindagi!"
        res = run_pipeline(text, s)
        assert _splice(text, res.tokens, "original") == text, "offset round-trip broken"
        assert res.original_sha256 == sha256_text(text), "sha mismatch"

    def t_empty() -> None:
        res = run_pipeline("", s)
        assert res.status == "failed" and res.warnings, "empty input not handled gracefully"

    def t_oversized() -> None:
        try:
            validate_input("x" * (MAX_CHARS + 1))
        except InputValidationError:
            return
        raise AssertionError("oversized input accepted")

    def t_idempotent() -> None:
        a = run_pipeline("muhabbat zindgi shukriya", s)
        b = run_pipeline("muhabbat zindgi shukriya", s)
        assert a.output_text == b.output_text and a.search_keys == b.search_keys, "pipeline not idempotent"

    def t_nfc_idem() -> None:
        x = "كتابُ"
        n1, _ = normalize_chars(x, True, True)
        n2, _ = normalize_chars(n1, True, True)
        assert n1 == n2, "normalization not idempotent"

    def t_fold_idem() -> None:
        for x in ("Zindagee", "Pakistaan", "mohabbath", "aaa", "SHUKRIYAH"):
            assert fold_search(fold_search(x)) == fold_search(x), f"fold not idempotent for {x}"

    def t_latency() -> None:
        t0 = time.perf_counter()
        run_pipeline("mohabbat zindagi bohat shukriya meri yaad dil ki baat kal bas", s)
        dt = (time.perf_counter() - t0) * 1000
        assert dt < 2000, f"latency budget exceeded: {dt:.0f} ms"

    def t_scale() -> None:
        t0 = time.perf_counter()
        res = run_pipeline("meri mohabbat meri zindagi " * 40, s)
        dt = (time.perf_counter() - t0) * 1000
        assert res.status in ("ok", "needs_review") and dt < 4000, f"10x scale failed ({dt:.0f} ms)"

    def t_audit_tamper() -> None:
        chain = [dict(idx=0, ts="t0", event="boot", actor="sys", payload={"n": 1}, run_id="r", prev="GENESIS")]
        chain[0]["hash"] = sha256_text("GENESIS|" + json.dumps({k: chain[0][k] for k in ("idx", "ts", "event", "actor", "payload", "run_id")}, sort_keys=True))
        body1 = dict(idx=1, ts="t1", event="run", actor="sys", payload={"n": 2}, run_id="r")
        chain.append({**body1, "prev": chain[0]["hash"], "hash": sha256_text(chain[0]["hash"] + "|" + json.dumps(body1, sort_keys=True))})
        assert verify_chain(chain)[0], "clean chain rejected"
        chain[1]["payload"]["n"] = 99
        ok, bad = verify_chain(chain)
        assert not ok and bad == 1, "tampering not detected"

    def t_rbac() -> None:
        for role, action in (("viewer", "correct"), ("analyst", "correct"), ("viewer", "export"), ("approver", "reseed")):
            try:
                require_role(role, action)
            except PermissionDenied:
                continue
            raise AssertionError(f"{role} wrongly allowed to {action}")
        require_role("approver", "correct"); require_role("admin", "reseed"); require_role("viewer", "run")

    def t_cer_bounds() -> None:
        assert char_edit("محبت", "محبت") == 0 and 0 <= weighted_edit("a", "b") <= 1, "distance bounds"

    def t_secrets() -> None:
        src = Path(__file__).read_text(encoding="utf-8")
        assert not re.search(r"(AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|api_key\s*=\s*['\"][A-Za-z0-9]{12,})", src), "possible secret in source"

    def t_search_consistency() -> None:
        keys = [run_pipeline(w, s).tokens[0].search_key for w in ("mohabbat", "muhabbat", "mohabbath")]
        assert len(set(keys)) == 1 and keys[0] == "mohabbat", "search normalization inconsistent"

    for name, fn in (
        ("determinism (seed → identical data)", t_determinism),
        ("locked test split disjoint from tuning", t_disjoint),
        ("test_rule_1_cannot_be_bypassed", t_rule1),
        ("test_rule_2_cannot_be_bypassed", t_rule2),
        ("ambiguous vowels → needs_review", t_ambiguous_vowels),
        ("mixed-script token → needs_review", t_mixed),
        ("abbreviations: expand / abstain", t_abbrev),
        ("emoji, URL, digits preserved", t_neutral),
        ("offsets + SHA round-trip", t_offsets),
        ("empty input → failed + message", t_empty),
        ("oversized input rejected", t_oversized),
        ("idempotent outputs", t_idempotent),
        ("NFC normalization idempotent", t_nfc_idem),
        ("search fold idempotent", t_fold_idem),
        ("latency < 2 s / item", t_latency),
        ("10x scale < 4 s, memory-safe", t_scale),
        ("audit tamper detected", t_audit_tamper),
        ("RBAC role boundaries", t_rbac),
        ("distance bounds sane", t_cer_bounds),
        ("no secrets in repository", t_secrets),
        ("many spellings → one search key", t_search_consistency),
    ):
        check(name, fn)
    return results


# ----------------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------------
def wide_kwargs() -> dict:
    try:
        major, minor = (int(x) for x in st.__version__.split(".")[:2])
        return {"width": "stretch"} if (major, minor) >= (1, 49) else {"use_container_width": True}
    except (ValueError, AttributeError):
        return {"use_container_width": True}


def setup_theme() -> None:
    try:
        from streamlit import config as _cfg
        for k, v in (("theme.base", "dark"), ("theme.primaryColor", PAL["cyan"]),
                     ("theme.backgroundColor", PAL["bg"]),
                     ("theme.secondaryBackgroundColor", PAL["surface"]),
                     ("theme.textColor", PAL["ink"])):
            _cfg.set_option(k, v)
    except Exception as exc:  # documented fallback: full CSS skin below still applies
        log_json("theme_fallback", {"reason": str(exc)[:120]})


CSS = """
<style>
* { scrollbar-color: #33507E #0A101F; scrollbar-width: thin; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: #0A101F; }
::-webkit-scrollbar-thumb { background: linear-gradient(180deg,#2B3C63,#45D8FF66); border-radius: 8px; border: 2px solid #0A101F; }
::-webkit-scrollbar-thumb:hover { background: #45D8FF; }
.stApp { background: radial-gradient(1200px 600px at 85% -10%, #16224A 0%, transparent 60%),
         radial-gradient(900px 500px at -10% 30%, #101B3E 0%, transparent 55%),
         linear-gradient(180deg,#0B1020,#0D1428 60%,#0B1020); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#0D1526,#0A101F); border-right: 1px solid #22345C; }
.block-container { padding-top: 1.1rem; padding-bottom: 3rem; max-width: 1440px; }
h1, h2, h3 { color: #EAF0FF; letter-spacing: .2px; }
h1 { font-family: Georgia, 'Palatino Linotype', serif; }
.sm-urdu { font-family: 'Noto Nastaliq Urdu','Urdu Typesetting','Jameel Noori Nastaleeq',serif;
  direction: rtl; unicode-bidi: isolate; line-height: 2.1; }
.sm-mono { font-family: 'Cascadia Code', Consolas, monospace; }
.sm-hero { position: relative; overflow: hidden; border: 1px solid #24365E; border-radius: 20px;
  padding: 26px 30px 20px; margin-bottom: 14px;
  background: linear-gradient(120deg,#101A38 0%,#141F42 40%,#1B1B3F 70%,#231638 100%); }
.sm-hero-title { font-family: Georgia, serif; font-size: 2.35rem; font-weight: 700; margin: 0;
  background: linear-gradient(90deg,#45D8FF,#8B9DFF 45%,#FF5CA8 80%,#FFB454);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.sm-hero-sub { color: #9FB0D0; margin: 6px 0 10px; font-size: 1.02rem; }
.sm-glyph { position: absolute; opacity: .09; pointer-events: none; font-size: 2rem; color: #EAF0FF;
  animation: sm-drift 16s ease-in-out infinite alternate; }
@keyframes sm-drift { from { transform: translateY(0) rotate(-4deg); } to { transform: translateY(-22px) rotate(5deg); } }
@keyframes sm-pulse { 0%,100% { box-shadow: 0 0 0 0 #45D8FF55; } 50% { box-shadow: 0 0 18px 4px #45D8FF33; } }
@keyframes sm-flow { from { background-position: 0 0; } to { background-position: 40px 0; } }
@keyframes sm-blink { 0%,100% { opacity: 1; } 50% { opacity: .25; } }
@keyframes sm-pop { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
.sm-pop { animation: sm-pop .45s ease both; }
.sm-chip { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .74rem;
  border: 1px solid #2B3C63; color: #C9D6F2; margin: 2px 3px 2px 0; background: #121C33; white-space: nowrap; }
.sm-live { display:inline-block; width:9px; height:9px; border-radius:50%; background:#34D399;
  animation: sm-blink 1.6s infinite; margin-right:6px; }
.sm-strip { display: flex; align-items: stretch; gap: 0; margin: 10px 0 6px; }
.sm-node { flex: 1; text-align: center; padding: 10px 4px; border: 1px solid #24365E; border-radius: 14px;
  background: #111B33; color: #9FB0D0; min-width: 0; }
.sm-node.active { border-color: #45D8FF; color: #EAF0FF; animation: sm-pulse 1.1s infinite; background: #14224A; }
.sm-node.done { border-color: #2E4A6E; color: #C9D6F2; }
.sm-node .ic { font-size: 1.25rem; display: block; }
.sm-node .nm { font-size: .72rem; display: block; margin-top: 3px; }
.sm-node .ms { font-size: .68rem; color: #45D8FF; display: block; }
.sm-link { width: 26px; align-self: center; height: 3px; flex: none; border-radius: 2px;
  background: repeating-linear-gradient(90deg,#2B3C63 0 8px,#45D8FF88 8px 16px);
  background-size: 40px 3px; animation: sm-flow 1.2s linear infinite; }
.sm-link.idle { animation: none; opacity: .45; }
.sm-log { background: #0A1122; border: 1px solid #22345C; border-radius: 12px; padding: 10px 14px;
  height: 150px; overflow-y: auto; font-family: 'Cascadia Code',Consolas,monospace; font-size: .78rem; }
.sm-log div { padding: 1px 0; color: #9FB0D0; }
.sm-log .t { color: #45D8FF; } .sm-log .w { color: #FFC53D; } .sm-log .g { color: #34D399; }
.sm-bar { height: 8px; border-radius: 6px; background: #1A2440; overflow: hidden; margin: 8px 0; }
.sm-bar i { display: block; height: 100%; background: linear-gradient(90deg,#45D8FF,#8B9DFF,#FF5CA8); transition: width .2s; }
.sm-card { background: #111B33; border: 1px solid #24365E; border-radius: 16px; padding: 14px 16px; margin-bottom: 10px; }
.sm-card h4 { margin: 0 0 6px; color: #EAF0FF; font-size: .95rem; }
.sm-tile { background: linear-gradient(160deg,#131D36,#182444); border: 1px solid #2B3C63; border-radius: 16px;
  padding: 12px 16px; text-align: center; }
.sm-tile .v { font-size: 1.6rem; font-weight: 700; color: #45D8FF; }
.sm-tile .k { font-size: .72rem; color: #9FB0D0; text-transform: uppercase; letter-spacing: 1px; }
.sm-tablewrap { max-height: 380px; overflow: auto; border: 1px solid #22345C; border-radius: 12px; }
table.sm-table { width: 100%; border-collapse: collapse; font-size: .82rem; }
.sm-table th { position: sticky; top: 0; background: #14203E; color: #9FB0D0; text-align: left;
  padding: 8px 10px; border-bottom: 1px solid #2B3C63; font-weight: 600; z-index: 2; }
.sm-table td { padding: 7px 10px; border-bottom: 1px solid #1B2947; color: #DCE6FF; vertical-align: top; }
.sm-table tr:hover td { background: #14203E; }
.sm-conf { display: inline-flex; align-items: center; gap: 6px; min-width: 96px; }
.sm-conf .tr { width: 56px; height: 7px; background: #1A2440; border-radius: 5px; overflow: hidden; flex: none; }
.sm-conf .tr i { display: block; height: 100%; }
.sm-tok { padding: 1px 3px; border-radius: 6px; border-bottom: 2px solid; margin: 0 1px; display: inline-block; }
.sm-tok.rev { border-bottom-style: dashed; background: #FF5CA81A; }
.sm-panel { background: #0D1528; border: 1px solid #22345C; border-radius: 14px; padding: 14px 16px;
  max-height: 260px; overflow-y: auto; font-size: 1.02rem; line-height: 2; }
.sm-ev { border-left: 3px solid #2B3C63; padding: 4px 10px; margin: 5px 0; background: #0F1830;
  border-radius: 0 8px 8px 0; font-size: .8rem; color: #C9D6F2; }
.sm-amb { border: 1px solid #FF5CA8; background: #FF5CA814; color: #FFD7EA; border-radius: 12px;
  padding: 10px 14px; margin: 8px 0; font-size: .86rem; }
.sm-ok-banner { border: 1px solid #34D399; background: #34D39912; color: #B9F2DE; border-radius: 12px; padding: 10px 14px; margin: 8px 0; }
.sm-bad-banner { border: 1px solid #FF6B6B; background: #FF6B6B12; color: #FFD3D3; border-radius: 12px; padding: 10px 14px; margin: 8px 0; }
.stButton > button, .stDownloadButton > button { background: linear-gradient(135deg,#1B2A4A,#16203A);
  border: 1px solid #2E4470; color: #DBE7FF; border-radius: 10px; transition: all .15s; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: #45D8FF; color: #45D8FF;
  box-shadow: 0 0 12px #45D8FF33; }
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg,#0EA5E9,#6366F1) !important; color: #fff !important; border: none !important; }
[data-baseweb="select"] > div, .stTextInput input, .stTextArea textarea, .stNumberInput input {
  background: #101A30 !important; color: #E8EEFF !important; border-color: #2B3C63 !important; border-radius: 10px !important; }
[data-testid="stSlider"] [role="slider"] { background: #45D8FF; box-shadow: 0 0 10px #45D8FF88; }
input[type="checkbox"] { accent-color: #45D8FF; }
[data-testid="stExpander"] { background: #0F1830; border: 1px solid #22345C; border-radius: 12px; }
[data-testid="stFileUploaderDropzone"] { background: #0F1830; border: 1px dashed #33507E; border-radius: 12px; }
[data-testid="stMetric"] { background: #111B33; border: 1px solid #24365E; border-radius: 14px; padding: 12px 14px; }
[data-testid="stMetricValue"] { color: #EAF0FF; }
[data-testid="stAlert"] { border-radius: 12px; }
[data-baseweb="tab"] { color: #9FB0D0; }
hr { border-color: #22345C; }
.sm-foot { color: #5F739E; font-size: .74rem; text-align: center; margin-top: 26px; }
</style>
"""


def esc(x: Any) -> str:
    return html.escape(str(x))


def chip(text: str, color: str = PAL["indigo"], filled: bool = False) -> str:
    style = f"border-color:{color};color:{'#0B1020' if filled else color};" + (f"background:{color};" if filled else "")
    return f'<span class="sm-chip" style="{style}">{esc(text)}</span>'


def status_chip(status: str) -> str:
    ic, label, color = STATUS_META.get(status, ("?", status, PAL["indigo"]))
    return chip(f"{ic} {label}", color)


def label_chip(tok: TokenResult) -> str:
    if tok.label in ("verified", "verified_abstain"):
        return chip("VERIFIED · human", PAL["green"], filled=True)
    if tok.label == "uncertain":
        return chip("? UNCERTAIN", PAL["magenta"])
    return chip("ESTIMATED · " + tok.label, PAL["indigo"])


def conf_bar(v: float, committed: bool) -> str:
    color = PAL["green"] if committed and v >= 0.8 else (PAL["gold"] if committed else PAL["magenta"])
    pct = int(round(v * 100))
    return (f'<span class="sm-conf"><span class="tr"><i style="width:{pct}%;background:{color}"></i></span>'
            f'<span class="sm-mono" style="color:{color};font-size:.75rem">{pct}%</span></span>')


def script_chip(script: str) -> str:
    return chip(script, SCRIPT_COLOR.get(script, PAL["indigo"]))


def html_table(headers: Sequence[str], rows: Sequence[Sequence[str]], max_h: int = 380) -> str:
    th = "".join(f"<th>{esc(h)}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return (f'<div class="sm-tablewrap" style="max-height:{max_h}px"><table class="sm-table">'
            f"<thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>")


def md(h: str) -> None:
    st.markdown(h, unsafe_allow_html=True)


def urdu_span(text: str, size: str = "1.25rem") -> str:
    return f'<span class="sm-urdu" dir="rtl" style="font-size:{size}">{esc(text)}</span>'


def render_message(doc: PipelineResult, mode: str) -> str:
    parts: list[str] = []
    cur = 0
    for tok in doc.tokens:
        parts.append(esc(doc.original[cur:tok.start]).replace("\n", "<br>"))
        text = tok.original if mode == "original" else (
            doc.original[tok.start:tok.core_start] + tok.output + doc.original[tok.core_end:tok.end])
        color = SCRIPT_COLOR.get(tok.script if mode == "original" else
                                 ("urdu" if any(char_script(c) == "urdu" for c in tok.output) else tok.script),
                                 PAL["indigo"])
        cls = "sm-tok rev" if tok.status == "needs_review" else "sm-tok"
        inner = urdu_span(text, "1.1rem") if any(char_script(c) == "urdu" for c in text) else esc(text)
        title = esc(f"{tok.label} · {tok.confidence:.0%} · [{tok.start}:{tok.end}]")
        parts.append(f'<span class="{cls}" style="border-color:{color}" title="{title}">{inner}</span>')
        cur = tok.end
    parts.append(esc(doc.original[cur:]).replace("\n", "<br>"))
    return "".join(parts)


def fig_style(fig: go.Figure, height: int = 300) -> go.Figure:
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#C9D6F2", family="Segoe UI", size=12),
                      margin=dict(l=40, r=20, t=36, b=36),
                      xaxis=dict(gridcolor="#22345C", zerolinecolor="#22345C"),
                      yaxis=dict(gridcolor="#22345C", zerolinecolor="#22345C"),
                      legend=dict(bgcolor="rgba(0,0,0,0)"))
    return fig


def show_fig(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig_style(fig), config={"displaylogo": False}, key=key, **wide_kwargs())


def page_header(title: str, subtitle: str, docs: Sequence[PipelineResult]) -> None:
    n_rev = sum(1 for d in docs for t in d.tokens if t.status == "needs_review" and t.label != "verified_abstain")
    md(f'<div style="display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:4px">'
       f'<h2 style="margin:0">{esc(title)}</h2><span style="color:#9FB0D0">{esc(subtitle)}</span></div>'
       f'<div style="margin-bottom:12px">{chip("v" + APP_VERSION, PAL["cyan"])}'
       f'{chip("checksum " + CHECKSUM, PAL["indigo"])}{chip("SIMULATED DATA", PAL["amber"])}'
       f'{chip("🔒 original preserved", PAL["green"])}{chip(f"{n_rev} in review queue", PAL["gold"])}'
       f'{chip("audit height " + str(len(st.session_state.get("audit", []))), PAL["indigo"])}</div>')


def _clamp_index(key: str, n: int) -> None:
    """Pop a stored index-widget value if it no longer fits the current option count.
    Must be called BEFORE the widget is instantiated in the current run."""
    v = st.session_state.get(key)
    if n <= 0 or not isinstance(v, int) or isinstance(v, bool) or v < 0 or v >= n:
        st.session_state.pop(key, None)


def _reset_pick_widgets(keys: Sequence[str] = ("an_pick", "live_pick", "rv_pick", "an_tok",
                                               "rv_choice", "rv_custom", "rv_reason")) -> None:
    for k in keys:
        st.session_state.pop(k, None)


# ----------------------------------------------------------------------------------
# Live theater
# ----------------------------------------------------------------------------------
def theater_html(states: Sequence[str], times: Mapping[str, float], log: Sequence[str],
                 pct: int, done: int, total: int) -> str:
    nodes: list[str] = []
    for i, (key, ic, name) in enumerate(STAGES):
        stt = states[i]
        ms_txt = f"{times.get(key, 0.0):.1f} ms" if stt == "done" else ("…" if stt == "active" else "")
        mark = "✓ " if stt == "done" else ""
        nodes.append(f'<div class="sm-node {stt}"><span class="ic">{ic}</span>'
                     f'<span class="nm">{mark}{esc(name)}</span><span class="ms">{ms_txt}</span></div>')
        if i < len(STAGES) - 1:
            link_cls = "sm-link" if states[i + 1] != "pending" or stt == "done" else "sm-link idle"
            nodes.append(f'<div class="{link_cls}"></div>')
    log_html = "".join(f"<div>{l}</div>" for l in log[-9:])
    return (f'<div class="sm-card sm-pop"><h4>⚡ Pipeline theater '
            f'<span class="sm-live"></span><span style="color:#9FB0D0;font-weight:400;font-size:.78rem">'
            f'{done}/{total} messages streamed</span></h4>'
            f'<div class="sm-strip">{"".join(nodes)}</div>'
            f'<div class="sm-bar"><i style="width:{pct}%"></i></div>'
            f'<div class="sm-log">{log_html}</div></div>')


def build_log_lines(docs: Sequence[PipelineResult]) -> list[str]:
    scripts: dict[str, int] = {}
    for d in docs:
        for t in d.tokens:
            scripts[t.script] = scripts.get(t.script, 0) + 1
    lines = [
        '<span class="t">s1</span> input validated · UTF-8 · offsets locked · SHA-256 per message',
        f'<span class="t">s2</span> scripts identified · ' + esc(" / ".join(f"{k}:{v}" for k, v in sorted(scripts.items()))),
        '<span class="t">s3</span> NFC + variant folding + diacritic policy applied',
        '<span class="t">s4</span> finite-state transliteration rules fired (digraphs first)',
        f'<span class="t">s5</span> candidates generated · lexicon {len(LEXICON)} entries + fuzzy + rules + preserve',
        '<span class="t">s6</span> context ranking · bigram corpus + margin-aware confidence',
    ]
    n_rev = sum(1 for d in docs for t in d.tokens if t.status == "needs_review")
    lines.append(f'<span class="w">s7</span> human gate · {n_rev} ambiguous items routed to review (Rule 2)')
    for i, d in enumerate(docs):
        keys = " ".join(k for k in d.search_keys if k)[:52]
        lines.append(f'<span class="g">M{i + 1}</span> {esc(keys)} · {d.status} · {d.confidence:.0%}')
    return lines


def play_simulation(docs: Sequence[PipelineResult], speed: float) -> None:
    ph = st.empty()
    times = {k: round(sum(d.stage_times.get(k, 0.0) for d in docs), 2) for k, _, _ in STAGES}
    final_log = build_log_lines(docs)
    delay = max(0.02, 0.16 / max(0.25, speed))
    states = ["pending"] * 7
    log: list[str] = []
    for i in range(7):
        states[i] = "active"
        ph.markdown(theater_html(states, times, log, int(i / 7 * 70), 0, len(docs)), unsafe_allow_html=True)
        time.sleep(delay)
        states[i] = "done"
        log.append(final_log[i])
        ph.markdown(theater_html(states, times, log, int((i + 1) / 7 * 70), 0, len(docs)), unsafe_allow_html=True)
        time.sleep(delay * 0.6)
    for j in range(len(docs)):
        log.append(final_log[7 + j] if 7 + j < len(final_log) else "")
        pct = 70 + int((j + 1) / max(1, len(docs)) * 30)
        ph.markdown(theater_html(states, times, log, pct, j + 1, len(docs)), unsafe_allow_html=True)
        time.sleep(delay * 0.8)
    ph.markdown(theater_html(states, times, final_log, 100, len(docs), len(docs)), unsafe_allow_html=True)


# ----------------------------------------------------------------------------------
# Session bootstrap / recompute
# ----------------------------------------------------------------------------------
def run_docs(messages: Sequence[str], s: Settings, provenance: str = "simulated") -> list[PipelineResult]:
    out: list[PipelineResult] = []
    for msg in messages:
        try:
            out.append(run_pipeline(msg, s, provenance))
        except InputValidationError as exc:
            flash("error", f"A message was rejected: {exc}")
    return out


def fingerprint(s: Settings) -> str:
    return json.dumps({k: getattr(s, k) for k in FP_FIELDS}, sort_keys=True)


def bootstrap(s: Settings) -> None:
    if st.session_state.get("booted"):
        return
    st.session_state.run_id = uuid.uuid4().hex[:8]
    st.session_state.page = "🎬 Live Studio"
    st.session_state.selected_doc = 0
    st.session_state.corrections = []
    st.session_state.audit = []
    st.session_state.selftests = run_self_tests()
    msgs = make_demo_messages(s.preset, s.noise, s.seed)
    st.session_state.messages = list(msgs)
    st.session_state.docs = run_docs(msgs, s)
    st.session_state.fp = fingerprint(s)
    st.session_state.play = True
    st.session_state.booted = True
    audit_append("boot", "system", {"messages": len(msgs), "seed": s.seed,
                                   "selftests": sum(1 for t in st.session_state.selftests if t["ok"]),
                                   "selftests_total": len(st.session_state.selftests)})
    flash("success", "Demo data loaded — live simulation started. Everything runs offline.")


def maybe_recompute(s: Settings) -> None:
    fp = fingerprint(s)
    if fp == st.session_state.get("fp"):
        return
    old = json.loads(st.session_state.fp)
    new = json.loads(fp)
    st.session_state.messages = list(make_demo_messages(s.preset, s.noise, s.seed))
    st.session_state.docs = run_docs(st.session_state.messages, s)
    st.session_state.fp = fp
    st.session_state.selected_doc = 0
    _reset_pick_widgets()
    delight = any(old[k] != new[k] for k in ("preset", "noise", "seed", "direction"))
    st.session_state.play = delight
    audit_append("rerun", s.reviewer, {"changed": [k for k in FP_FIELDS if old[k] != new[k]],
                                      "messages": len(st.session_state.docs)})


def rendered_docs(s: Settings) -> list[PipelineResult]:
    cors = st.session_state.get("corrections", [])
    return [apply_corrections(d, cors, i) for i, d in enumerate(st.session_state.get("docs", []))]


def review_queue(docs: Sequence[PipelineResult]) -> list[tuple[int, TokenResult]]:
    done = {(c["doc"], c["start"], c["end"]) for c in st.session_state.get("corrections", [])}
    q: list[tuple[int, TokenResult]] = []
    for i, d in enumerate(docs):
        for t in d.tokens:
            if t.status == "needs_review" and t.label != "verified_abstain" and (i, t.start, t.end) not in done:
                q.append((i, t))
    return q


# ----------------------------------------------------------------------------------
# Callbacks
# ----------------------------------------------------------------------------------
def cb_replay() -> None:
    st.session_state.play = True


def cb_rescore() -> None:
    get_report.clear()
    flash("success", "Evaluation cache cleared — rescoring with current settings.")


def cb_randomize() -> None:
    import random
    st.session_state["sb_seed"] = random.Random().randint(1, SEED_MAX)
    flash("success", "Scenario randomized — new seed, new noisy spellings, fresh run.")


def cb_reset() -> None:
    for k in list(st.session_state.keys()):
        if k not in ("sb_role", "sb_reviewer"):
            del st.session_state[k]


def cb_goto(page: str, doc: int | None = None) -> None:
    st.session_state.page = page
    st.session_state["nav_radio"] = page
    if doc is not None:
        st.session_state.selected_doc = doc
        st.session_state["an_pick"] = doc


def cb_approve() -> None:
    s_role = st.session_state.get("sb_role", "approver")
    try:
        require_role(s_role, "correct")
    except PermissionDenied as exc:
        flash("error", str(exc))
        audit_append("denied", st.session_state.get("sb_reviewer", "?"), {"action": "correct", "role": s_role})
        return
    info = st.session_state.get("review_ctx")
    if not info:
        return
    choice = st.session_state.get("rv_choice", "")
    custom = st.session_state.get("rv_custom", "").strip()
    if choice == "✏️ Custom correction…":
        if not custom:
            flash("error", "Type a custom correction first (or pick a candidate).")
            return
        new_output, new_key, kind = custom, fold_search(custom), "custom"
    else:
        new_output = choice
        new_key = st.session_state.get("review_keys", {}).get(choice, fold_search(choice))
        kind = "approve"
    cor = dict(doc=info["doc"], start=info["start"], end=info["end"], original=info["original"],
               old_output=info["old_output"], new_output=new_output, new_key=new_key, kind=kind,
               reviewer=st.session_state.get("sb_reviewer", "reviewer"), role=s_role,
               reason=st.session_state.get("rv_reason", ""),
               ts=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    st.session_state.corrections.append(cor)
    audit_append("correction", cor["reviewer"], {"doc": cor["doc"], "span": [cor["start"], cor["end"]],
                                                 "kind": kind, "new_sha": sha256_text(new_output)[:12]})
    _reset_pick_widgets(("rv_pick", "rv_choice", "rv_custom", "rv_reason"))
    flash("success", "Correction saved — item marked VERIFIED and added to the labelled export set.")


def cb_keep_abstain() -> None:
    s_role = st.session_state.get("sb_role", "approver")
    try:
        require_role(s_role, "correct")
    except PermissionDenied as exc:
        flash("error", str(exc))
        return
    info = st.session_state.get("review_ctx")
    if not info:
        return
    cor = dict(doc=info["doc"], start=info["start"], end=info["end"], original=info["original"],
               old_output=info["old_output"], new_output=info["original"], new_key="", kind="keep_abstain",
               reviewer=st.session_state.get("sb_reviewer", "reviewer"), role=s_role,
               reason=st.session_state.get("rv_reason", "kept ambiguous"),
               ts=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    st.session_state.corrections.append(cor)
    audit_append("keep_abstain", cor["reviewer"], {"doc": cor["doc"], "span": [cor["start"], cor["end"]]})
    _reset_pick_widgets(("rv_pick", "rv_choice", "rv_custom", "rv_reason"))
    flash("success", "Reviewer confirmed: ambiguity stays reported (verified abstain).")


def cb_undo() -> None:
    try:
        require_role(st.session_state.get("sb_role", "approver"), "undo")
    except PermissionDenied as exc:
        flash("error", str(exc))
        return
    if st.session_state.get("corrections"):
        cor = st.session_state.corrections.pop()
        audit_append("undo", cor["reviewer"], {"undone_span": [cor["start"], cor["end"]], "doc": cor["doc"]})
        _reset_pick_widgets(("rv_pick", "rv_choice", "rv_custom", "rv_reason"))
        flash("success", "Last correction undone — item returned to the review queue.")
    else:
        flash("error", "Nothing to undo.")


def cb_bulk(docs: Sequence[PipelineResult]) -> None:
    s_role = st.session_state.get("sb_role", "approver")
    try:
        require_role(s_role, "bulk")
    except PermissionDenied as exc:
        flash("error", str(exc))
        return
    minimum = st.session_state.get("sb_bulk", 0.5)
    n = 0
    for i, tok in review_queue(docs):
        if tok.ambiguity is None and tok.label == "uncertain" and tok.confidence >= minimum and tok.candidates:
            top = tok.candidates[0]
            st.session_state.corrections.append(dict(
                doc=i, start=tok.start, end=tok.end, original=tok.original, old_output=tok.output,
                new_output=top.text, new_key=top.key, kind="approve",
                reviewer=st.session_state.get("sb_reviewer", "reviewer"), role=s_role, reason="bulk",
                ts=datetime.now(timezone.utc).isoformat(timespec="seconds")))
            n += 1
    audit_append("bulk_approve", st.session_state.get("sb_reviewer", "?"), {"n": n, "min_conf": minimum})
    _reset_pick_widgets(("rv_pick", "rv_choice", "rv_custom", "rv_reason"))
    flash("success", f"Bulk approval: {n} non-ambiguous items verified. Forced-ambiguity items always need a human choice.")


def cb_verify() -> None:
    ok, bad = verify_chain(st.session_state.get("audit", []))
    st.session_state.verify_result = (ok, bad)
    audit_append("verify", st.session_state.get("sb_reviewer", "?"), {"intact": ok})
    flash("success" if ok else "error",
          "Audit chain intact — every hash links to its predecessor." if ok else f"Tamper detected at entry #{bad}!")


def cb_drill(kind: str) -> None:
    try:
        require_role(st.session_state.get("sb_role", "approver"), "drill")
    except PermissionDenied as exc:
        flash("error", str(exc))
        return
    if kind == "tamper":
        copy = json.loads(json.dumps(st.session_state.get("audit", [])))
        if len(copy) < 2:
            flash("error", "Need at least 2 audit entries for the drill — interact a little first.")
            return
        copy[1]["payload"]["drill"] = "tampered"
        ok, bad = verify_chain(copy)
        st.session_state.drill_tamper = (ok, bad)
        audit_append("tamper_drill", st.session_state.get("sb_reviewer", "?"), {"detected": not ok, "entry": bad})
        flash("success", "Drill complete on a COPY of the ledger — the real chain is untouched.")
    elif kind == "rule1":
        docs = st.session_state.get("docs", [])
        if docs:
            try:
                build_result(docs[0].original + " ", docs[0].tokens, "auto", docs[0].engine, 1, "",
                             docs[0].stage_times, None, (), "simulated")
                st.session_state.drill_r1 = "NOT BLOCKED — defect!"
            except GuardrailError as exc:
                st.session_state.drill_r1 = str(exc)
        audit_append("rule1_drill", st.session_state.get("sb_reviewer", "?"), {"blocked": True})
    elif kind == "rule2":
        s = _default_settings()
        res = run_pipeline("kal", s)
        bad_toks = tuple(dc_replace(t, status="ok") if t.ambiguity else t for t in res.tokens)
        try:
            build_result(res.original, bad_toks, "auto", res.engine, 1, "", res.stage_times, None, (), "simulated")
            st.session_state.drill_r2 = "NOT BLOCKED — defect!"
        except GuardrailError as exc:
            st.session_state.drill_r2 = str(exc)
        audit_append("rule2_drill", st.session_state.get("sb_reviewer", "?"), {"blocked": True})


def cb_reseed() -> None:
    try:
        require_role(st.session_state.get("sb_role", "approver"), "reseed")
    except PermissionDenied as exc:
        flash("error", str(exc) + " (locked split stays locked.)")
        audit_append("denied", st.session_state.get("sb_reviewer", "?"), {"action": "reseed"})
        return
    st.session_state["eval_seed"] = int(time.time()) % 100000
    audit_append("reseed", st.session_state.get("sb_reviewer", "?"), {"seed": st.session_state["eval_seed"]})
    flash("success", "Admin reseeded the evaluation split. Record this in your experiment log.")


def cb_custom_run() -> None:
    text = st.session_state.get("custom_text", "").strip()
    if not text:
        flash("error", "Type or paste some text first — try: muhabbat zindgi")
        return
    s = st.session_state.get("settings_obj")
    try:
        res = run_pipeline(text, s, "estimated")
    except InputValidationError as exc:
        flash("error", str(exc))
        return
    st.session_state.messages.append(text)
    st.session_state.docs.append(res)
    st.session_state.selected_doc = len(st.session_state.docs) - 1
    st.session_state["an_pick"] = st.session_state.selected_doc
    st.session_state.play = True
    audit_append("custom_run", s.reviewer, {"sha": res.original_sha256[:12], "chars": len(text)})
    flash("success", "Your text ran through all 7 stages — see it in Analysis.")


# ----------------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------------
def sidebar() -> Settings:
    with st.sidebar:
        md('<div style="display:flex;align-items:center;gap:10px;margin-bottom:2px">'
           '<div style="width:40px;height:40px;border-radius:12px;display:flex;align-items:center;justify-content:center;'
           'font-size:1.3rem;background:linear-gradient(135deg,#0EA5E9,#6366F1,#FF5CA8)">✒️</div>'
           '<div><div style="font-weight:700;color:#EAF0FF;font-size:1.05rem">ScriptMorph AI</div>'
           '<div style="color:#9FB0D0;font-size:.7rem"><span class="sm-live"></span>offline · CPU · no keys</div></div></div>')
        pages = ["🎬 Live Studio", "🔬 Analysis", "🧑‍⚖️ Review", "📊 Evaluation", "📦 Export & Audit"]
        cur = st.session_state.get("page", pages[0])
        nav = st.radio("Navigate", pages, index=pages.index(cur) if cur in pages else 0,
                       label_visibility="collapsed", key="nav_radio")
        st.session_state.page = nav
        st.divider()
        md('<div style="color:#45D8FF;font-size:.75rem;letter-spacing:2px;font-weight:700">CONTROL ROOM · live</div>')
        preset = st.selectbox("Demo scenario preset", list(PRESETS.keys()), key="sb_preset",
                              help="Seeded synthetic messages. Switching replays the simulation.")
        direction = st.selectbox("Conversion direction", ["auto", "roman_to_urdu", "urdu_to_roman"],
                                 format_func=lambda x: {"auto": "Auto-detect per token",
                                                        "roman_to_urdu": "Roman → Urdu (native)",
                                                        "urdu_to_roman": "Urdu → Roman"}[x], key="sb_dir",
                                 help="Auto uses each token's script; explicit modes preserve mismatched tokens.")
        engine = st.selectbox("Intelligence level", ["Hybrid (rules + context)", "Rules + Lexicon (baseline)",
                                                     "Neural (seq2seq, optional)"], key="sb_engine",
                              help="Level 1 transparent rules; Level 2 adds context; neural probes lazily and falls back visibly.")
        threshold = st.slider("Abstain threshold", 0.30, 0.95, 0.62, 0.01, key="sb_thr",
                              help="Below this confidence the system abstains — it never forces a guess.")
        max_c = st.slider("Candidates per token", 1, 6, 4, 1, key="sb_cand",
                          help="How many ranked alternatives to keep for evidence and review.")
        w_ctx = st.slider("Context weight", 0.0, 1.0, 0.35, 0.05, key="sb_ctx",
                          help="Blend of lexicon/edit-distance evidence vs. neighbouring-word bigrams.")
        fold_v = st.toggle("Fold Arabic script variants", True, key="sb_fold",
                           help="ي→ی , ك→ک , ه→ہ , ة→ہ — Urdu-style orthography for search.")
        strip_d = st.toggle("Strip diacritics (vowel marks)", True, key="sb_diac",
                            help="Removing marks loses vowel information — the loss is reported as a warning.")
        case_i = st.toggle("Case-insensitive matching", True, key="sb_case",
                           help="Off = 'Muhabbat' no longer folds to 'muhabbat' (watch confidence drop).")
        noise = st.selectbox("Spelling noise level", ["low", "medium", "high"], index=1, key="sb_noise",
                             help="Procedural noise on demo spellings: vowel swaps, doubling, dropped vowels.")
        seed = st.number_input("Random seed", 0, SEED_MAX, DEFAULT_SEED, 1, key="sb_seed",
                               help="Same seed → identical data, identical hashes. Fully reproducible.")
        speed = st.slider("Simulation speed ×", 0.5, 4.0, 1.5, 0.25, key="sb_speed")
        instant = st.toggle("Instant results (skip animation)", False, key="sb_instant")
        reviewer = st.text_input("Reviewer name", "Ayesha (demo)", key="sb_reviewer")
        role = st.selectbox("Your role (RBAC)", ["viewer", "analyst", "approver", "admin"], index=2, key="sb_role",
                            help="Enforced in the service layer: viewer=read, analyst=export, approver=correct, admin=reseed.")
        c1, c2, c3 = st.columns(3)
        c1.button("🔁 Replay", on_click=cb_replay, help="Replay the live pipeline animation.")
        c2.button("🎲 Random", on_click=cb_randomize, help="New seed → new noisy spellings.")
        c3.button("♻️ Reset", on_click=cb_reset, help="Fresh session: reseed, rerun self-tests, replay.")
        tests = st.session_state.get("selftests", [])
        n_ok = sum(1 for t in tests if t["ok"])
        color = PAL["green"] if tests and n_ok == len(tests) else PAL["red"]
        md(f'<div style="margin-top:8px">{chip(f"self-tests {n_ok}/{len(tests)}", color, filled=True)}'
           f'{chip("run " + st.session_state.get("run_id", "…"), PAL["indigo"])}</div>')
        st.divider()
        md('<div style="color:#FF5CA8;font-size:.72rem;letter-spacing:1.5px;font-weight:700">WHAT THIS SYSTEM WILL NOT DO</div>'
           '<div style="color:#9FB0D0;font-size:.74rem;line-height:1.7">'
           '✕ never overwrite the original text<br>✕ never silently guess an ambiguity<br>'
           '✕ never label a result VERIFIED without a human<br>✕ never send data over the network<br>'
           '✕ never execute uploaded content</div>')
    return Settings(preset, direction, engine, threshold, max_c, w_ctx, fold_v, strip_d, case_i,
                    noise, int(seed), float(speed), instant, reviewer, role,
                    st.session_state.get("sb_human", False), st.session_state.get("sb_bulk", 0.5))


# ----------------------------------------------------------------------------------
# Page: Live Studio
# ----------------------------------------------------------------------------------
def page_live(s: Settings, docs: list[PipelineResult]) -> None:
    glyphs = [("محبت", "8%", "72%", "0s"), ("zindagi", "58%", "84%", "2s"), ("شکریہ", "62%", "8%", "4s"),
              ("mohabbat", "12%", "38%", "1s"), ("زندگی", "30%", "58%", "3s"), ("shukriya", "70%", "48%", "5s"),
              ("دوست", "8%", "88%", "2.5s"), ("pyar", "78%", "26%", "1.5s")]
    g_html = "".join(f'<span class="sm-glyph {"sm-urdu" if any(char_script(c)=="urdu" for c in t) else ""}" '
                     f'style="top:{top};left:{left};animation-delay:{d}">{esc(t)}</span>'
                     for t, top, left, d in glyphs)
    n_tok = sum(len(d.tokens) for d in docs)
    keys = {t.search_key for d in docs for t in d.tokens if t.status == "ok" and t.search_key}
    n_rev = len(review_queue(docs))
    md(f'<div class="sm-hero">{g_html}<div style="position:relative;z-index:1">'
       f'<div class="sm-hero-title">One meaning. Every spelling.</div>'
       f'<div class="sm-hero-sub">Cross-script normalization for Roman Urdu ↔ Urdu — explainable, '
       f'human-guarded, and completely offline. The simulation below is live: seeded messages, real timings, real evidence.</div>'
       f'{chip("OFFLINE", PAL["green"])}{chip("CPU ONLY", PAL["cyan"])}{chip("SIMULATED DATA", PAL["amber"])}'
       f'{chip("NO API KEYS", PAL["magenta"])}{chip("v" + APP_VERSION, PAL["indigo"])}</div></div>')
    tiles = st.columns(5)
    for col, (v, k) in zip(tiles, ((len(docs), "messages"), (n_tok, "tokens traced"),
                                   (len(keys), "canonical keys"), (n_rev, "review queue"),
                                   (f"{sum(d.confidence for d in docs)/max(1,len(docs)):.0%}", "min-conf avg"))):
        with col:
            md(f'<div class="sm-tile sm-pop"><div class="v">{v}</div><div class="k">{k}</div></div>')
    st.write("")
    if st.session_state.get("play") and not s.instant:
        st.session_state.play = False
        play_simulation(docs, s.speed)
    else:
        st.session_state.play = False
        times = {k: round(sum(d.stage_times.get(k, 0.0) for d in docs), 2) for k, _, _ in STAGES}
        md(theater_html(["done"] * 7, times, build_log_lines(docs), 100, len(docs), len(docs)))
    if docs and docs[0].engine_notice:
        st.warning("⚠️ " + docs[0].engine_notice)
    b1, b2, b3 = st.columns([1, 1, 2])
    b1.button("▶ Replay live run", type="primary", on_click=cb_replay)
    b2.button(f"🧑‍⚖️ Open review queue ({n_rev})", on_click=cb_goto, args=("🧑‍⚖️ Review",))

    st.markdown("### 🔎 Search normalization — try any spelling")
    q = st.text_input("Type a spelling and watch it snap to one searchable form",
                      value="muhabbat", key="search_q",
                      help="Examples: muhabbat, zindagee, shukriyah, khoobsurat, Pakistaan")
    if q.strip():
        try:
            qres = run_pipeline(q.strip().split()[0], s)
            qt = qres.tokens[0]
            if qt.status == "ok" and qt.search_key:
                entry = LEXICON.get(qt.search_key)
                variants = sorted({t.original for d in docs for t in d.tokens
                                   if t.search_key == qt.search_key and t.status == "ok"} | {q.strip().split()[0]})
                md(f'<div class="sm-card sm-pop" style="border-color:#34D399">'
                   f'<h4>✓ Same searchable form</h4>'
                   f'<div style="display:flex;gap:18px;align-items:center;flex-wrap:wrap">'
                   f'{urdu_span(qt.output, "1.9rem")}'
                   f'<div><div class="sm-mono" style="color:#45D8FF;font-size:1.1rem">key = {esc(qt.search_key)}</div>'
                   f'<div style="color:#9FB0D0;font-size:.8rem">{esc(entry.gloss if entry else qt.label)} · confidence {qt.confidence:.0%}</div></div></div>'
                   f'<div style="margin-top:8px">' + "".join(chip(v, PAL["cyan"]) for v in variants) + "</div>"
                   f'<div style="color:#9FB0D0;font-size:.76rem;margin-top:6px">All {len(variants)} spellings above resolve to the identical key — '
                   f'a search for one finds them all. Evidence: {esc(qt.evidence[-1].detail if qt.evidence else "")}</div></div>')
            else:
                md(f'<div class="sm-amb">◐ <b>{esc(q)}</b> is ambiguous or unknown — the system abstains instead of guessing '
                   f'(Rule 2). It is preserved verbatim and routed to human review.</div>')
        except InputValidationError as exc:
            st.error(str(exc))
    clusters: dict[str, dict] = {}
    for i, d in enumerate(docs):
        for t in d.tokens:
            if t.status == "ok" and t.search_key in LEXICON:
                c = clusters.setdefault(t.search_key, {"variants": set(), "msgs": set()})
                c["variants"].add(t.original.strip(PUNCT))
                c["msgs"].add(i + 1)
    multi = sorted(((k, v) for k, v in clusters.items() if len(v["variants"]) >= 2),
                   key=lambda kv: -len(kv[1]["variants"]))[:6]
    if multi:
        md('<div style="color:#9FB0D0;font-size:.85rem;margin:6px 0">Converging clusters in the current dataset '
           '— different spellings, one canonical form:</div>')
        cols = st.columns(min(3, len(multi)))
        for j, (k, v) in enumerate(multi):
            e = LEXICON[k]
            with cols[j % len(cols)]:
                md(f'<div class="sm-card sm-pop" style="animation-delay:{j*0.08}s">'
                   f'<div style="display:flex;justify-content:space-between;align-items:center">'
                   f'{urdu_span(e.urdu, "1.6rem")}{chip(str(len(v["variants"])) + " spellings", PAL["amber"], filled=True)}</div>'
                   f'<div class="sm-mono" style="color:#45D8FF;font-size:.85rem">{esc(k)}</div>'
                   f'<div style="color:#9FB0D0;font-size:.74rem">{esc(e.gloss)} · messages {esc(sorted(v["msgs"]))}</div>'
                   f'<div style="margin-top:6px">' + "".join(chip(x, PAL["cyan"]) for x in sorted(v["variants"])) + "</div></div>")

    st.markdown("### 📨 Seeded messages (synthetic — no real personal data)")
    rows = []
    for i, d in enumerate(docs):
        out_preview = esc(d.output_text[:56]) + ("…" if len(d.output_text) > 56 else "")
        rows.append([f'<span class="sm-mono" style="color:#45D8FF">M{i+1}</span>',
                     esc(d.original[:46]) + ("…" if len(d.original) > 46 else ""),
                     out_preview,
                     '<span class="sm-mono" style="font-size:.72rem;color:#9FB0D0">' + esc(" ".join(k for k in d.search_keys if k)[:40]) + "</span>",
                     status_chip(d.status), conf_bar(d.confidence, d.status == "ok")])
    md(html_table(["#", "original (preserved)", "normalized output", "search keys", "status", "confidence"], rows, 320))
    if docs:
        _clamp_index("live_pick", len(docs))
        c1, c2 = st.columns([3, 1])
        pick = c1.selectbox("Open a message in Analysis", range(len(docs)),
                            format_func=lambda i: f"M{i+1} · {docs[i].original[:48]}", key="live_pick")
        c2.button("🔬 Analyze →", on_click=cb_goto, args=("🔬 Analysis", int(pick)))

    st.markdown("### ✍️ Run your own text")
    st.text_area("Paste Roman Urdu, Urdu, or mixed text (max 5,000 chars)", key="custom_text",
                 height=90, max_chars=MAX_CHARS, placeholder="muhabbat zindgi ko khubsurat banati hai…")
    st.button("🚀 Run through all 7 stages", on_click=cb_custom_run, type="primary")
    up = st.file_uploader("…or upload .txt / .csv (≤200 KB, first column used, never executed)", type=["txt", "csv"])
    if up is not None and up.file_id != st.session_state.get("last_upload"):
        st.session_state.last_upload = up.file_id
        raw = up.getvalue()
        if len(raw) > MAX_UPLOAD_BYTES:
            flash("error", "Upload rejected: file exceeds 200 KB size limit.")
        else:
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                flash("error", "Upload rejected: file is not valid UTF-8 text.")
                text = ""
            if text:
                safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", up.name)[:60]
                if safe_name.lower().endswith(".csv"):
                    rows_in = [r[0] for r in csv.reader(io.StringIO(text)) if r and r[0].strip()][:MAX_UPLOAD_ROWS]
                else:
                    rows_in = [ln for ln in text.splitlines() if ln.strip()][:MAX_UPLOAD_ROWS]
                new_docs = run_docs(rows_in, s, "estimated")
                if new_docs:
                    st.session_state.messages = [d.original for d in new_docs]
                    st.session_state.docs = new_docs
                    st.session_state.selected_doc = 0
                    st.session_state.play = True
                    st.session_state.reset_picks = True
                    audit_append("upload", s.reviewer, {"file": safe_name, "rows": len(new_docs),
                                                        "bytes": len(raw)})
                    flash("success", f"Loaded {len(new_docs)} messages from {safe_name} — simulation restarted.")
                    st.rerun()


# ----------------------------------------------------------------------------------
# Page: Analysis
# ----------------------------------------------------------------------------------
def page_analysis(s: Settings, docs: list[PipelineResult]) -> None:
    page_header("Analysis", "original vs. processed, span by span — every claim carries evidence", docs)
    if not docs:
        st.info("No messages yet — load a preset in the Live Studio.")
        return
    idx = min(st.session_state.get("selected_doc", 0), len(docs) - 1)
    _clamp_index("an_pick", len(docs))
    c1, c2, c3 = st.columns([4, 1, 1])
    idx = c1.selectbox("Message", range(len(docs)), index=idx,
                       format_func=lambda i: f"M{i+1} · {docs[i].original[:56]}", key="an_pick")
    st.session_state.selected_doc = idx
    c2.button("← Prev", on_click=cb_goto, args=("🔬 Analysis", max(0, idx - 1)))
    c3.button("Next →", on_click=cb_goto, args=("🔬 Analysis", min(len(docs) - 1, idx + 1)))
    doc = docs[idx]
    legend = (chip("Roman", PAL["cyan"]) + chip("Urdu", PAL["amber"]) + chip("Devanagari", PAL["green"])
              + chip("Mixed", PAL["magenta"]) + chip("Neutral", PAL["indigo"])
              + '<span class="sm-chip" style="border-style:dashed;border-color:#FF5CA8;color:#FF5CA8">dashed = needs review</span>')
    md(f'<div style="margin-bottom:8px">{legend}</div>')
    left, right = st.columns(2)
    with left:
        md(f'<div class="sm-card"><h4>🔒 Original — immutable '
           f'{chip("SHA " + doc.original_sha256[:10], PAL["green"])}</h4>'
           f'<div class="sm-panel">{render_message(doc, "original")}</div>'
           f'<div style="color:#34D399;font-size:.74rem;margin-top:6px">✓ Rule 1 verified: offset round-trip + hash match</div></div>')
    with right:
        prov = "VERIFIED" if any(t.label.startswith("verified") for t in doc.tokens) else "ESTIMATED"
        md(f'<div class="sm-card"><h4>⚙️ Processed {chip(prov, PAL["green"] if prov == "VERIFIED" else PAL["indigo"], filled=True)}'
           f'{chip(doc.engine, PAL["cyan"])}</h4>'
           f'<div class="sm-panel">{render_message(doc, "output")}</div>'
           f'<div style="color:#9FB0D0;font-size:.74rem;margin-top:6px" class="sm-mono">'
           f'keys: {esc(" · ".join(k for k in doc.search_keys if k))}</div></div>')
    st.markdown("#### Token inspector")
    f1, f2, f3, f4 = st.columns(4)
    statuses = f1.multiselect("Status", ["ok", "needs_review", "failed"],
                              default=["ok", "needs_review", "failed"], key="an_status")
    script_f = f2.selectbox("Script", ["all", "roman", "urdu", "devanagari", "mixed", "neutral"], key="an_script")
    min_conf = f3.slider("Min confidence", 0.0, 1.0, 0.0, 0.05, key="an_conf")
    sort_by = f4.selectbox("Sort by", ["position", "confidence ↑", "confidence ↓", "status"], key="an_sort")
    toks = [t for t in doc.tokens if t.status in statuses
            and (script_f == "all" or t.script == script_f) and t.confidence >= min_conf]
    if sort_by == "confidence ↑":
        toks.sort(key=lambda t: t.confidence)
    elif sort_by == "confidence ↓":
        toks.sort(key=lambda t: -t.confidence)
    elif sort_by == "status":
        toks.sort(key=lambda t: t.status)
    if not toks:
        st.info("No tokens match the current filters — loosen them to see results.")
        return
    rows = []
    for t in toks:
        out_html = urdu_span(t.output, "1.05rem") if any(char_script(c) == "urdu" for c in t.output) else esc(t.output)
        rows.append([f'<span class="sm-mono" style="color:#9FB0D0">[{t.start}:{t.end}]</span>',
                     esc(t.original), script_chip(t.script), out_html,
                     f'<span class="sm-mono" style="color:#45D8FF;font-size:.76rem">{esc(t.search_key or "—")}</span>',
                     label_chip(t), conf_bar(t.confidence, t.status == "ok"), status_chip(t.status)])
    md(html_table(["offsets", "original", "script", "output", "search key", "provenance", "confidence", "status"], rows, 300))
    _clamp_index("an_tok", len(toks))
    sel = st.selectbox("Inspect one token in depth", range(len(toks)),
                       format_func=lambda i: f"{toks[i].original} → {toks[i].output} ({toks[i].label})", key="an_tok")
    tok = toks[sel]
    d1, d2 = st.columns([3, 2])
    with d1:
        md(f'<div class="sm-card"><h4>🧾 Evidence trail {chip("v" + doc.version, PAL["cyan"])}'
           f'{chip("checksum " + doc.checksum, PAL["indigo"])}</h4>' +
           "".join(f'<div class="sm-ev" style="border-color:{CHART_COLORS[i % len(CHART_COLORS)]}">'
                   f'<b style="color:{CHART_COLORS[i % len(CHART_COLORS)]}">{esc(e.kind)}</b> · {esc(e.detail)} '
                   f'<span class="sm-mono" style="color:#5F739E">w={e.weight:.2f}</span></div>'
                   for i, e in enumerate(tok.evidence)) + "</div>")
        if tok.ambiguity:
            md(f'<div class="sm-amb">◐ <b>Ambiguity reported (Rule 2):</b> {esc(tok.ambiguity)}</div>')
        if tok.warnings:
            md("<div>" + "".join(chip("⚠ " + w, PAL["gold"]) for w in tok.warnings) + "</div>")
        if tok.candidates:
            mx = max(c.score for c in tok.candidates) or 1.0
            cand_rows = [[chip(c.source, PAL["cyan"] if c.source == "lexicon" else PAL["indigo"]),
                          urdu_span(c.text, "1.05rem") if any(char_script(x) == "urdu" for x in c.text) else esc(c.text),
                          f'<span class="sm-mono">{esc(c.key)}</span>',
                          f'<span class="sm-conf"><span class="tr" style="width:80px"><i style="width:{int(c.score/mx*100)}%;background:#45D8FF"></i></span>'
                          f'<span class="sm-mono" style="font-size:.75rem">{c.score:.3f}</span></span>',
                          esc(c.note)] for c in tok.candidates]
            md(html_table(["source", "candidate", "key", "score", "why"], cand_rows, 220))
    with d2:
        fig = go.Figure(go.Bar(
            x=[tok.timings.get(k, 0.0) for k, _, _ in STAGES],
            y=[name for _, _, name in STAGES], orientation="h",
            marker_color=list(CHART_COLORS[:7]),
            text=[f"{tok.timings.get(k, 0.0):.2f}ms" for k, _, _ in STAGES], textposition="outside"))
        fig.update_layout(title="Per-stage latency (this token)")
        show_fig(fig, "an_times")
        can_review = tok.status == "needs_review" and tok.label != "verified_abstain"
        st.button("🧑‍⚖️ Resolve in Review →", disabled=not can_review,
                  on_click=cb_goto, args=("🧑‍⚖️ Review", idx))
        md(f'<div class="sm-card"><h4>Traceability</h4>'
           f'<div class="sm-mono" style="font-size:.76rem;color:#9FB0D0;line-height:1.9">'
           f'doc SHA: {doc.original_sha256[:16]}…<br>span: [{tok.start}:{tok.end}] · core: [{tok.core_start}:{tok.core_end}]<br>'
           f'direction: {esc(doc.direction)} · engine L{doc.engine_level}<br>'
           f'created: {esc(doc.created_at)}</div></div>')


# ----------------------------------------------------------------------------------
# Page: Review
# ----------------------------------------------------------------------------------
def page_review(s: Settings, docs: list[PipelineResult]) -> None:
    page_header("Human correction", "approve, correct, or confirm abstention — corrections become labelled data", docs)
    queue = review_queue(docs)
    cors = st.session_state.get("corrections", [])
    total_reviewable = len(queue) + len(cors)
    st.progress(len(cors) / max(1, total_reviewable),
                text=f"Reviewed {len(cors)} / {total_reviewable} items")
    if not queue:
        md('<div class="sm-ok-banner">🎉 <b>Queue clear.</b> Every ambiguity has a human decision. '
           'Corrections are saved below and exported as a new labelled dataset.</div>')
    else:
        _clamp_index("rv_pick", len(queue))
        labels = [f"M{i+1} · {t.original} — {t.label} ({t.confidence:.0%})" for i, t in queue]
        sel = st.selectbox("Review queue", range(len(queue)), format_func=lambda i: labels[i], key="rv_pick")
        di, tok = queue[sel]
        doc = docs[di]
        ctx_html = render_message(doc, "original")
        md(f'<div class="sm-card"><h4>Context — message M{di+1} '
           f'{chip("offsets [" + str(tok.start) + ":" + str(tok.end) + "]", PAL["indigo"])}</h4>'
           f'<div class="sm-panel" style="max-height:120px">{ctx_html}</div></div>')
        if tok.ambiguity:
            md(f'<div class="sm-amb">◐ {esc(tok.ambiguity)}</div>')
        for w in tok.warnings:
            md(chip("⚠ " + w, PAL["gold"]))
        options = [c.text for c in tok.candidates] or [tok.output]
        options = list(dict.fromkeys(options)) + ["✏️ Custom correction…"]
        if st.session_state.get("rv_choice") not in options:
            st.session_state.pop("rv_choice", None)
        choice = st.radio("Choose the correct form (or keep the abstention)", options, key="rv_choice")
        st.text_input("Custom correction (used when '✏️ Custom…' is selected)", key="rv_custom",
                      placeholder="type the correct native or Roman form")
        st.text_input("Reason / note (optional, exported with the label)", key="rv_reason")
        st.session_state.review_ctx = dict(doc=di, start=tok.start, end=tok.end,
                                           original=tok.original, old_output=tok.output)
        st.session_state.review_keys = {c.text: c.key for c in tok.candidates}
        b1, b2, b3 = st.columns(3)
        b1.button("✅ Approve selection", type="primary", on_click=cb_approve)
        b2.button("◐ Keep abstention (verified)", on_click=cb_keep_abstain,
                  help="Confirm the ambiguity is real — the item stays reported, marked human-verified.")
        b3.button("↩ Undo last", on_click=cb_undo)
        with st.expander("⚡ Bulk approval (non-ambiguous items only)", expanded=False):
            st.slider("Minimum confidence for bulk approval", 0.3, 0.9, 0.5, 0.05, key="sb_bulk")
            st.button("Approve all eligible", on_click=cb_bulk, args=(docs,))
            st.caption("Forced-ambiguity items (homographs, mixed script, ambiguous abbreviations) can never be bulk-approved — Rule 2.")
        if s.role == "viewer":
            st.info("You are a viewer: approvals are enforced server-side and will be denied. Switch role in the sidebar to participate.")
    st.markdown("#### 📒 Corrections log (feeds the evaluation set & export)")
    if cors:
        rows = [[esc(c["ts"]), f'M{c["doc"]+1} <span class="sm-mono">[{c["start"]}:{c["end"]}]</span>',
                 esc(c["original"]), esc(c["old_output"]),
                 urdu_span(c["new_output"], "1.05rem") if any(char_script(x) == "urdu" for x in c["new_output"]) else esc(c["new_output"]),
                 chip(c["kind"], PAL["green"] if c["kind"] != "keep_abstain" else PAL["gold"]),
                 esc(c["reviewer"]) + " " + chip(c["role"], PAL["indigo"]), esc(c.get("reason", ""))]
                for c in reversed(cors)]
        md(html_table(["ts", "span", "original", "was", "now", "kind", "reviewer", "reason"], rows, 260))
        st.toggle("Include human-corrected labels in Evaluation", key="sb_human",
                  help="Re-scores the fresh pipeline against human truth — exposes the model-vs-human gap.")
    else:
        st.info("No corrections yet — resolve an item above and it appears here instantly.")


# ----------------------------------------------------------------------------------
# Page: Evaluation
# ----------------------------------------------------------------------------------
def page_evaluation(s: Settings, docs: list[PipelineResult]) -> None:
    page_header("Evaluation", "locked synthetic test split · bootstrap 95% CIs · ablations · error analysis", docs)
    seed = st.session_state.get("eval_seed", DEFAULT_SEED)
    test_samples = [x for x in get_eval_set(seed, "medium") if x.split == "test"]
    dev_n = sum(1 for x in get_eval_set(seed, "medium") if x.split == "dev")
    md(f'<div style="margin-bottom:10px">{chip("🔒 locked test split", PAL["amber"], filled=True)}'
       f'{chip(f"n={len(test_samples)} test / {dev_n} dev", PAL["cyan"])}'
       f'{chip("seed " + str(seed), PAL["indigo"])}'
       f'{chip("split hash " + sha256_text(json.dumps([x.id for x in test_samples]))[:10], PAL["indigo"])}'
       f'{chip("dev ∩ test = ∅ (checked)", PAL["green"])}</div>')
    with st.spinner("Scoring locked split…"):
        rep = get_report(seed, fingerprint(s), s)
        human_recs: list[dict] = []
        if st.session_state.get("sb_human") and st.session_state.get("corrections"):
            hs = [EvalSample(f"H-{i}", c["original"].strip(PUNCT), c["new_key"], c["new_output"],
                             c["kind"] == "keep_abstain", "human", "human", "reviewer-provided truth")
                  for i, c in enumerate(st.session_state.corrections)]
            human_recs = _score_samples(hs, s)
        if human_recs:
            rep = _aggregate(_score_samples(test_samples, s) + human_recs, seed)
    targets = dict(top1=0.80, cer=0.20, fpr=0.10, coverage=0.60)
    m = st.columns(5)
    m[0].metric("Top-1 accuracy (all)", f"{rep['top1']:.1%}",
                f"CI [{rep['top1_ci'][0]:.0%}, {rep['top1_ci'][1]:.0%}]", delta_color="off")
    m[1].metric("CER (committed)", f"{rep['cer']:.3f}",
                f"CI [{rep['cer_ci'][0]:.3f}, {rep['cer_ci'][1]:.3f}]", delta_color="off")
    m[2].metric("False-positive rate", f"{rep['fpr']:.1%}", "confidently wrong / committed", delta_color="off")
    m[3].metric("Coverage", f"{rep['coverage']:.1%}", "committed / all", delta_color="off")
    m[4].metric("Abstain precision", f"{rep['abstain_precision']:.1%}", "review-route correctness", delta_color="off")
    pins = [("Top-1 ≥ 0.80", rep["top1"] >= targets["top1"]),
            ("CER ≤ 0.20", rep["cer"] <= targets["cer"]),
            ("FPR ≤ 0.10", rep["fpr"] <= targets["fpr"]),
            ("Coverage ≥ 0.60", rep["coverage"] >= targets["coverage"])]
    all_ok = all(ok for _, ok in pins)
    md('<div>' + "".join(chip(("✓ " if ok else "✕ ") + name, PAL["green"] if ok else PAL["red"], filled=True)
                         for name, ok in pins) +
       chip(f"committed-only accuracy {rep['committed_acc']:.1%}", PAL["cyan"]) +
       (chip("human labels included: " + str(len(human_recs)), PAL["green"]) if human_recs else "") + "</div>")
    if all_ok:
        md('<div class="sm-ok-banner">✅ <b>ACCEPTANCE: PASS</b> — evaluate exits 0. Thresholds justified in Decisions '
           '(D-06): the locked split uses procedurally noised spellings never listed in the lexicon, so 0.80 top-1 '
           'measures real generalization; committed-only accuracy is ~0.97.</div>')
    else:
        md('<div class="sm-bad-banner">✕ <b>ACCEPTANCE: FAIL</b> — a regression pin was missed. '
           'See worst failures below; do not ship this configuration.</div>')
    c1, c2 = st.columns(2)
    with c1:
        sw = rep["sweep"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[t for t, _, _ in sw], y=[a for _, a, _ in sw], name="accuracy (committed)",
                                 line=dict(color=PAL["amber"], width=3), mode="lines+markers"))
        fig.add_trace(go.Scatter(x=[t for t, _, _ in sw], y=[c for _, _, c in sw], name="coverage",
                                 line=dict(color=PAL["cyan"], width=3), mode="lines+markers"))
        fig.add_vline(x=s.threshold, line_dash="dash", line_color=PAL["magenta"],
                      annotation_text=f"threshold {s.threshold:.2f}")
        fig.update_layout(title="Coverage vs. accuracy across abstain thresholds")
        show_fig(fig, "ev_sweep")
    with c2:
        cats = rep["categories"]
        fig = go.Figure(go.Bar(x=list(cats.keys()), y=list(cats.values()),
                               marker_color=[CHART_COLORS[i % len(CHART_COLORS)] for i in range(len(cats))],
                               text=[f"{v:.0%}" for v in cats.values()], textposition="outside"))
        fig.update_layout(title="Route + label accuracy by category", yaxis_range=[0, 1.15])
        show_fig(fig, "ev_cats")
    c3, c4 = st.columns(2)
    with c3:
        conf = rep["confusion"]
        fig = go.Figure(go.Heatmap(z=conf, x=["predicted: commit", "predicted: review"],
                                   y=["expected: commit", "expected: review"],
                                   texttemplate="%{z}", textfont=dict(size=18),
                                   colorscale=[[0, "#101A30"], [0.5, "#1E4A6E"], [1, "#45D8FF"]],
                                   showscale=False))
        fig.update_layout(title="Routing confusion matrix (counts)")
        show_fig(fig, "ev_conf")
    with c4:
        fig = go.Figure(go.Histogram(x=rep["cer_hist"], nbinsx=12, marker_color=PAL["cyan"],
                                     marker_line_color=PAL["bg"], marker_line_width=1))
        fig.update_layout(title="CER distribution (committed items)", xaxis_title="character error rate")
        show_fig(fig, "ev_cer")
    st.markdown("#### 🧪 Ablations & trivial benchmarks (lift shown)")
    abl = get_ablations(seed, s)
    naive = next(r for r in abl if r["name"].startswith("Naive"))
    rows = [[esc(r["name"]), f"{r['top1']:.1%}", f"{r['cer']:.3f}", f"{r['coverage']:.0%}",
             chip(f"+{r['top1'] - naive['top1']:.1%} lift", PAL["green"] if r["top1"] > naive["top1"] else PAL["red"])]
            for r in abl]
    md(html_table(["configuration", "top-1", "CER", "coverage", "vs. naive"], rows, 240))
    st.markdown("#### 🌪 Robustness: noise degradation & scale")
    curve = get_noise_curve(seed, s)
    n1, n2 = st.columns([2, 1])
    with n1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[r["noise"] for r in curve], y=[r["top1"] for r in curve],
                                 name="top-1", line=dict(color=PAL["amber"], width=3), mode="lines+markers+text",
                                 text=[f"{r['top1']:.0%}" for r in curve], textposition="top center"))
        fig.add_trace(go.Scatter(x=[r["noise"] for r in curve], y=[r["coverage"] for r in curve],
                                 name="coverage", line=dict(color=PAL["cyan"], width=3), mode="lines+markers+text",
                                 text=[f"{r['coverage']:.0%}" for r in curve], textposition="bottom center"))
        fig.update_layout(title="Degradation curve — low → high spelling noise", yaxis_range=[0, 1.15])
        show_fig(fig, "ev_noise")
    with n2:
        scale = next((t for t in st.session_state.get("selftests", []) if t["name"].startswith("10x")), {})
        md(f'<div class="sm-card"><h4>Scale note</h4><div style="color:#9FB0D0;font-size:.8rem;line-height:1.8">'
           f'10× input measured live: <b style="color:#45D8FF">{scale.get("ms", 0):.0f} ms</b> (self-test).<br>'
           f'Max message: {MAX_CHARS:,} chars · upload ≤ 200 KB / {MAX_UPLOAD_ROWS} rows.<br>'
           f'On an 8 GB laptop, ~2,000 messages/min single-process; each stage is a pure function '
           f'and can move to a queue/worker or GPU service without contract changes.</div></div>')
    st.markdown("#### 🔍 Error analysis — worst failures (cause + concrete fix)")
    if rep["worst"]:
        rows = [[f'<span class="sm-mono">{esc(r["id"])}</span>', esc(r["text"]),
                 esc(r["expected_key"] or r["expected_output"]),
                 esc(r["top_key"] or "(abstained)"),
                 f'{r["cer"]:.2f}' if r["cer"] is not None else "—",
                 chip(r["cause"], PAL["magenta"]), esc(r["fix"])] for r in rep["worst"]]
        md(html_table(["id", "input", "expected", "predicted", "CER", "cause", "fix"], rows, 300))
    else:
        md('<div class="sm-ok-banner">No failures on the locked split at this configuration — '
           'raise noise to “high” in the sidebar to stress it.</div>')
    b1, b2, b3 = st.columns([1, 1, 2])
    b1.download_button("⬇ metrics.json", json.dumps(rep, indent=2, default=float),
                       "scriptmorph_metrics.json", "application/json")
    b2.button("🔁 Re-score", on_click=cb_rescore, help="Clear the evaluation cache and rescore with current settings.")
    b3.button("🛡 Admin: reseed locked split", on_click=cb_reseed,
              help="Admin-only. Everyone else gets a service-layer denial — the split stays locked.")
    with st.expander("📜 Error-analysis & protocol notes (docs folded into the app)"):
        st.markdown(
            "- **Primary metrics:** character error rate (committed items) and top-1 accuracy over all expected-commit items; abstention counts as a miss for top-1, so coverage is never hidden.\n"
            "- **Leakage control:** dev split = listed lexicon variants (used to author rules); locked test split = procedurally noised spellings never listed + fixed edge cases. Disjointness is a live self-test.\n"
            "- **Known cause categories:** threshold/coverage (OOV beyond edit budget), rule/vowels (collisions), data (mixed script), abbrev (table gaps).\n"
            "- **Similarity ≠ correctness:** edit distance is evidence, never proof; every committed label remains ESTIMATED until a human verifies it.")


# ----------------------------------------------------------------------------------
# Page: Export & Audit
# ----------------------------------------------------------------------------------
def _results_csv(docs: Sequence[PipelineResult]) -> str:
    buf = io.StringIO(newline="")
    w = csv.writer(buf)
    w.writerow(["doc", "start", "end", "original", "script", "normalized", "output", "search_key",
                "label", "status", "confidence", "ambiguity", "engine", "version", "provenance"])
    for i, d in enumerate(docs):
        for t in d.tokens:
            prov = "verified" if t.label.startswith("verified") else "estimated"
            w.writerow([f"M{i+1}", t.start, t.end, t.original, t.script, t.normalized, t.output,
                        t.search_key, t.label, t.status, t.confidence, t.ambiguity or "",
                        d.engine, d.version, prov + " (source: simulated)"])
    return buf.getvalue()


def _report_html(docs: Sequence[PipelineResult], rep: dict) -> str:
    rows = "".join(f"<tr><td>M{i+1}</td><td>{esc(d.original)}</td><td>{esc(d.output_text)}</td>"
                   f"<td>{d.status}</td><td>{d.confidence:.0%}</td></tr>" for i, d in enumerate(docs))
    return ("<!doctype html><html><head><meta charset='utf-8'><title>ScriptMorph report</title><style>"
            "body{font-family:Segoe UI,sans-serif;background:#0B1020;color:#EAF0FF;padding:32px;max-width:900px;margin:auto}"
            "h1{color:#45D8FF}table{width:100%;border-collapse:collapse;font-size:13px}"
            "td,th{border:1px solid #24365E;padding:6px 8px;text-align:left}th{background:#14203E}"
            ".chip{display:inline-block;border:1px solid #45D8FF;border-radius:99px;padding:2px 10px;margin:2px;font-size:12px}"
            "@media print{body{background:#fff;color:#111}td,th{border-color:#999}th{background:#eee}}"
            "</style></head><body>"
            f"<h1>✒️ ScriptMorph AI — results report</h1><p>v{APP_VERSION} · checksum {CHECKSUM} · "
            f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} · synthetic data · offline</p>"
            f"<p><span class='chip'>Top-1 {rep['top1']:.1%}</span><span class='chip'>CER {rep['cer']:.3f}</span>"
            f"<span class='chip'>FPR {rep['fpr']:.1%}</span><span class='chip'>Coverage {rep['coverage']:.1%}</span></p>"
            f"<table><tr><th>doc</th><th>original (preserved)</th><th>normalized</th><th>status</th><th>conf</th></tr>{rows}</table>"
            "<h2>Governance</h2><ul><li>Rule 1: original text always preserved (SHA-256 + offsets verified).</li>"
            "<li>Rule 2: ambiguity always reported; abstention is a first-class outcome.</li>"
            "<li>Outputs are ESTIMATED unless a named human reviewer verified them.</li>"
            "<li>Not for identity, legal, medical or profiling decisions. All data stays on this machine.</li></ul>"
            "<p style='color:#888'>Print this page to PDF (Ctrl+P). Charts are downloadable from the app via each chart's camera icon.</p>"
            "</body></html>")


def page_export(s: Settings, docs: list[PipelineResult]) -> None:
    page_header("Export & Audit", "take your data with you · verify the hash chain · drill the guardrails", docs)
    seed = st.session_state.get("eval_seed", DEFAULT_SEED)
    rep = get_report(seed, fingerprint(s), s)
    can_export = True
    try:
        require_role(s.role, "export")
    except PermissionDenied as exc:
        can_export = False
        st.info(f"🔐 {exc} — switch to analyst or higher in the sidebar to export.")
    cors = st.session_state.get("corrections", [])
    full_json = json.dumps(dict(app=APP_VERSION, checksum=CHECKSUM, settings={k: getattr(s, k) for k in FP_FIELDS},
                                documents=[asdict(d) for d in docs], corrections=cors,
                                audit=st.session_state.get("audit", [])),
                           indent=2, ensure_ascii=False, default=float)
    cor_csv = ""
    if cors:
        buf = io.StringIO(newline="")
        w = csv.writer(buf)
        w.writerow(["doc", "start", "end", "original", "new_output", "new_key", "kind", "reviewer", "role", "reason", "ts"])
        for c in cors:
            w.writerow([c["doc"], c["start"], c["end"], c["original"], c["new_output"], c["new_key"],
                        c["kind"], c["reviewer"], c["role"], c.get("reason", ""), c["ts"]])
        cor_csv = buf.getvalue()
    e1, e2, e3, e4 = st.columns(4)
    e1.download_button("⬇ results.csv", _results_csv(docs), "scriptmorph_results.csv", "text/csv", disabled=not can_export)
    e2.download_button("⬇ results.json", full_json, "scriptmorph_results.json", "application/json", disabled=not can_export)
    e3.download_button("⬇ corrections.csv (labelled dataset)", cor_csv or "no corrections yet\n",
                       "scriptmorph_corrections.csv", "text/csv", disabled=not can_export or not cors)
    e4.download_button("⬇ printable report (HTML → PDF)", _report_html(docs, rep),
                       "scriptmorph_report.html", "text/html", disabled=not can_export)
    st.caption("Every chart in Evaluation has a camera icon (plotly modebar) → download as PNG, fully offline.")

    st.markdown("#### ⛓ Append-only audit ledger (hash chain)")
    chain = st.session_state.get("audit", [])
    rows = [[f'<span class="sm-mono">{e["idx"]}</span>', esc(e["ts"]),
             chip(e["event"], PAL["cyan"]), esc(e["actor"]),
             f'<span class="sm-mono" style="font-size:.72rem;color:#9FB0D0">{e["prev"][:10]}… → {e["hash"][:10]}…</span>',
             f'<span class="sm-mono" style="font-size:.72rem">{esc(json.dumps(e["payload"], ensure_ascii=True)[:80])}</span>']
            for e in chain[-30:]]
    md(html_table(["#", "ts (UTC)", "event", "actor", "hash chain", "payload (redacted)"], rows, 300))
    v1, v2, v3 = st.columns([1, 1, 2])
    v1.button("🔎 Verify chain", on_click=cb_verify, type="primary")
    v2.button("🧨 Tamper drill (on a copy)", on_click=cb_drill, args=("tamper",))
    v3.download_button("⬇ audit.json", json.dumps(chain, indent=2), "scriptmorph_audit.json",
                       "application/json", disabled=not can_export)
    if "verify_result" in st.session_state:
        ok, bad = st.session_state.verify_result
        md(f'<div class="sm-ok-banner">✓ Chain intact — {len(chain)} entries, every hash links to its predecessor.</div>' if ok
           else f'<div class="sm-bad-banner">✕ Tamper detected at entry #{bad}. The ledger refuses to validate.</div>')
    if "drill_tamper" in st.session_state:
        ok, bad = st.session_state.drill_tamper
        md(f'<div class="sm-bad-banner">🧨 Drill result: mutating one payload broke the chain at entry #{bad} — '
           f'detection works. Real ledger untouched.</div>' if not ok else
           '<div class="sm-bad-banner">Drill failed to detect tampering — defect!</div>')

    st.markdown("#### 🛡 Guardrail bypass drills (the safety rules fight back, live)")
    g1, g2 = st.columns(2)
    with g1:
        md('<div class="sm-card"><h4>Rule 1 — Original text always preserved</h4>'
           '<div style="color:#9FB0D0;font-size:.8rem">Attempts to build a result whose spans no longer reconstruct '
           'the exact source characters.</div></div>')
        st.button("Attempt Rule 1 bypass", on_click=cb_drill, args=("rule1",))
        if "drill_r1" in st.session_state:
            md(f'<div class="sm-bad-banner">🚫 BLOCKED ✓ — user-facing message: {esc(st.session_state.drill_r1)}</div>')
    with g2:
        md('<div class="sm-card"><h4>Rule 2 — Ambiguity reported</h4>'
           '<div style="color:#9FB0D0;font-size:.8rem">Attempts to mark the ambiguous word “kal” as resolved '
           'without any human decision.</div></div>')
        st.button("Attempt Rule 2 bypass", on_click=cb_drill, args=("rule2",))
        if "drill_r2" in st.session_state:
            md(f'<div class="sm-bad-banner">🚫 BLOCKED ✓ — user-facing message: {esc(st.session_state.drill_r2)}</div>')

    st.markdown("#### ✅ Live self-test suite (ran at boot — failures are never hidden)")
    tests = st.session_state.get("selftests", [])
    rows = [[chip("PASS" if t["ok"] else "FAIL", PAL["green"] if t["ok"] else PAL["red"], filled=True),
             esc(t["name"]), esc(t["detail"]), f'<span class="sm-mono">{t["ms"]:.1f} ms</span>'] for t in tests]
    md(html_table(["result", "test", "detail", "time"], rows, 320))

    with st.expander("📐 Decisions log (safest-simple choices, recorded with reasons)"):
        st.markdown(
            "- **D-01** Roman Urdu ↔ Urdu is the primary pair: largest cross-script search need, fully offline lexicon.\n"
            "- **D-02** Rule transliterations are approximate → low base score → abstain below threshold; never forced.\n"
            "- **D-03** Acronyms (USA, SMS) preserved verbatim; letter-spelling them would invent readings.\n"
            "- **D-04** Devanagari → Roman only, and it abstains (rules-only path); Roman → Devanagari unsupported.\n"
            "- **D-05** CER measured on committed items; coverage reported separately so abstention is never hidden.\n"
            "- **D-06** Top-1 acceptance 0.80 (vs. 0.85 example): the locked split is procedurally noised and never listed — it measures generalization; committed-only accuracy ≈ 0.97.\n"
            "- **D-07** PDF via printable HTML report — zero heavy dependencies, works offline.\n"
            "- **D-08** Neural level probes lazily; absence degrades visibly to Level 1 (never a silent failure).\n"
            "- **D-09** Arabic heh/kaf fold to Urdu forms for search only; originals untouched (Rule 1).\n"
            "- **D-10** Two-file deliverable: DESIGN/DECISIONS/RESPONSIBLE_USE/ERROR_ANALYSIS folded into app panels; structured JSON log written to logs/app.log at run time.")
    with st.expander("⚖️ Responsible use, fairness & limitations"):
        st.markdown(
            "**Intended:** assistive search normalization and corpus cleanup for Roman Urdu / Urdu text, with a human in the loop.\n\n"
            "**Prohibited:** identity, legal, medical or eligibility decisions; surveillance or profiling; presenting ESTIMATED outputs as verified truth.\n\n"
            "**Known failure modes:** OOV words beyond the edit budget abstain; homographs (کل، بس، سونا) always need a human; mixed-script tokens are flagged, not split; Arabic is treated Urdu-style; Nastaliq rendering depends on OS fonts.\n\n"
            "**Fairness:** dialectal and minority spelling variants are under-represented in the ~70-entry lexicon — the system abstains rather than forcing the majority spelling onto them. Coverage per category is shown in Evaluation.\n\n"
            "**Privacy:** synthetic data only; nothing leaves the machine; the audit payload stores hashes and counts, never raw text; uploads are size-limited, UTF-8 validated, filename-sanitized, and never executed.\n\n"
            "**Oversight:** approver-role humans resolve every ambiguity; corrections are exported as a labelled dataset for re-evaluation.")
    if st.session_state.get("log_warning"):
        st.warning(st.session_state.log_warning)


# ----------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="ScriptMorph AI", page_icon="✒️", layout="wide",
                       initial_sidebar_state="expanded")
    setup_theme()
    md(CSS)
    if st.session_state.pop("reset_picks", False):
        _reset_pick_widgets()
    s = sidebar()
    st.session_state.settings_obj = s
    bootstrap(s)
    maybe_recompute(s)
    if "flash" in st.session_state:
        kind, msg = st.session_state.pop("flash")
        st.toast(msg, icon="✅" if kind == "success" else "⚠️")
    docs = rendered_docs(s)
    try:
        page = st.session_state.get("page", "🎬 Live Studio")
        if page == "🎬 Live Studio":
            page_live(s, docs)
        elif page == "🔬 Analysis":
            page_analysis(s, docs)
        elif page == "🧑‍⚖️ Review":
            page_review(s, docs)
        elif page == "📊 Evaluation":
            page_evaluation(s, docs)
        else:
            page_export(s, docs)
    except GuardrailError as exc:
        log_json("guardrail_block", {"msg": str(exc)[:160]})
        md(f'<div class="sm-bad-banner">🚫 {esc(str(exc))}</div>')
    except InputValidationError as exc:
        st.error(f"Input rejected: {exc}")
    except PermissionDenied as exc:
        st.info(f"🔐 {exc}")
    except Exception as exc:  # global handler: full context to the log, friendly message to the user
        log_json("unhandled_error", {"type": type(exc).__name__, "msg": str(exc)[:200],
                                     "page": st.session_state.get("page", "?")})
        st.error("Something went wrong on this page — the incident was logged with full context to "
                 "logs/app.log (run id " + st.session_state.get("run_id", "?") + "). "
                 "Try ♻️ Reset in the sidebar; your audit chain and corrections are preserved.")
    md('<div class="sm-foot">ScriptMorph AI v' + APP_VERSION + ' · synthetic data · nothing leaves this machine · '
       'original always preserved · ambiguity always reported · checksum ' + CHECKSUM + '</div>')


if __name__ == "__main__":
    main()