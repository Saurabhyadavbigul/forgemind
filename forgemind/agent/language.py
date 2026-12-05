"""Query language detection (no LLM) and cached translation to English for retrieval.

The embedder (bge-small) and the reranker (ms-marco MiniLM) are English models. On Hinglish
questions ("pump se khad khad awaaz aa rahi hai") they score the right manual sections 10 to
1000 times lower than on English, so retrieval misses and the abstain threshold refuses almost
everything. The fix: detect Hinglish / Hindi cheaply, translate once with the small LLM, and
search with the English text.

Detection rules
    Devanagari: any character in U+0900-U+097F                      -> "hi"
    Hinglish:   romanized Hindi function words (hai, nahi, kya, ...) -> "hinglish" when at least
                MIN_HITS of them appear, at least one is unambiguous, and they make up at least
                MIN_RATIO of the words. Words that are also common English ("me", "to", "do",
                "par", "so") only count once a clearly Hindi word is present.
    otherwise                                                       -> "en"
"""
from __future__ import annotations

import json
import logging
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Callable

from forgemind.llm.client import LLM, LLMError, OfflineLLM, complete
from forgemind.schemas import Usage

log = logging.getLogger(__name__)

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_WORD = re.compile(r"[a-z]+")

# romanized Hindi function words and very common verbs / question words: never English words
HINDI_WORDS = frozenset("""
    hai hain tha thi nahi nahin nhi kya kyu kyon kyun kaise kaisa kaisi kahan kab kitna kitni kitne
    raha rahi rahe rha rhi kar karo karna karein karen kare karu karun karte karta karti kiya kiye
    ka ki ke ko se mein mai aur bhi lekin magar agar toh wala wali wale ye yeh woh wo
    lagta lagti lagte laga lagi jata jati jate gaya gayi gaye hota hoti hote hua hui hue
    chahiye sakta sakti sakte padta padega dekhu dekhe dekho batao bataiye samjhao kuch koi sab
    apna apni abhi phir bahut zyada jyada thoda thodi baar wajah matlab isme usme iska uska
""".split())
# also romanized Hindi, but identical to common English words: count only next to a clear Hindi word
AMBIGUOUS = frozenset("me to ho do par so na hi bas aa hum fir".split())   # "motor hum", "fir"

MIN_HITS = 2
MIN_RATIO = 0.15

TRANSLATE_SYSTEM = ("Translate this plant maintenance question into precise technical English for "
                    "searching equipment manuals. Keep numbers, units and equipment names. "
                    "Output only the question.")


def detect_language(text: str) -> str:
    """'hi' (Devanagari), 'hinglish' (romanized Hindi) or 'en'."""
    if _DEVANAGARI.search(text or ""):
        return "hi"
    words = _WORD.findall((text or "").lower())
    if not words:
        return "en"
    strong = sum(w in HINDI_WORDS for w in words)
    if strong == 0:
        return "en"
    hits = strong + sum(w in AMBIGUOUS for w in words)
    return "hinglish" if hits >= MIN_HITS and hits / len(words) >= MIN_RATIO else "en"


def translate_messages(question: str) -> list[dict]:
    return [{"role": "system", "content": TRANSLATE_SYSTEM}, {"role": "user", "content": question}]


def _clean(raw: str) -> str | None:
    lines = [l.strip() for l in (raw or "").strip().splitlines() if l.strip()]
    if not lines:
        return None
    text = re.sub(r"^(english|translation)\s*:\s*", "", lines[0].strip(), flags=re.I)
    text = text.strip().strip('"').strip("'").strip()
    return text[:300] or None


class Translator:
    """Translate non-English questions with the small model, once per exact text.

    The cache is an in-memory LRU; with `cache_path` it is also loaded from and saved to a JSON
    file (used by the evaluation so reruns cost no LLM calls). With the offline LLM nothing is
    translated, but cached translations are still used.
    """

    def __init__(self, llm: LLM, model: str | Callable[[], str], cache_path: Path | None = None,
                 max_items: int = 2000):
        self.llm = llm
        self._model = model
        self.cache_path = cache_path
        self.max_items = max_items
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, str] = OrderedDict()
        if cache_path and cache_path.exists():
            try:
                self._cache.update(json.loads(cache_path.read_text(encoding="utf-8")))
            except (ValueError, OSError) as exc:
                log.warning("translation cache %s unreadable (%s); starting empty", cache_path, exc)

    @property
    def model(self) -> str:
        return self._model() if callable(self._model) else self._model

    def cached(self, text: str) -> str | None:
        with self._lock:
            if text in self._cache:
                self._cache.move_to_end(text)
                return self._cache[text]
        return None

    def translate(self, text: str) -> tuple[str | None, Usage | None]:
        """(English text, usage of the LLM call). (None, None) means: use the original query."""
        hit = self.cached(text)
        if hit is not None:
            return hit, None
        if isinstance(self.llm, OfflineLLM):
            return None, None
        try:
            raw, usage = complete(self.llm, translate_messages(text), self.model, max_tokens=120, temperature=0.0)
        except LLMError as exc:
            log.warning("translation failed, searching with the original query: %s", exc)
            return None, None
        english = _clean(raw)
        if not english or english.lower() == text.lower():
            return None, usage
        with self._lock:
            self._cache[text] = english
            self._cache.move_to_end(text)
            while len(self._cache) > self.max_items:
                self._cache.popitem(last=False)
        self._save()
        return english, usage

    def _save(self) -> None:
        if not self.cache_path:
            return
        with self._lock:
            data = dict(self._cache)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
