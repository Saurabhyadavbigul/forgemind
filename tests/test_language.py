"""Hinglish / Hindi queries: detector, cached translation with fallback, and pipeline wiring (mock LLM)."""
import json
from dataclasses import replace
from pathlib import Path

import pytest

from forgemind.agent.language import Translator, _clean, detect_language
from forgemind.llm import prompts
from forgemind.llm.client import LLMError, OfflineLLM, StreamEvent
from forgemind.schemas import Usage

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- detector
@pytest.mark.parametrize("golden", ["golden_real.jsonl", "golden_set.jsonl"])
def test_no_english_question_is_detected_as_hindi(golden):
    qs = [json.loads(l)["question"] for l in (ROOT / "eval" / golden).read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [q for q in qs if detect_language(q) != "en"] == []          # zero false positives


@pytest.mark.parametrize("q", [
    "gearbox se tel leak ho raha hai, kya karein",
    "belt conveyor ek side bhaag raha hai, kaise theek karein?",
    "motor bahut garam ho rahi hai aur trip kar rahi hai",
    "boiler feed pump ka pressure kyon gir raha hai",
    "VFD lagane ke baad bearing jaldi kharab ho rahe hain",
])
def test_hinglish_is_detected(q):
    assert detect_language(q) == "hinglish"


def test_devanagari_is_hindi():
    assert detect_language("मोटर बहुत गरम हो रही है") == "hi"
    assert detect_language("pump ka मोटर") == "hi"


@pytest.mark.parametrize("q", [
    "Tell me how to do a lockout so the motor is safe",     # me / to / do / so are English too
    "Motor hum and vibration at 50 Hz",                      # "hum" is an English noise word
    "Is a 2 psi pressure drop at par with the design?",
    "",
    "1234 5678",
])
def test_english_words_shared_with_hindi_do_not_trigger(q):
    assert detect_language(q) == "en"


# --------------------------------------------------------------------------- translator
class FakeLLM:
    """Records calls by prompt type; translates, rewrites and answers deterministically."""
    provider = "fake"

    def __init__(self, translation="Pump bypass line open for a year: any damage?", fail_translate=False):
        self.translation, self.fail_translate = translation, fail_translate
        self.calls: list[str] = []
        self.messages: list[list[dict]] = []

    def stream(self, messages, model, max_tokens=600, temperature=0.1):
        system = messages[0]["content"]
        kind = ("translate" if system.startswith("Translate") else "rewrite" if system.startswith("Rewrite")
                else "answer")
        self.calls.append(kind)
        self.messages.append(messages)
        if kind == "translate" and self.fail_translate:
            raise LLMError("429 rate limited")
        text = {"translate": self.translation, "rewrite": "pump bypass valve energy loss",
                "answer": "Bypass lines waste energy [1]."}[kind]
        yield StreamEvent(token=text)
        yield StreamEvent(usage=Usage(model=model, prompt_tokens=10, completion_tokens=5, cost_usd=0.001))


Q = "pump ki bypass line saal bhar se khuli padi hai, isme kuch nuksaan hai kya?"


def test_translation_is_cached_by_exact_text():
    llm = FakeLLM()
    tr = Translator(llm, "small-model")
    first, usage = tr.translate(Q)
    second, usage2 = tr.translate(Q)
    assert first == second == llm.translation
    assert usage is not None and usage2 is None
    assert llm.calls == ["translate"]                 # one LLM call for the same text
    tr.translate(Q + " ")                             # different text: a new call
    assert llm.calls == ["translate", "translate"]


def test_translation_failure_falls_back_to_none():
    tr = Translator(FakeLLM(fail_translate=True), "small-model")
    assert tr.translate(Q) == (None, None)
    assert tr.cached(Q) is None                        # failures are not cached


def test_offline_llm_uses_only_cached_translations(tmp_path):
    path = tmp_path / "tr.json"
    Translator(FakeLLM(), "m", path).translate(Q)      # live call, saved to file
    assert json.loads(path.read_text(encoding="utf-8")) == {Q: FakeLLM().translation}
    offline = Translator(OfflineLLM(), "m", path)
    assert offline.translate(Q)[0] == FakeLLM().translation          # from the file, no LLM
    assert offline.translate("ye naya sawaal hai kya") == (None, None)


def test_translation_output_is_cleaned():
    assert _clean('English: "Motor overheating, what to check?"\nextra line') == "Motor overheating, what to check?"
    assert _clean("   \n ") is None
    tr = Translator(FakeLLM(translation=Q), "m")       # model echoed the input: treat as no translation
    assert tr.translate(Q)[0] is None


def test_translator_lru_is_bounded():
    tr = Translator(FakeLLM(), "m", max_items=2)
    for q in ("a hai kya", "b hai kya", "c hai kya"):
        tr.translate(q)
    assert tr.cached("a hai kya") is None and tr.cached("c hai kya") is not None


# --------------------------------------------------------------------------- prompt
def test_answer_prompt_asks_for_the_users_language_and_keeps_citations():
    assert "same language style" in prompts.ANSWER_SYSTEM
    assert "Roman script" in prompts.ANSWER_SYSTEM and "[n] citations" in prompts.ANSWER_SYSTEM
    msgs = prompts.answer_messages(Q, [], english="Pump bypass line open")
    assert "Question: " + Q in msgs[1]["content"]
    assert "English translation of the question, for reference: Pump bypass line open" in msgs[1]["content"]


# --------------------------------------------------------------------------- pipeline wiring
@pytest.fixture()
def fm(settings, engine):
    """A fresh engine on the shared test index, with a fake LLM and rewrite always eligible."""
    from forgemind.agent.pipeline import ForgeMind
    s = replace(settings, rewrite_below=1.01, cache_enabled=False, min_relevance=0.0)   # never abstain here
    eng = ForgeMind(s, engine.retriever, None, None, None, None)
    llm = FakeLLM()
    eng.llm = llm
    eng.translator = Translator(llm, "small-model")
    eng.model_for = lambda tier: f"{tier}-model"
    seen: list[list[str]] = []
    real = eng.retriever.retrieve

    class Spy:
        def __getattr__(self, name):
            return getattr(engine.retriever, name)

        def retrieve(self, queries, *a, **k):
            seen.append(list(queries))
            return real(queries, *a, **k)

    eng.retriever = Spy()
    eng.seen = seen
    return eng


def test_hinglish_query_is_translated_and_searched_in_english_first(fm):
    events = list(fm.stream(Q, use_cache=False))
    ans = events[-1]["answer"]
    assert fm.seen[0] == [FakeLLM().translation, Q]          # translation drives the rerank
    assert ans.language == "hinglish" and ans.translated_query == FakeLLM().translation
    assert "translate" in ans.latency_ms
    assert "rewrite" not in fm.llm.calls                     # never rewrite after a translation
    assert fm.llm.calls[0] == "translate"
    assert any(e["type"] == "language" and e["language"] == "hinglish" for e in events)
    answer_prompt = fm.llm.messages[fm.llm.calls.index("answer")][1]["content"]
    assert "English translation of the question, for reference" in answer_prompt
    assert ans.usage.prompt_tokens >= 20                     # translation tokens are counted


def test_english_query_is_not_translated(fm):
    ans = fm.ask("Pump bypass line has been open for a year, is that a problem?", use_cache=False)
    assert ans.language == "en" and ans.translated_query is None
    assert "translate" not in fm.llm.calls and "translate" not in ans.latency_ms


def test_translation_failure_falls_back_to_original_and_allows_rewrite(fm):
    fm.llm.fail_translate = True
    ans = fm.ask(Q, use_cache=False)
    assert fm.seen[0] == [Q]
    assert ans.language == "hinglish" and ans.translated_query is None
    assert "rewrite" in fm.llm.calls                         # low confidence -> rewrite instead


def test_rewrite_has_no_word_limit_anymore(fm):
    long_q = ("The cooling water pump on the hot strip mill has been running with a strange sound and the "
              "discharge pressure keeps dropping during every shift, what should we check")
    assert len(long_q.split()) > 12
    fm.ask(long_q, use_cache=False)
    assert "rewrite" in fm.llm.calls


def test_tracker_logs_language_and_translation_in_stages(fm, tmp_path):
    from forgemind.observability.tracker import Tracker
    for hashed in (False, True):
        fm.tracker = Tracker(tmp_path / f"m{hashed}.sqlite", hash_queries=hashed)
        fm.ask(Q, use_cache=False)
        stages = json.loads(fm.tracker.frame().stages.iloc[-1])
        assert stages["language"] == "hinglish" and "translate" in stages
        if hashed:      # public demo: the translation would reveal the question
            assert stages["translated_query"].startswith("sha256:")
        else:
            assert stages["translated_query"] == FakeLLM().translation
