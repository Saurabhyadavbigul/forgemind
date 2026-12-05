"""ForgeMind orchestration.

    input guardrail -> defect tool (if image) -> answer cache -> demo budget -> router
    -> language detection + translation (Hinglish / Hindi) -> hybrid retrieval + rerank
    -> query rewrite (low confidence only)
    -> abstain if low confidence -> LLM answer (streamed) -> citation check
    -> cache + metrics

`stream()` yields events so the API and UI can show tokens as they arrive
(time-to-first-token matters more to users than total latency).
`ask()` consumes the stream and returns one `Answer`.
"""
from __future__ import annotations

import copy
import logging
import os
import time
from typing import Any, Iterator

from forgemind.agent.cache import SemanticCache
from forgemind.agent.defect_tool import DefectDetector, DefectResult, defect_query
from forgemind.agent.guardrails import ABSTAIN_TEXT, check_input, validate_citations
from forgemind.agent.language import Translator, detect_language
from forgemind.agent.limits import DailyLimiter
from forgemind.agent.router import Route, route_query
from forgemind.config import Settings, get_settings
from forgemind.llm import prompts
from forgemind.llm.client import LLM, LLMError, OfflineLLM, build_llm, complete
from forgemind.observability.tracker import Tracker
from forgemind.retrieval.embeddings import build_embedder
from forgemind.retrieval.knowledge_base import KnowledgeBase
from forgemind.retrieval.reranker import build_reranker
from forgemind.retrieval.retriever import Retriever
from forgemind.retrieval.vector_store import QdrantConfig, build_vector_store, describe
from forgemind.schemas import Answer, Usage

log = logging.getLogger(__name__)
Event = dict[str, Any]
NO_DEFECT_TEXT = "No surface defect was detected in the uploaded image."
BAD_IMAGE_TEXT = "The uploaded file could not be read as an image (use a JPG, PNG or BMP photo)."
LIMIT_TEXT = "The public demo has reached its daily question limit. Please try again tomorrow."


class ForgeMind:
    def __init__(self, settings: Settings, retriever: Retriever, llm: LLM, cache: SemanticCache | None,
                 detector: DefectDetector | None, tracker: Tracker | None):
        self.s = settings
        self.retriever = retriever
        self.embedder = retriever.embedder
        self.llm = llm
        self.cache = cache
        self.detector = detector
        self.tracker = tracker
        # public demo: one shared LLM key, so LLM-backed requests per day are capped
        self.limiter = DailyLimiter(settings.demo_max_requests_per_day) if settings.public_demo else None
        self.translator = (Translator(llm, lambda: self.model_for("small"), settings.translation_cache)
                           if settings.translate_queries else None)

    # ------------------------------------------------------------------ factory
    @classmethod
    def from_settings(cls, settings: Settings | None = None, track: bool = True) -> "ForgeMind":
        s = settings or get_settings()
        embedder = build_embedder(s.embedder, s.embed_model)
        stale = KnowledgeBase.stale_reason(s.index_dir, s) if KnowledgeBase.exists(s.index_dir) else "no index"
        if stale is None:
            kb = KnowledgeBase.load(s.index_dir, expected_embedder=embedder.name)
        else:
            if stale != "no index":
                log.warning("Index is out of date (%s); rebuilding from %s", stale, s.docs_dir)
            else:
                log.info("No index found, building from %s", s.docs_dir)
            kb = KnowledgeBase.build(s.docs_dir, embedder, s)
            kb.save(s.index_dir)
        reranker = build_reranker(s.reranker, s.rerank_model, s.rerank_max_length)
        store = build_vector_store(s.vector_backend, kb.dense, kb.chunks, kb.embedder_name, QdrantConfig(
            url=s.qdrant_url or None, path=s.qdrant_folder(), exact=s.qdrant_exact,
            api_key=os.environ.get("FM_QDRANT_API_KEY") or None))     # secret: env only, never in Settings
        log.info("Vector backend: %s", describe(store))
        retriever = Retriever(kb, embedder, reranker, s.top_k_candidates, s.top_k_final, s.rrf_k,
                              rerank_candidates=s.rerank_candidates, store=store)

        # warm-up: the first call into a torch model is much slower (lazy init, allocations),
        # so pay it here instead of on the first user request
        t = time.perf_counter()
        embedder.embed_query("warm-up query")
        if reranker is not None:
            reranker.score("warm-up query", ["warm-up passage"])
        log.info("Warm-up done in %.0f ms", (time.perf_counter() - t) * 1000)
        cache = SemanticCache(embedder.dim, s.cache_max_items, s.cache_threshold, s.cache_ttl_s,
                              semantic=s.semantic_cache) if s.cache_enabled else None
        return cls(s, retriever, build_llm(s.llm_provider, s.llm_timeout_s), cache,
                   DefectDetector(s.defect_model_path),
                   Tracker(s.metrics_db, hash_queries=s.public_demo) if track else None)

    def model_for(self, tier: str) -> str:
        if isinstance(self.llm, OfflineLLM):
            return OfflineLLM.MODEL
        return self.s.small_model if tier == "small" else self.s.large_model

    # ------------------------------------------------------------------ public API
    def ask(self, query: str, **kw) -> Answer:
        answer = None
        for ev in self.stream(query, **kw):
            if ev["type"] == "done":
                answer = ev["answer"]
        assert answer is not None
        return answer

    def stream(self, query: str, image: bytes | None = None, defect_label: str | None = None,
               mode: str = "hybrid_rerank", use_cache: bool = True) -> Iterator[Event]:
        t0 = time.perf_counter()
        timings: dict[str, float] = {}

        def lap(name: str, start: float) -> float:
            now = time.perf_counter()
            timings[name] = round((now - start) * 1000, 2)
            return now

        query = (query or "").strip()
        if self.s.public_demo:            # the demo always runs the evaluated production mode
            mode, use_cache = "hybrid_rerank", True

        # 1. defect tool ------------------------------------------------------
        defect: DefectResult | None = None
        if image is not None and self.detector is not None:
            t = time.perf_counter()
            try:
                defect = self.detector.predict(image)
            except ValueError as exc:      # not an image, empty, corrupt or too large
                log.warning("defect tool rejected the upload: %s", exc)
                yield from self._finish(Answer(query=query or "(image)", text=BAD_IMAGE_TEXT, route="blocked"),
                                        t0, timings, None)
                return
            lap("defect_model", t)
        if defect is None and defect_label:
            defect = DefectResult(defect_label, 1.0, source="manual")
        defect_dict = defect.to_dict() if defect else None
        if defect_dict:
            yield {"type": "defect", "defect": defect_dict}
        if defect and defect.label == "no_defect":
            # the model saw a clean surface: no defect SOP lookup
            defect = None
            if not query:
                text = NO_DEFECT_TEXT
                yield {"type": "token", "text": text}
                yield from self._finish(Answer(query="(image)", text=text, route="no_defect",
                                               defect=defect_dict), t0, timings, None)
                return
        if defect and not query:
            query = defect_query(defect.label)
        elif defect:
            query = f"{query} (surface defect: {defect.label.replace('_', ' ')})"

        # 2. input guardrail -------------------------------------------------
        check = check_input(query)
        if not check.ok:
            yield from self._finish(Answer(query=query, text=f"Request blocked: {check.reason}.",
                                           route="blocked", defect=defect_dict), t0, timings, None)
            return

        # 3. answer cache ----------------------------------------------------
        t = time.perf_counter()
        qvec = self.embedder.embed_query(query)
        cache_scope = f"{mode}|{defect.label if defect else ''}"   # never mix modes / defects
        if use_cache and self.cache is not None:
            hit = self.cache.get(query, qvec, scope=cache_scope)
            lap("cache_lookup", t)
            if hit:
                ans = copy.deepcopy(hit.value)
                ans.query, ans.cache_hit, ans.route = query, True, "cache"
                ans.usage = Usage(model="cache")
                yield {"type": "token", "text": ans.text}
                yield from self._finish(ans, t0, timings, None)
                return

        # 3b. public demo budget: cache hits above are free, everything below may call the LLM
        if self.limiter is not None and not self.limiter.try_acquire():
            yield {"type": "token", "text": LIMIT_TEXT}
            yield from self._finish(Answer(query=query, text=LIMIT_TEXT, route="limited", defect=defect_dict),
                                    t0, timings, None)
            return

        # 4. route -----------------------------------------------------------
        # an image or a manually picked defect both need the defect-aware (large) model
        route: Route = route_query(query, has_image=image is not None or defect is not None)
        yield {"type": "route", "tier": route.tier, "reason": route.reason}

        # 5. language: the embedder and reranker are English models, so a Hinglish / Hindi
        # question is translated once (small model, cached by exact text) before retrieval
        rewritten = None
        usage_total = Usage(model=self.model_for(route.tier))
        language, english = detect_language(query), None
        if language != "en" and self.translator is not None:
            t = time.perf_counter()
            english, u = self.translator.translate(query)
            if u:
                usage_total.prompt_tokens += u.prompt_tokens
                usage_total.completion_tokens += u.completion_tokens
                usage_total.cost_usd += u.cost_usd
            lap("translate", t)
            log.info("language %s, translated for search: %r", language, english)
        yield {"type": "language", "language": language, "translated_query": english}

        # 6. retrieve: [English translation, original] when translated. The first query drives
        # the rerank, so the rerank and the abstain confidence use the English text.
        scores: dict[int, float] = {}            # rerank scores, reused if we retrieve again
        result = self.retriever.retrieve(self.search_queries(query, english), mode=mode, rerank_cache=scores)
        timings.update(result.timings)

        # 7. adaptive query rewrite: only when retrieval is not confident, at any length.
        # Never after a translation (that already was the LLM's best search text).
        # (needs the rerank confidence, so it applies to hybrid_rerank mode only)
        if (self.s.query_rewrite and defect is None and english is None
                and result.confidence is not None and result.confidence < self.s.rewrite_below):
            first_conf = result.confidence
            t = time.perf_counter()
            try:
                rewritten, u = complete(self.llm, prompts.rewrite_messages(query), self.model_for("small"),
                                        max_tokens=60, temperature=0.0)
                rewritten = rewritten.strip().splitlines()[0][:300] if rewritten.strip() else None
                usage_total.prompt_tokens += u.prompt_tokens
                usage_total.completion_tokens += u.completion_tokens
                usage_total.cost_usd += u.cost_usd
            except LLMError as exc:
                log.warning("query rewrite skipped: %s", exc)
            lap("rewrite", t)
            if rewritten and rewritten.lower() != query.lower():
                second = self.retriever.retrieve([query, rewritten], mode=mode, rerank_cache=scores)
                for name, value in second.timings.items():
                    timings[name] = round(timings.get(name, 0.0) + value, 2)
                if (second.confidence or 0.0) >= (result.confidence or 0.0):
                    result = second
            log.info("rewrite ran (confidence %.3f < %.2f, after: %.3f): %r -> %r",
                     first_conf, self.s.rewrite_below, result.confidence or 0.0, query, rewritten)
        else:
            log.info("rewrite skipped (confidence %s)", None if result.confidence is None
                     else round(result.confidence, 3))
        citations = [{"n": i, "chunk_id": r.chunk.chunk_id, "citation": r.chunk.citation(),
                      "score": round(r.score, 4), "text": r.chunk.text}
                     for i, r in enumerate(result.items, start=1)]
        yield {"type": "sources", "citations": citations, "confidence": result.confidence}

        # 8. abstain when the manuals do not cover the question ---------------
        # Only the reranker gives a usable confidence score, so abstaining happens in
        # hybrid_rerank (production) mode. dense / sparse / hybrid are ablation
        # baselines and intentionally have no abstain step (confidence is None).
        if result.confidence is not None and result.confidence < self.min_relevance:
            ans = Answer(query=query, text=ABSTAIN_TEXT, route="abstain", defect=defect_dict,
                         rewritten_query=rewritten, usage=usage_total, language=language,
                         translated_query=english)
            yield {"type": "token", "text": ABSTAIN_TEXT}
            yield from self._finish(ans, t0, timings, result.confidence)
            return

        # 9. generate (stream), falling back to the small model, then to sources only
        t = time.perf_counter()
        messages = prompts.answer_messages(query, result.items, defect.label if defect else None, english)
        parts: list[str] = []
        tiers = [route.tier] + (["small"] if route.tier == "large" else [])
        gen_usage, first_token_at = None, None
        for tier in tiers:
            try:
                for ev in self.llm.stream(messages, self.model_for(tier), self.s.max_answer_tokens):
                    if ev.usage:
                        gen_usage = ev.usage
                    else:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        parts.append(ev.token)
                        yield {"type": "token", "text": ev.token}
                route = Route(tier, route.reason if tier == route.tier else "fallback after error")
                break
            except LLMError as exc:
                log.error("generation failed on %s tier: %s", tier, exc)
                if parts:          # partial answer already streamed: stop here
                    break
        if first_token_at:
            timings["time_to_first_token"] = round((first_token_at - t0) * 1000, 2)
        lap("generation", t)

        if not parts:
            text = "The language model is unavailable right now. Most relevant manual sections:\n" + \
                   "\n".join(f"[{c['n']}] {c['citation']}" for c in citations)
            yield {"type": "token", "text": text}
            parts = [text]

        if gen_usage:
            usage_total.model = gen_usage.model
            usage_total.prompt_tokens += gen_usage.prompt_tokens
            usage_total.completion_tokens += gen_usage.completion_tokens
            usage_total.cost_usd += gen_usage.cost_usd

        # 10. citation check --------------------------------------------------
        text, cited, grounded = validate_citations("".join(parts), len(result.items))
        if text.strip().startswith(ABSTAIN_TEXT[:30]):
            route = Route("abstain", "model found no answer in context")
        used = [c for c in citations if c["n"] in cited]
        ans = Answer(query=query, text=text, citations=used or citations, route=route.tier,
                     defect=defect_dict, usage=usage_total, rewritten_query=rewritten,
                     language=language, translated_query=english)
        if not grounded:
            ans.text += "\n\n(Warning: this answer has no citation; verify against the manuals.)"

        # 11. cache only good, grounded answers -----------------------------
        if use_cache and self.cache is not None and grounded and ans.route != "abstain":
            self.cache.put(query, qvec, ans, scope=cache_scope)

        yield from self._finish(ans, t0, timings, result.confidence)

    @staticmethod
    def search_queries(query: str, english: str | None) -> list[str]:
        """Queries for retrieval: the English translation first (it drives the rerank), then the original."""
        return [english, query] if english else [query]

    @property
    def min_relevance(self) -> float:
        """Abstain threshold for the active reranker (calibrated per model, see config.py)."""
        return self.s.min_relevance_for(getattr(self.retriever.reranker, "name", None))

    # ------------------------------------------------------------------ helpers
    def _finish(self, ans: Answer, t0: float, timings: dict, confidence: float | None) -> Iterator[Event]:
        timings["total"] = round((time.perf_counter() - t0) * 1000, 2)
        ans.latency_ms = timings
        request_id = self.tracker.log(ans, confidence) if self.tracker else None
        yield {"type": "done", "answer": ans, "request_id": request_id, "confidence": confidence}
