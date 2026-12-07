"""search_manuals: the v1 retrieval (hybrid + rerank, Hinglish translation) as a typed tool.

No query rewrite here: an agent that is not happy with the results can search again with other words.
"""
from __future__ import annotations

from forgemind.agent.guardrails import looks_like_injection
from forgemind.agent.language import detect_language
from forgemind.tools.context import ToolContext, ToolError
from forgemind.tools.schemas import SearchManualsInput, SearchManualsOutput


def search_manuals(ctx: ToolContext, inp: SearchManualsInput) -> SearchManualsOutput:
    if looks_like_injection(inp.query):
        raise ToolError("query rejected by the injection filter")
    fm = ctx.fm
    language, english = detect_language(inp.query), None
    if language != "en" and fm.translator is not None:
        english, usage = fm.translator.translate(inp.query)  # cached; falls back to None on failure
        if usage is not None:                                 # a real LLM call (not a cache hit)
            ctx.llm_usage.append(usage)
    queries = fm.search_queries(inp.query, english)
    filters = {k: v for k, v in (("source_type", inp.source_type), ("equipment_type", inp.equipment_type)) if v}
    result = fm.retriever.retrieve(queries, mode="hybrid_rerank", k=inp.k, filters=filters or None)
    passages = [ctx.add_evidence(r.chunk, r.score) for r in result.items]
    conf = result.confidence
    if conf is not None:
        ctx.best_confidence = max(ctx.best_confidence or 0.0, float(conf))
    return SearchManualsOutput(passages=passages, confidence=None if conf is None else round(conf, 6),
                               below_threshold=(not passages) or (conf is not None and conf < fm.min_relevance),
                               language=language, searched_as=queries)
