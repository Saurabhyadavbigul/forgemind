"""answer_from_manuals: the whole v1 pipeline (guardrail, cache, translation, retrieval, abstain, cited
answer) as one tool. Its citations join the request's evidence, so a work order can cite them."""
from __future__ import annotations

from forgemind.agent.guardrails import ABSTAIN_TEXT
from forgemind.schemas import Chunk
from forgemind.tools.context import ToolContext
from forgemind.tools.schemas import AnswerInput, AnswerOutput


def answer_from_manuals(ctx: ToolContext, inp: AnswerInput) -> AnswerOutput:
    ans = ctx.fm.ask(inp.question, use_cache=True)
    if ans.usage.prompt_tokens or ans.usage.completion_tokens:
        ctx.llm_usage.append(ans.usage)
    by_id = {c.chunk_id: c for c in ctx.fm.retriever.kb.chunks}
    passages, renumber = [], {}
    for c in ans.citations:
        chunk: Chunk | None = by_id.get(c["chunk_id"])
        if chunk is None:            # stale cache entry from another index: skip, never invent
            continue
        p = ctx.add_evidence(chunk, c.get("score", 0.0))
        passages.append(p)
        renumber[c["n"]] = p.n
    text = ans.text
    if renumber and any(k != v for k, v in renumber.items()):    # the answer's [n] -> request evidence numbers
        for old, new in renumber.items():
            text = text.replace(f"[{old}]", f"[§{new}]")
        text = text.replace("[§", "[")
    return AnswerOutput(text=text, citations=passages, route=ans.route,
                        abstained=ans.route == "abstain" or ans.text.startswith(ABSTAIN_TEXT),
                        language=ans.language, translated_query=ans.translated_query)
