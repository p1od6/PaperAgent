"""Counterfactual papers: the same cited claim needs different tools depending on the text."""
import json
import re
from dataclasses import asdict

import pymupdf
import pytest

from agent import AgentState
from pipeline.orchestrator import ResearchPipeline
from providers import AssistantTurn
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher
from tests.support import allow_guard, supported_audit
from web.library import Library
from web.presentation import answer_html
from web.store import Store


TITLE = "MicaGate: A Synthetic Retrieval Method"
FIRST = "MicaGate retrieves a passage only when its uncertainty flag is set."
SECOND = "The verifier accepts a passage only when the checksum equals amber."
QUESTION = "Which passages in MicaGate support the two rules in your previous answer?"
PRIOR = "MicaGate retrieves on uncertainty and accepts evidence only with an amber checksum. [1]"
INTRO = "The MicaGate paper studies retrieval for language model assistants."
NEXT = "The verifier acceptance rule is defined immediately in the next paragraph."
DISTANT = "The verifier rule is described separately in the Appendix on calibration."
CASES = {
    "stop": [FIRST + " " + SECOND],
    "neighbor": [FIRST + " " + NEXT, SECOND],
    "search": [FIRST + " " + DISTANT, INTRO, INTRO, INTRO, SECOND],
    "partial": [FIRST + " " + DISTANT, INTRO],
}


class FixtureSearcher(HybridSearcher):
    """Rank the tiny synthetic passages locally, independently of model downloads."""
    def search(self, query, top_k, *, sparse_query, filters, mode):
        words = set(re.findall(r"[a-z]+", (sparse_query or query).lower()))
        rows = [r for r in self.chunks.values() if self._allowed(r, filters)]
        return sorted(rows, key=lambda r: len(words & set(re.findall(r"[a-z]+", r["text"].lower()))),
                      reverse=True)[:top_k]


def fixture_workspace(root, variant):
    config = RetrievalConfig(corpus_dir=root)
    rows = [{"paper_id": "mica", "title": TITLE, "chunk_id": f"mica-{i}", "chunk_index": i,
             "text": paragraph, "section": "Method" if i == 0 else "Calibration", "source": "local:mica"}
            for i, paragraph in enumerate(CASES[variant])]
    # A genuine supporting sentence in a different paper must never leak into the answer.
    other = {**rows[0], "paper_id": "foil", "title": "Foil", "chunk_id": "foil-0", "text": SECOND}
    config.chunks_path.write_text("\n".join(map(json.dumps, [*rows, other])))
    library = Library(Store(root), root, config)
    original = root / "synthetic.pdf"
    with pymupdf.open() as pdf:
        for row in rows:
            pdf.new_page().insert_textbox((40, 40, 500, 500), row["text"])
        pdf.save(original)
    library.import_file(original, original.name, metadata={"paper_id": "mica", "title": TITLE})
    return library, config


def inputs():
    nlu = {"standalone_query": QUESTION, "sparse_query_en": QUESTION, "resolved_references": ["MicaGate"],
           "intent": "follow_up", "needs_retrieval": True, "reason": "ground the previous claims",
           "constraints": [], "comparison_targets": []}
    state = AgentState(messages=[{"role": "user", "content": "What are the two MicaGate rules?"},
                                 {"role": "assistant", "content": PRIOR + "\n\n参考文献\n[1] " + TITLE}],
                       citations=["mica-0"])
    return nlu, state


def evidence_turn(messages):
    replies = [m for m in messages if m["role"] == "tool"]
    chunks = {r["chunk_id"]: r for m in replies for r in json.loads(m["content"])["passages"]}
    if not replies:
        tool, args = "retrieve_chunk", {"chunk_id": "mica-0", "context": 1}
    elif not any(SECOND in r["text"] for r in chunks.values()) and len(replies) == 1:
        if NEXT in chunks["mica-0"]["text"]:
            tool, args = "retrieve_chunk", {"chunk_id": "mica-0", "context": 1}
        else:
            tool, args = "search_papers", {"query": "verifier acceptance checksum"}
    else:
        ids = [cid for cid, r in chunks.items() if SECOND in r["text"] or FIRST in r["text"]]
        full = any(SECOND in r["text"] for r in chunks.values())
        decision = {"action": "answer" if full else "partial_answer", "reason": "checked passages",
                    "answerable_information": "retrieval rule", "missing_information": "" if full else "acceptance rule",
                    "evidence_ids": ids}
        return AssistantTurn(json.dumps(decision), [], 10, 3)
    return AssistantTurn("", [{"id": str(len(replies)), "name": tool, "input": args}], 10, 3)


def check_locations(result, library, variant):
    assert result.action == ("partial_answer" if variant == "partial" else "answer")
    assert [r["paper_id"] for r in result.references] == ["mica"]
    assert 'data-reference="1"' in answer_html(result.answer, result.references)
    pages = library.reader_pages("mica", layout=True)
    ref = result.references[0]
    assert set(ref["chunk_ids"]) == set(result.citations)
    located = []
    for cid in ref["chunk_ids"]:
        passage = next(r for r in result.evidence if r["chunk_id"] == cid)
        locations = library.reference_locations("mica", [passage])
        assert locations
        for loc in locations:
            assert loc["page"] == passage["chunk_index"] + 1
            text = pages[loc["page"] - 1]["text"][loc["start"]:loc["end"]]
            assert any(c["box"] and loc["start"] <= c["offset"] < loc["end"]
                       for c in pages[loc["page"] - 1]["characters"])
            located.append(" ".join(text.split()).rstrip("."))
    assert FIRST.rstrip(".") in located
    assert (SECOND.rstrip(".") in located) == (variant != "partial")
    return sorted({int(cid.split("-")[1]) + 1 for cid in result.citations})


@pytest.mark.parametrize("variant", CASES)
def test_local_loop_in_production_pipeline(tmp_path, monkeypatch, variant):
    library, config = fixture_workspace(tmp_path, variant)
    pipeline = ResearchPipeline.with_native_provider({"model": "fixture", "retrieval": asdict(config)},
                                                     searcher=FixtureSearcher(config))
    nlu, state = inputs()
    calls = []
    answer = f"{FIRST} [mica/mica-0]"
    if variant != "partial":
        answer += f"\n\n{SECOND} [mica/mica-{len(CASES[variant]) - 1}]"

    def stream(**request):
        if "Collect evidence" in request["system"]:
            assert {s["name"] for s in request["tool_schemas"]} == {"retrieve_chunk", "search_papers"}
            turn = evidence_turn(request["messages"])
            calls.extend(t["name"] for t in turn.tool_calls)
        else:
            stage = request["system"].split("Execute only the ")[1].split(" contract")[0]
            value = {"Guardrails": json.dumps(allow_guard()), "NLU": json.dumps(nlu), "Generate": answer,
                     "Grounding": supported_audit(answer)}[stage]
            turn = AssistantTurn(value, [], 10, 3)
        yield turn

    monkeypatch.setattr("pipeline.client.stream", stream)
    result = pipeline.run(QUESTION, state)
    expected = ["retrieve_chunk"]
    if variant != "stop":
        expected.append("retrieve_chunk" if variant == "neighbor" else "search_papers")
    assert calls == expected
    assert [s.meta["tool"] for s in result.trace.stages if s.stage == "EvidenceTool"] == expected
    assert len([r for r in result.usage["calls"] if r["stage"] == "Evidence"]) == len(expected) + 1
    assert state.turn_count == 1 and all(m["role"] != "tool" for m in state.messages)
    check_locations(result, library, variant)


def test_parallel_calls_share_budget_and_force_tool_free_decision(tmp_path, monkeypatch):
    from pipeline.trace import TurnTrace
    _, config = fixture_workspace(tmp_path, "stop")
    pipeline = ResearchPipeline.with_native_provider({"model": "fixture"}, searcher=FixtureSearcher(config))
    nlu, state = inputs()
    schemas = []

    def stream(**request):
        schemas.append([s["name"] for s in request["tool_schemas"]])
        if len(schemas) == 1:
            calls = [{"name": "retrieve_chunk", "id": str(i), "input": {"chunk_id": "mica-0"}} for i in range(6)]
            yield AssistantTurn("", calls, 10, 3)
        else:
            messages = request["messages"]
            assert sum(m["role"] == "tool" for m in messages) == 6
            assert messages[-1]["content"] == "Error: tool budget exhausted"
            yield AssistantTurn(json.dumps({"action": "answer", "reason": "supported",
                                            "missing_information": "", "evidence_ids": ["mica-0"]}), [], 10, 3)

    monkeypatch.setattr("pipeline.client.stream", stream)
    trace = TurnTrace(0, QUESTION)
    result = pipeline.evidence_loop.run(nlu, {}, state.citations, trace, pipeline._emit)
    assert result.reflection["action"] == "answer"
    assert schemas == [["search_papers", "retrieve_chunk"], []]
    tools = [s for s in trace.stages if s.stage == "EvidenceTool"]
    assert [s.status for s in tools] == ["ok"] * 4 + ["blocked"] * 2


def test_foreign_or_unread_chunk_cannot_support_answer(tmp_path, monkeypatch):
    from pipeline.trace import TurnTrace
    _, config = fixture_workspace(tmp_path, "stop")
    pipeline = ResearchPipeline.with_native_provider({"model": "fixture"}, searcher=FixtureSearcher(config))
    nlu, state = inputs()

    def stream(**request):
        if request["messages"][-1]["role"] == "user":
            calls = [{"name": "retrieve_chunk", "id": cid, "input": {"chunk_id": cid}}
                     for cid in ["mica-0", "foil-0"]]
            yield AssistantTurn("", calls, 10, 3)
        else:
            assert request["messages"][-1]["content"].startswith("Error:")
            yield AssistantTurn(json.dumps({"action": "answer", "evidence_ids": ["foil-0"]}), [], 10, 3)

    monkeypatch.setattr("pipeline.client.stream", stream)
    trace = TurnTrace(0, QUESTION)
    result = pipeline.evidence_loop.run(nlu, {}, state.citations, trace, pipeline._emit)
    assert result.evidence == []
    assert result.reflection["source"] == "evidence_error"
    assert trace.stages[-1].status == "error"
