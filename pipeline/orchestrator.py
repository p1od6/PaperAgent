"""Seven-stage research-paper QA orchestration with bounded degradation."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

from pipeline.citations import format_references
from pipeline.client import NativeProviderClient
from pipeline.discovery import select_papers
from pipeline.memory import MEMORY_MODES, ResearchMemory
from pipeline.profile import generation_guidance, parse_profile_turn, requested_focus
from pipeline.stages import (
    CompletionClient,
    EvidenceRefinementResult,
    EvidenceRefiner,
    GenerateStage,
    GuardrailsStage,
    MemoryStage,
    NLUStage,
    ReflectStage,
    RerankStage,
    RetrieveStage,
    guardrail_intent,
    question_context,
)
from pipeline.trace import Timer, TurnTrace
from pipeline.usage import summarize_usage
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher
from retrieval.literature import ArxivSearch, paper_key

if TYPE_CHECKING:
    from agent import AgentState


STAGE_NAMES = (
    "Guardrails",
    "NLU",
    "Retrieve",
    "Rerank",
    "Reflect",
    "Generate",
    "Memory",
)
T = TypeVar("T")


def _nlu_fallback(user_message: str, *, intent: str, reason: str) -> dict[str, Any]:
    return {
        "intent": intent,
        "standalone_query": user_message.strip() or "clarify request",
        "resolved_references": [],
        "needs_retrieval": False,
        "reason": reason,
        "constraints": [],
        "comparison_targets": [],
        "source": "safe_fallback",
    }


def _reflect_route(intent: str, reason: str) -> dict[str, Any]:
    action = {
        "meta": "answer",
        "clarification": "clarify",
        "out_of_scope": "refuse",
    }.get(intent, "refuse")
    return {
        "sufficient": action == "answer",
        "action": action,
        "missing_information": "" if action == "answer" else reason,
        "rewritten_query": "",
        "reason": reason,
        "source": "deterministic_route",
    }


@dataclass
class PipelineResult:
    """User-visible result plus the evidence and trace that produced it."""

    answer: str
    citations: list[str]
    intent: str
    action: str
    evidence: list[dict[str, Any]]
    trace: TurnTrace
    references: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "citations": list(self.citations),
            "intent": self.intent,
            "action": self.action,
            "evidence": [dict(item) for item in self.evidence],
            "trace": self.trace.to_dict(),
            "references": self.references,
            "usage": self.usage,
        }


class ResearchPipeline:
    """Run one research turn and commit a coherent update to ``AgentState``."""

    def __init__(
        self,
        config: Mapping[str, Any] | RetrievalConfig | None = None,
        *,
        client: CompletionClient | None = None,
        searcher: Any | None = None,
        literature: Any | None = None,
        paper_importer: Callable | None = None,
    ):
        self.runtime_config = dict(config or {}) if isinstance(config, Mapping) else {}
        self.config = (
            config
            if isinstance(config, RetrievalConfig)
            else RetrievalConfig.from_mapping(config)
        )
        self.client = client
        self.online_enabled = self.runtime_config.get("online_enabled", False) is True
        self.literature = literature or ArxivSearch()
        self.paper_importer = paper_importer
        self.profile_store = None
        self.searcher = (
            searcher if searcher is not None else HybridSearcher(self.config)
        )
        retrieve = RetrieveStage(self.searcher)
        rerank = RerankStage(self.searcher)
        reflect = ReflectStage(client)
        self.guardrails = GuardrailsStage(client)
        self.nlu = NLUStage(client)
        self.refiner = EvidenceRefiner(
            retrieve,
            rerank,
            reflect,
            top_k=self.config.result_top_k,
            max_second_retrievals=self.config.max_second_retrievals,
        )
        self.evidence_loop = None
        self.generate = GenerateStage(client)
        self.memory_stage = MemoryStage(client)
        self.on_event = None

    def set_event_handler(self, handler: Callable[[dict[str, Any]], None]) -> None:
        """Send public progress and answer deltas to an optional UI subscriber."""
        self.on_event = handler
        self.refiner.on_event = handler
        if isinstance(self.client, NativeProviderClient):
            self.client.on_event = handler

    def _question_context(self, user_message, history, nlu, memory):
        # Active focus contains only the latest papers. The corpus registry resolves
        # older paper IDs still retained in historical facts and summaries.
        titles = {}
        if nlu.get('intent') == 'follow_up' and self.config.papers_meta_path.exists():
            titles = {paper['paper_id']: paper['title']
                      for line in self.config.papers_meta_path.read_text(encoding='utf-8').splitlines() if line.strip()
                      for paper in [json.loads(line)]}
        return question_context(user_message, history, nlu=nlu, memory=memory, paper_titles=titles)

    def _emit(self, kind, **data):
        if self.on_event is not None:
            self.on_event({"type": kind, **data})

    @classmethod
    def with_native_provider(
        cls,
        config: Mapping[str, Any],
        *,
        searcher: Any | None = None,
    ) -> ResearchPipeline:
        """Build the production pipeline against the inherited Provider registry."""
        from pipeline.evidence_loop import LocalEvidenceLoop

        client = NativeProviderClient(config)
        pipeline = cls(config, client=client, searcher=searcher)
        pipeline.evidence_loop = LocalEvidenceLoop(pipeline.searcher, client)
        return pipeline

    def _execute(
        self,
        trace: TurnTrace,
        name: str,
        stage_input: Any,
        operation: Callable[[], T],
        fallback: T,
        **metadata: Any,
    ) -> T:
        messages = {"Guardrails": "正在理解问题范围", "NLU": "正在整理问题和上下文",
                    "Generate": "正在组织回答", "Memory": "正在更新会话记忆"}
        if name in messages:
            self._emit("progress", message=messages[name])
        timer = Timer()
        try:
            with timer:
                output = operation()
        except Exception as exc:  # noqa: BLE001 - stage boundary must degrade safely
            error = f"{type(exc).__name__}: {exc}"
            trace.record(
                name,
                stage_input,
                fallback,
                timer.elapsed_ms,
                status="error",
                error=error,
                started_at=timer.started_at,
                ended_at=timer.ended_at,
                **metadata,
            )
            return fallback
        status = (
            "degraded"
            if isinstance(output, Mapping)
            and (
                output.get("source") == "safe_fallback"
                or output.get("fallback") is True
            )
            else "ok"
        )
        trace.record(
            name,
            stage_input,
            output,
            timer.elapsed_ms,
            status=status,
            started_at=timer.started_at,
            ended_at=timer.ended_at,
            **metadata,
        )
        return output

    @staticmethod
    def _mark_refinement_degradation(trace: TurnTrace, start: int) -> None:
        for stage in trace.stages[start:]:
            if (
                stage.status == "ok"
                and isinstance(stage.output, Mapping)
                and stage.output.get("source") == "safe_fallback"
            ):
                stage.status = "degraded"

    @staticmethod
    def _finish_failed_refinement_trace(
        trace: TurnTrace,
        start: int,
        result: EvidenceRefinementResult,
    ) -> None:
        if not result.attempts or result.attempts[-1].status != "error":
            return
        attempt = result.attempts[-1]
        present = {
            stage.stage
            for stage in trace.stages[start:]
            if stage.meta.get("attempt") == attempt.attempt
        }
        reason = attempt.error or "evidence refinement failed"
        for name in ("Retrieve", "Rerank", "Reflect"):
            if name not in present:
                trace.skip(name, reason).meta["attempt"] = attempt.attempt

    def _refine(
        self,
        trace: TurnTrace,
        query: str,
        sparse_query: str | None = None,
        *, context: Mapping[str, Any] | None = None,
    ) -> EvidenceRefinementResult:
        start = len(trace.stages)
        result = self.refiner.run(query, trace=trace, sparse_query=sparse_query, context=context)
        self._finish_failed_refinement_trace(trace, start, result)
        self._mark_refinement_degradation(trace, start)
        return result

    def run(self, user_message: str, state: AgentState) -> PipelineResult:
        if not isinstance(user_message, str):
            raise TypeError("user_message must be a string")
        trace = TurnTrace(state.turn_count, user_message)
        profile = {}
        if self.profile_store is not None:
            turn = parse_profile_turn(user_message)
            profile, notice, answer = turn.apply(self.profile_store)
            if notice:
                trace.record("Profile", {}, {"notice": notice}, 0.0)
            if turn.local_only:
                trace.finish("ok")
                state.turn_count += 1
                state.turn_traces.append(trace)
                return PipelineResult(answer, [], "meta", "answer", [], trace, usage=summarize_usage([]))
            user_message = turn.remaining
        history = list(state.messages)
        usage_start = len(getattr(self.client, "usage_calls", []))
        token_before = (
            int(getattr(self.client, "input_tokens", 0) or 0),
            int(getattr(self.client, "output_tokens", 0) or 0),
        )

        memory_error: str | None = None
        try:
            memory = ResearchMemory.from_dict(state.research_memory, state.memory_mode)
        except Exception as exc:  # noqa: BLE001 - corrupted persisted state is recoverable
            memory_error = (
                f"Invalid research memory was reset: {type(exc).__name__}: {exc}"
            )
            recovered_mode = (
                state.memory_mode if state.memory_mode in MEMORY_MODES else "compressed"
            )
            memory = ResearchMemory(mode=recovered_mode)
        memory_context = memory.context()
        if focus := requested_focus(profile, user_message):
            memory_context["user_declared_focus"] = focus

        guard_fallback = {
            "action": "clarify",
            "reason": "Guardrails failed before producing a safe decision",
            "source": "safe_fallback",
        }
        guard = self._execute(
            trace,
            "Guardrails",
            {"user_message": user_message, "memory": memory_context},
            lambda: self.guardrails.run(user_message, memory_context, history),
            guard_fallback,
        )

        evidence: list[dict[str, Any]] = []
        assistant_request = guard.get("assistant_request")
        intent = guardrail_intent(guard)
        if intent is not None:
            nlu = _nlu_fallback(user_message, intent=intent, reason=guard["reason"])
            if assistant_request:
                nlu.update(assistant_request=assistant_request, source="guardrails")
            for name in ("NLU", "Retrieve", "Rerank", "Reflect"):
                trace.skip(name, f"Guardrails routed request to {guard['action']}")
            reflection = _reflect_route(intent, guard["reason"])
            refinement = None
        else:
            nlu = self._execute(
                trace,
                "NLU",
                {
                    "user_message": user_message,
                    "history": history,
                    "memory": memory_context,
                    "request": guard.get("request", {}),
                },
                lambda: self.nlu.run(user_message, history, memory_context,
                                     request_scope=guard.get("request"), online_enabled=self.online_enabled),
                _nlu_fallback(
                    user_message,
                    intent="clarification",
                    reason="NLU failed before producing a safe decision",
                ),
            )
            # Source and requested actions come from the original request, never the rewrite.
            request = dict(guard.get("request", {}))
            nlu["request"] = request
            source = request.get("search_source", "unspecified")
            if source == "unspecified":
                source = "web" if self.online_enabled else "local"
            nlu["effective_source"] = source
            online_request = source in {"web", "both"} and nlu.get("request_type") == "paper_discovery"
            unavailable = ""
            if not self.online_enabled and (source in {"web", "both"} or request.get("import_requested")):
                unavailable = "当前是本地模式。请打开输入框旁的“联网模式”开关，再发送这条请求。本次没有搜索网络或下载文献。"
            elif self.online_enabled and request.get("import_requested") and self.paper_importer is None:
                unavailable = "请在网页工作台使用自动导入功能。本次没有下载或导入文献。"
            elif request.get("import_requested") and nlu.get("request_type") != "paper_discovery":
                unavailable = "请说明要下载并导入的论文或研究主题。本次没有执行导入。"
            elif self.online_enabled and source in {"web", "both"} and not online_request and request.get("search_source") != "unspecified":
                unavailable = "联网模式目前支持查找文献。请说明要查找的论文或研究主题。"
            if unavailable:
                trace.skip("Retrieve", unavailable)
                trace.skip("Rerank", "没有执行搜索")
                reflection = {"action": "unsupported", "sufficient": False,
                              "missing_information": "", "rewritten_query": "",
                              "reason": unavailable, "source": "capability"}
                trace.record("Reflect", {"request": request}, reflection, 0.0)
                refinement = None
            elif nlu.get("request_type") == "paper_discovery":
                where = {"local": "本地论文库", "web": "arXiv", "both": "本地论文库和 arXiv"}[source]
                count = request.get("result_count")
                target = f"{count} 篇相关论文" if count else "相关论文"
                plan = f"我会先在{where}查找，按标题和摘要筛选{target}"
                plan += "，再下载原文并加入论文库。" if request.get("import_requested") else "，然后列出结果。"
                self._emit("acknowledgement", text=plan)
                catalogue = self._execute(
                    trace, "Retrieve", {"query": nlu["standalone_query"], "excluded_titles": nlu["excluded_titles"],
                                        "mode": "catalogue", "search_source": source, "web_query": nlu["web_query"]},
                    lambda: self._discover(nlu, source), None,
                )
                trace.skip("Rerank", "按论文目录判断相关性，不使用段落前五名筛选")
                if catalogue is not None:
                    self._emit("progress", message=f"找到 {len(catalogue)} 篇候选论文，正在筛选相关性")
                reflection = self._execute(
                    trace, "Reflect", {"query": nlu["standalone_query"], "catalogue": catalogue},
                    lambda: select_papers(self.client,
                                          f"Original request: {user_message}\nResolved question (context): {nlu['standalone_query']}", catalogue,
                                          result_count=request.get("result_count"),
                                          search_source=source),
                    {"action": "refuse", "sufficient": False, "reason": "论文查找失败。", "source": "safe_fallback"},
                )
                selected = {match["paper_id"] for match in reflection.get("matches", [])}
                if reflection.get("source") == "catalogue":
                    self._emit("progress", message=f"已选择 {len(selected)} 篇相关论文" if selected else "筛选完成，本次没有找到匹配论文")
                evidence = [chunk for item in (catalogue or []) if item["paper_id"] in selected
                            for chunk in item["introduction_chunks"]]
                refinement = None
            elif nlu["needs_retrieval"]:
                context = self._question_context(user_message, history, nlu, memory_context)
                if self.evidence_loop is not None:
                    refinement = self.evidence_loop.run(nlu, context, state.citations, trace, self._emit)
                else:
                    # Completion-only clients also serve the offline evaluation baseline.
                    refinement = self._refine(trace, nlu["standalone_query"], nlu.get("sparse_query_en"),
                                              context=context)
                evidence = refinement.evidence
                reflection = refinement.reflection
            else:
                trace.skip("Retrieve", "NLU marked retrieval unnecessary")
                trace.skip("Rerank", "NLU marked retrieval unnecessary")
                reflection = _reflect_route(nlu["intent"], "NLU deterministic route")
                if nlu.get("knowledge_mode") == "general" and nlu["intent"] in {"new_search", "follow_up"}:
                    reflection = {"action": "answer", "sufficient": True, "reason": "General domain explanation",
                                  "missing_information": "", "rewritten_query": "", "source": "knowledge_policy"}
                trace.record(
                    "Reflect",
                    nlu,
                    reflection,
                    0.0,
                    source="deterministic_route",
                )
                refinement = None

        generated_fallback = {
            "answer": "本轮回答生成或校验失败，请用 /trace 查看原因。",
            "citations": [],
            "citation_validation": {"valid": False, "errors": ["Generate failed"]},
            "source": "safe_fallback",
            "fallback": True,
        }
        generated: dict[str, Any] = self._execute(
            trace,
            "Generate",
            {
                "user_message": user_message,
                "nlu": nlu,
                "reflection": reflection,
                "evidence_ids": [item["chunk_id"] for item in evidence],
            },
            lambda: self.generate.run(
                user_message, nlu, reflection, evidence, history=history,
                context=self._question_context(user_message, history, nlu, memory_context),
                profile_guidance=generation_guidance(profile, user_message),
            ),
            generated_fallback,
        )
        self._emit("answer_replace", text=generated["answer"])

        if (self.online_enabled and nlu.get("request", {}).get("import_requested")
                and reflection.get("source") == "catalogue" and reflection["action"] == "answer"):
            selected = {m["paper_id"] for m in reflection["matches"]}
            targets = [paper for paper in catalogue if paper["paper_id"] in selected]
            imported = self._execute(trace, "Import", {"titles": [p["title"] for p in targets]},
                                     lambda: self.paper_importer(targets),
                                     {"message": "自动导入未完成，请查看终端日志。", "status": "error"})
            generated["answer"] += "\n\n" + imported["message"]
            self._emit("answer_replace", text=generated["answer"])
            if imported.get("status") == "error":
                trace.stages[-1].status = "error"

        # The final user-visible refusal takes precedence over Reflect's provisional answer.
        final_action = "refuse" if generated.get("fallback") else reflection["action"]
        memory_reflection = {**reflection, "action": final_action}

        memory_value = self._execute(
            trace,
            "Memory",
            {"mode": memory.mode, "citations": generated.get("citations", [])},
            lambda: self.memory_stage.run(
                memory,
                user_message=user_message,
                nlu=nlu,
                evidence=evidence,
                generated=generated,
                reflect=memory_reflection,
                traceable_context=history,
                turn_number=state.turn_count + 1,
            ),
            memory.to_dict(),
        )
        if memory_error is not None:
            memory_trace = trace.stages[-1]
            if memory_trace.status == "ok":
                memory_trace.status = "degraded"
            memory_trace.error = memory_error
            memory_trace.meta["recovered_from_invalid_state"] = True

        retrieval_state: dict[str, Any]
        if nlu.get("request_type") == "paper_discovery" and reflection["action"] != "unsupported":
            retrieval_state = {
                "needs_retrieval": True, "mode": "catalogue",
                "initial_query": nlu["standalone_query"], "final_query": nlu["standalone_query"],
                "candidates": catalogue or [], "evidence": evidence,
                "attempts": [], "reflection": dict(reflection),
            }
        elif refinement is None:
            retrieval_state = {
                "needs_retrieval": False,
                "initial_query": nlu["standalone_query"],
                "final_query": nlu["standalone_query"],
                "candidates": [],
                "evidence": [],
                "attempts": [],
                "reflection": dict(reflection),
            }
        else:
            retrieval_state = {"needs_retrieval": True, **refinement.to_dict()}

        display_answer, references = format_references(
            generated["answer"], evidence, self.config.papers_meta_path,
        )
        generated["display_answer"] = display_answer
        generated["references"] = references
        citations = list(generated.get("citations", []))
        state.semantic_state = dict(nlu)
        state.retrieval_state = retrieval_state
        state.citations = citations
        state.research_memory = memory_value
        state.memory_mode = memory.mode
        state.messages.extend(
            [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": display_answer},
            ]
        )
        state.turn_count += 1
        state.total_input_tokens += max(
            0, int(getattr(self.client, "input_tokens", 0) or 0) - token_before[0]
        )
        state.total_output_tokens += max(
            0, int(getattr(self.client, "output_tokens", 0) or 0) - token_before[1]
        )
        final_status = (
            "degraded"
            if any(stage.status not in {"ok", "skipped"} for stage in trace.stages)
            else "ok"
        )
        trace.finish(final_status)
        state.turn_traces.append(trace)
        return PipelineResult(
            answer=display_answer,
            citations=citations,
            intent=nlu["intent"],
            action=final_action,
            evidence=evidence,
            trace=trace,
            references=references,
            usage=summarize_usage(self.client.usage_calls[usage_start:]) if hasattr(self.client, "usage_calls") else None,
        )

    def _discover(self, nlu, source):
        papers = []
        if source in {"local", "both"}:
            self._emit("progress", message="正在检索本地论文目录")
            papers.extend({**p, "origin": "local", "introduction_chunks":
                           [{**chunk, "origin": "local"} for chunk in p["introduction_chunks"]]}
                          for p in self.searcher.catalogue(nlu["excluded_titles"]))
        if source in {"web", "both"}:
            self._emit("progress", message="正在连接 arXiv 并检索论文")
            papers.extend(self.literature.search(nlu["web_query"], nlu["excluded_titles"]))
        unique = {}
        for paper in papers:
            unique.setdefault(paper_key(paper["title"]), paper)
        return list(unique.values())
