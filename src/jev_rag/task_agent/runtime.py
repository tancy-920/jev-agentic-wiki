"""Deep Agents harness: default offline, isolated scoped LIVE candidate; no /chat switch."""

from importlib.metadata import version

from deepagents import (
    FilesystemMiddleware,
    FilesystemPermission,
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from langchain_core.messages import HumanMessage
from langsmith import tracing_context

from jev_rag.agent.contracts import ProviderError

BUILTIN_TOOLS = frozenset({
    "ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep", "execute",
    "task", "write_todos", "compact_conversation",
})


class ProbeRuntime:
    """Do not replay interrupted checkpoints. P1 must reconcile side effects first."""

    def __init__(self, *, model, tools, checkpointer):
        if version("deepagents") != "0.7.37":
            raise ValueError("P0 requires the verified deepagents==0.7.37 environment")
        if model._llm_type != "jev-product-json-tool-adaptation-MOCK-v1":
            raise ValueError("P0 MOCK product bridge required")
        self._build(model, tools, checkpointer)

    def _build(self, model, tools, checkpointer):
        if set(model._tools) & BUILTIN_TOOLS:
            raise ValueError("task_tool_collides_with_disabled_builtin")
        register_harness_profile(model.model_name, HarnessProfile(
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
            excluded_tools=BUILTIN_TOOLS,
            excluded_middleware=frozenset({"SummarizationMiddleware"}),
        ))
        self.model = model
        with tracing_context(enabled=False):
            self.graph = create_deep_agent(
                model=model, tools=tools, subagents=[], checkpointer=checkpointer,
                system_prompt="Bounded task evaluation. Use only approved tools; stop on missing evidence.",
                middleware=[FilesystemMiddleware(
                    tools=["read_file"], tool_token_limit_before_evict=None,
                    human_message_token_limit_before_evict=None,
                )],
                permissions=[FilesystemPermission(
                    paths=["/**"], operations=["read", "write", "execute"], mode="deny")],
                name="jev-task-agent-"+model._adapter.source+"-candidate",
            )

    @property
    def config(self):
        return {"configurable": {"thread_id": self.model._task.task_id},
                "callbacks": [], "recursion_limit": 64}

    def _terminal(self, choice):
        return {"status": "completed" if choice.kind == "final" else choice.kind, "answer": choice.answer}

    def run(self, *, source_binding):
        ledger, task = self.model._ledger, self.model._task
        ledger.start(task.task_id, task.owner_id, source_binding)
        try:
            with tracing_context(enabled=False):
                self.graph.invoke({"messages": [HumanMessage(content=task.goal)]}, self.config)
            choice = self.model._choice
            if choice is None or choice.kind == "tool":
                raise ValueError("missing_terminal_choice")
            ledger.finish(task.task_id, task.owner_id, **self._terminal(choice))
        except Exception as error:
            provider = isinstance(error, ProviderError)
            source_changed = str(error) in {"frozen_candidate_binding_changed", "task_source_binding_changed"}
            api_paused = str(error) == "project_api_paused_explicit_resume_required"
            receipts = [event["data"] for event in ledger.events(task.task_id, task.owner_id)
                        if event["kind"] == "model_receipt"]
            last = receipts[-1] if receipts else (self.model._adapter.records[-1]
                    if self.model._adapter.records else {})
            output_limited = last.get("status") == "failed" and last.get("failure_category") == "output_limit"
            # The product adapter also reports malformed HTTP200 JSON through
            # ProviderError; that is content/protocol failure, not an outage.
            if ((provider and str(error) == "provider_response_failure")
                    or last.get("status") == "failed" and last.get("error") == "provider_response_failure"):
                code = last.get("http_status")
                provider = code is None or type(code) is int and (code in {401, 402, 403, 429} or code >= 500)
            ledger.finish(task.task_id, task.owner_id,
                          status="blocked" if provider or source_changed or api_paused else "failed",
                          reason="model_output_limit_exceeded" if output_limited else
                              str(error) if provider or source_changed or api_paused else "invalid_agent_or_tool_result")
        return ledger.read(task.task_id, task.owner_id)

    def checkpoint(self):
        """Reading persisted history must not execute the graph or send a request."""
        task, ledger = self.model._task, self.model._ledger
        ledger.read(task.task_id, task.owner_id)
        with tracing_context(enabled=False):
            return self.graph.get_state(self.config)


class CandidateRuntime(ProbeRuntime):
    """Explicit benchmark-only runtime; ordinary /tasks still only accepts MOCK."""

    def __init__(self, *, model, tools, checkpointer):
        from frontend.task_agent_adapter import CandidateTaskGateway
        if (version("deepagents") != "0.7.37"
                or model._llm_type != "jev-product-json-tool-adaptation-LIVE-v1"
                or not isinstance(model._gateway, CandidateTaskGateway)):
            raise ValueError("explicit_candidate_live_gateway_required")
        self._build(model, tools, checkpointer)
