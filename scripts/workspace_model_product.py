"""Route a local owner's public dialogue submission to the bounded live runner."""

import json
import re
from threading import Lock

from frontend.workspace_briefs import brief_binding
from frontend.workspace_evidence import WorkspaceEvidence
from frontend.workspace_jev import JevDiagramChoice, JevFlowChoice, JevFlowPilotChoice, direct_action_for, run_with_jev_diagram
from frontend.workspace_planning import ANSWER_POLICY_SHA256, POLICY_SHA256
from jev_rag.agent.contracts import ProviderError
from jev_rag.task_agent.execution_policy import require_live_enabled
from jev_rag.task_agent.live_candidate import file_hash
from jev_rag.task_agent.repository import fingerprint
from scripts.benchmark_live_task_agent import write_json
from scripts.workspace_model_benchmark import DIRECTORY, DESTINATION, build_plan, open_live

RELEASE = f"{DIRECTORY}/desktop-release.json"
REVIEWED_FILES = ("frontend/workspace_planning.py", "frontend/workspace_evidence.py", "frontend/workspace_briefs.py",
                  "src/jev_rag/llm/adapter.py")


class PublicWorkspaceModel:
    def __init__(self, root, *, evidence=None, jev_flow_advisor=None, jev_diagram_advisor=None, jev_flow_pilot=False):
        self.root = root
        self.evidence = evidence if evidence is not None else WorkspaceEvidence(root)
        self.lock = Lock()
        self.answer_cache = {}
        self.activity = None
        # The host supplies the scoped advisor and enforces its provider permit.
        self.jev_flow_advisor = jev_flow_advisor
        self.jev_diagram_advisor = jev_diagram_advisor
        if jev_flow_advisor is not None and jev_diagram_advisor is not None:
            raise ValueError("one_scoped_jev_advisor_required")
        if jev_flow_pilot and jev_diagram_advisor is None:
            raise ValueError("jev_flow_pilot_requires_three_option_advisor")
        self.jev_flow_pilot = jev_flow_pilot
        self.check_release()

    def check_release(self):
        release = json.loads((self.root / RELEASE).read_bytes())
        if (release.get("type") != "LOCAL_PUBLIC_WORKSPACE_MODEL_RELEASE"
                or release.get("planning_policy") != POLICY_SHA256
                or release.get("answer_policy") != ANSWER_POLICY_SHA256
                or release.get("public_corpus") != self.evidence.binding
                or release.get("reviewed_files") != {name: file_hash(self.root / name) for name in REVIEWED_FILES}):
            raise ValueError("workspace_model_release_outdated")
        runs_root = self.root / "results/reports/live_study"
        accepted = release.get("acceptance_receipt", "")
        if not isinstance(accepted, str) or not re.fullmatch(r"workspace-model-[0-9a-f-]{36}\.json", accepted):
            raise ValueError("workspace_model_release_missing_acceptance")
        receipt = json.loads((runs_root / accepted).read_bytes())
        if (receipt.get("mode") != "LIVE" or receipt.get("status") != "closed"
                or release.get("acceptance_receipt_sha256") != file_hash(runs_root / accepted)):
            raise ValueError("workspace_model_release_missing_acceptance")
        tasks = {row["task"] for row in receipt.get("calls", []) if row.get("status") == "completed"}
        if receipt.get("type") == "WORKSPACE_MODEL_REVIEW_RESUME":
            prior_name = receipt.get("prior_receipt", "")
            if (not re.fullmatch(r"workspace-model-[0-9a-f-]{36}\.json", prior_name)
                    or receipt.get("prior_sha256") != file_hash(runs_root / prior_name)
                    or not receipt.get("accepted_claims") or receipt.get("answer_policy") != ANSWER_POLICY_SHA256):
                raise ValueError("workspace_model_release_missing_acceptance")
            prior = json.loads((runs_root / prior_name).read_bytes())
            if prior.get("mode") != "LIVE":
                raise ValueError("workspace_model_release_missing_acceptance")
            tasks.update(row["task"] for row in prior.get("calls", []) if row.get("status") == "completed")
        if not {"workspace_intent", "workspace_synthesis", "workspace_answer_review"} <= tasks:
            raise ValueError("workspace_model_release_missing_acceptance")
        briefs = getattr(self.evidence, "briefs", {})
        if briefs:
            brief_run = release.get("brief_acceptance_receipt", "")
            if not isinstance(brief_run, str) or not re.fullmatch(r"workspace-model-[0-9a-f-]{36}\.json", brief_run):
                raise ValueError("workspace_model_release_missing_brief_acceptance")
            brief_path = runs_root / brief_run
            result = json.loads(brief_path.read_bytes())
            calls = result.get("calls", [])
            observations = result.get("answer_observations", [])
            if (release.get("brief_acceptance_receipt_sha256") != file_hash(brief_path)
                    or result.get("mode") != "LIVE" or result.get("status") != "closed"
                    or result.get("used_provider_calls") != 1 or len(calls) != 1
                    or calls[0].get("task") != "workspace_intent" or calls[0].get("status") != "completed"
                    or calls[0].get("policy_hash") != POLICY_SHA256
                    or not any(row.get("stage") == "local_brief" and row["value"].get("topic") in briefs
                               and row["value"].get("catalog_sha256") == brief_binding(briefs) for row in observations)):
                raise ValueError("workspace_model_release_missing_brief_acceptance")
        require_live_enabled(self.root, provider=DESTINATION["provider"])
        return file_hash(self.root / RELEASE)

    def progress_for(self, owner, request_id):
        activity = self.activity
        if activity and activity[0] == (owner, request_id):
            return {"stages": activity[1], "sources": activity[2]}
        return {"stages": (), "sources": ()}

    def run(self, agent, *, module, prompt, request_id, public_input, owner):
        if not public_input or request_id is None:
            return {"kind": "message", "model_state": "blocked", "text": "请用「发送公开问题」提交问题。"}
        if not self.lock.acquire(blocking=False):
            return {"kind": "message", "model_state": "blocked", "text": "另一个公开问题正在处理。"}
        turn = (owner, request_id)
        self.activity = (turn, ("prepare",), ())

        def report(stage):
            # Only this turn writes; readers see an immutable snapshot without waiting for the model.
            _, stages, sources = self.activity
            self.activity = (turn, (*stages, stage), sources)

        def report_sources(sources):
            self.activity = (turn, self.activity[1], tuple(sources))

        try:
            release_sha256 = self.check_release()
            identifier = str(request_id)
            directory = self.root / DIRECTORY / identifier
            directory.mkdir(parents=True, exist_ok=False)

            def full_turn():
                plan_path = directory / "plan.json"
                plan = build_plan(self.root, identifier, [(module, prompt)],
                                  graph_available=agent.graph_available, evidence=self.evidence)
                write_json(plan_path, plan)
                registration = {"type": "LOCAL_PUBLIC_WORKSPACE_DIALOGUE_TURN", "bundle_id": identifier,
                                "plan_sha256": file_hash(plan_path), "release_sha256": release_sha256}
                write_json(directory / "public-turn.json", registration)
                with open_live(self.root, identifier, identifier, graph_available=agent.graph_available,
                               public_model=self, report_progress=report, report_sources=report_sources) as planner:
                    return agent.model_turn(prompt, module=module, planner=planner, report_progress=report)

            advisor = self.jev_diagram_advisor if self.jev_diagram_advisor is not None else self.jev_flow_advisor
            if advisor is None or module != "workbench":
                return full_turn()
            choice = advisor(prompt=prompt, request_id=request_id)
            if choice is not None:
                flow_only = self.jev_diagram_advisor is None
                schema = JevFlowChoice if flow_only else JevDiagramChoice
                choice = schema.model_validate(choice)
                if self.jev_flow_pilot:
                    choice = JevFlowPilotChoice.model_validate(choice.model_dump())
                filename = "jev-flow-choice.json" if flow_only else "jev-diagram-choice.json"
                write_json(directory / filename, {"question_sha256": fingerprint(prompt),
                           "decision": choice.model_dump(mode="json", by_alias=True),
                           "minimum_scores": {"flow": choice.flow_minimum_score,
                                              "comparison": choice.comparison_minimum_score},
                           "direct": direct_action_for(prompt, choice) is not None})
            return run_with_jev_diagram(agent, prompt, module=module, choice=choice, full_turn=full_turn,
                                        mode="JEV", report_progress=report)
        except FileExistsError:
            return {"kind": "message", "model_state": "blocked", "text": "这条提交已经处理过。"}
        except (OSError, ValueError, ProviderError):
            return {"kind": "message", "model_state": "blocked",
                    "text": "当前无法启动公开问答，请检查模型服务或项目执行状态。"}
        finally:
            self.activity = None
            self.lock.release()
