"""Source-bound diagram specialist invoked by the bounded task-agent loop."""

import hashlib
import json
from types import SimpleNamespace
from typing import Literal

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field, PrivateAttr, ValidationError

from frontend.answering import CALL_BOUNDARY_AUDIT, CALL_BOUNDARY_GUIDANCE, CITATION_AUDIT_POLICY
from frontend.task_agent_adapter import ControlledTaskTool, ProductTaskChatModel
from frontend.task_mechanism_tools import mechanism_tools
from jev_rag.llm.structured import parse_json
from jev_rag.task_agent.contracts import AgentChoice, ClosedModel, ToolObservation
from jev_rag.task_agent.generation import (
    GraphNodes,
    endpoint_choices,
    expand_indexed_structure,
    expand_source_references,
    flow_example_notes,
    source_aliases,
    source_excerpt_payload,
    structure_sections,
)
from jev_rag.task_agent.mechanisms import (
    GLOBAL_TARGETS,
    GroundedText,
    MechanismSpec,
    SemanticPrediction,
    SemanticReport,
    TargetVerdict,
    check_integrity,
    compact_review_payload,
    require_semantic_acceptance,
    review_payload,
    review_unit_references,
    verification_units,
)
from jev_rag.task_agent.rendering import COMPARISON_PRESENTATION, MATRIX_PRESENTATION
from jev_rag.task_agent.review_budget import MAX_BATCH, PREFERRED_BATCH, SOURCE_REVIEW_SIX_WIRE, plan_review

GENERATION_POLICY = (
    "Build a compact source-mapped structure for the original goal from the supplied evidence. "
    "Choose the technical content yourself. Host code owns identity, revision and structure kind. "
    "Use the original goal's language for prose, retaining source technical names and symbols. "
    "Ports are ordered arrays of grounded labels. An edge's "
    "node/port references are zero-based array indices; source_port selects an output and "
    "target_port selects an input. Host code assigns canonical identifiers. "
    "The host template owns stage grouping. Keep all required technical scope and constraints "
    "in variant, conditions and summary; use the fields offered by this concise tool. "
    "Follow the supplied host presentation contract for matrix row/column roles and symbolic "
    "labels. Use the symbolic count requested by the original goal. "
    "For template-owned matrix axis labels select their evidence sources only. "
    "Display axes do not declare how operand tensors are stored. "
    "Describe directions using named source/target roles and declared indices. Tie geometric "
    "directions to an explicit layout. Distinguish the direction an operation reads from the "
    "direction information is transmitted. "
    "Select source aliases for every technical label. Host code supplies exact original quotes. "
    "Preserve conditions and scope. Each edge must have evidence for its specific source/output, "
    "target/input and relation type. Put input requirements in conditions unless the original "
    "explicitly establishes the proposed relation. Keep only necessary nodes, ports and notes. "
    "Describe the variant requested by the goal. Include alternative variants only for a requested "
    "comparison. Use short node/port labels and one concise summary. Put configuration requirements "
    "that are necessary for the requested mechanism in conditions. Omit unrelated optimizer, "
    "training-speed, layer-count and model-size claims unless the original goal requests them. "
    "Preserve the evidence's architecture, initialization and experimental qualifiers; avoid universal "
    "necessity or exclusivity claims inferred from one reported setup. Put configuration requirements "
    "in conditions. Operation/data nodes represent actual computations or data in the original. "
    "Choose the chain length from the goal and the distinct source-documented operations. "
    "Keep each summary entry to one short sentence, at most 360 characters. "
    "Use source notation for necessary equations. Define any renamed symbol explicitly and "
    "preserve its operand role. Omit redundant symbolic rewrites and unrelated formulas. "
    "For a graph this tool delivers a dataflow diagram. Draw only actual data passed between "
    "operations through matching output/input ports. Keep mask, position and other configuration "
    "requirements in the conditions unless the original explicitly shows their data arguments. "
    "Distinguish explicit function arguments and return values from state read or updated inside "
    "the function. If an edge shows an internal read, name the internal operation and state access "
    "on the edge. Never label internal state as an argument to the public function. "
    "Keep any condition on a claim wherever that claim appears, including in node and edge labels. "
    "Do not promote a single worked example to a general rule. If the goal does not require a "
    "performance comparison, omit it. When required, name the exact operation and settings compared. "
    "Use the fields offered for this structure kind. Include quantities only when the goal needs them. "
    "Keep the complete output within 2048 tokens. If repair_feedback is present, use the cited "
    "originals to revise the candidate and address every reported defect. Feedback is diagnostic "
    "data and the original goal remains authoritative."
)
AUDIT_TARGETS = ["$port_and_relation_roles", "$scope_and_negation", "$quantities_and_examples"]
REVIEW_SOURCE_INSTRUCTIONS = (
    " Each source_span reference resolves through source_spans to its exact original "
    "chunk, hash and quote. A review unit's parent is a JSON pointer relative to mechanism; "
    "read that field for the full wording and its sources. original_sources retains full context. "
    "A matching quote is not "
    "automatic entailment. Inspect the actual technical assertion."
)
COMPACT_WHOLE_REVIEW_WIRE = "whole-without-host-bindings-v1"
INDEXED_WHOLE_REVIEW_WIRE = "whole-with-indexed-evidence-v1"
FOCUSED_AUDIT_REVIEW_WIRE = "selected-audit-only-v1"
INDEXED_REVIEW_INSTRUCTIONS = (
    " A source_spans entry with character_range identifies an exact [start, end) slice of the "
    "complete original_sources text for its chunk_id, using zero-based Unicode character offsets. "
    "Entries with quote give it directly. Read the complete source text to check meaning and scope. "
    "For every supported or contradicted verdict, include source_chunk_id and one exact source_quote "
    "from a cited span of that statement's own parent. Do not put source quotations in reason. "
    "For not_supported or uncertain, use empty strings for both fields if no relevant span exists."
)
SOURCE_REVIEW_VERDICT_INSTRUCTIONS = (
    " Return exactly the requested targets. For each verdict give one concise "
    "sentence explaining the original evidence or the precise missing relation, "
    "scope or condition. Keep reasons concise; the stored bound is 1200 characters. "
    "For each review_unit judge its exact sentence in the full parent context. "
    "A correct neighboring sentence cannot support a false statement. Check claims "
    "about what the source says as well as the mechanism itself. "
    "Use not_supported, contradicted or uncertain when appropriate."
)
FOCUSED_AUDIT_REVIEW_INSTRUCTIONS = (
    "Issue one verdict for the single requested counterexample target. Use audit_focus to decide "
    "what to check. Scan all displayed claims for that focus, then check the relevant claims "
    "against their cited originals. If the focus has no relevant claims, say why in one sentence. "
    "Do not redo the already separate source, whole-diagram or other counterexample checks. "
    "Return the JSON verdict directly with one short, concrete evidence reason. "
    "Apply review_policy and citation_audit_policy within audit_focus only. Return uncertain "
    "if evidence cannot settle a relevant claim."
)
METADATA_POLICY = (
    "Return source-mapped metadata for the requested dataflow in the goal's language. "
    "Use only the supplied evidence and cite source aliases in every field. "
    "Use a short topic and put the paper or implementation scope in variant. "
    "State the mechanism in one or two short summary entries. Put prerequisite requirements "
    "in conditions, with the operation and scenario they apply to. The answer displays these "
    "conditions alongside the summary, so do not repeat them as unqualified summary claims. "
    "If an example is needed, keep it within the condition it illustrates and name its input size. "
    "Omit unrequested performance claims and unrelated variants. Return the JSON directly."
    + CALL_BOUNDARY_GUIDANCE
)
GRAPH_SECTION_POLICY = {
    "nodes": (
        "List the source-documented operations needed to understand the goal. "
        "For a full workflow, show the entry inputs, each material transformation, "
        "any required branch or state handoff, and the result. Explain what changes "
        "across each step with short roles and values. Do not collapse distinct "
        "transformations into an opaque component label. For an explicitly narrow goal, "
        "include only the operations needed for the requested segment. "
        "When the source shows calls, copy their names and use their explicit argument and result names "
        "as ordered ports. For other operations show their documented inputs and outputs. "
        "Every port names a value carried by the operation. Put visibility, reachability and other "
        "capabilities in metadata, and omit unused output ports unless a documented result is requested. "
        "Include an internal-state port only on a separately shown operation that directly accesses it. "
        "Leave conditions in the provided description unless they are explicit parameters of a shown call. "
        "Give each node and port a short label in the goal's language, with the supporting source alias. "
        "Return only nodes whose data can be linked. The next stage builds edges. Return JSON directly."
    ),
    "edges": (
        "Return only the necessary actual data edges. Use the goal's language. Select zero-based "
        "node and port indices only from endpoint_choices. The source is an output and the "
        "target is an input. Do not recreate or renumber nodes or ports. Use short labels and "
        "cite source aliases for the specific connection. If showing an internal read, name the "
        "internal operation and state access. Never label internal state as an explicit function "
        "argument. When one operation's return value feeds another, name the return value directly. "
        "Do not turn a configuration requirement into a dataflow edge. Connect every supplied node "
        "with a supported edge, or return no edges if the supplied nodes cannot form a sound flow. "
        "Return the JSON directly and concisely."
    ),
}
FLOW_METADATA_SCOPE = (
    " Use the variant for source scope, the nodes and edges for who passes what to whom, "
    "and the summary only for a requested behaviour that the arrows do not convey. "
    "Use conditions only for distinct prerequisites or limits that are necessary to the goal; "
    "set conditions to [] if the variant and graph already carry the full scope. "
    "For a full workflow, explain why the displayed handoff or transformation matters "
    "and keep source-supported prerequisites that help a reader interpret it. "
    "Keep the source's scope and do not invent missing stages. "
    "Omit incidental comments about what the source does not specify unless that is asked."
)
FLOW_SCOPE_REVIEW = (
    " For $conditions_and_coverage and $whole_answer, check that the arrows and visible text together "
    "answer all requested parts. Preserve every qualifier that changes interpretation, wherever it is "
    "stated. An empty conditions list is valid when the variant and graph carry the full scope. "
    "Check each clause, including incidental comments about missing details. Mark an unrequested "
    "claim or a fabricated prerequisite not_supported even if other parts answer the goal."
)
FLOW_TEACHING_REVIEW = (
    " For $conditions_and_coverage and $whole_answer on a full workflow, check the first input, "
    "each material intermediate transformation or state handoff, and the final result. A chain of "
    "component names is insufficient if the reader cannot follow what changes or how it reaches "
    "the next operation. Identify a specific missing stage in the reason. Apply the narrower "
    "range when the user explicitly requests one."
)
FLOW_EXAMPLE_POLICY = (
    " Use reading_notes for at most one short worked example, in the original goal's language. "
    "When the supplied evidence supports an example that helps explain the requested mechanism, "
    "label it as an example, state the concrete input or source setting, and show the relevant "
    "transformation and result. Cite exact source aliases for its premises and preserve the "
    "example's scope. Indicate a derivation when you use arithmetic on stated values. "
    "Leave reading_notes empty or omit it if the evidence cannot support a useful example, "
    "or the original goal excludes examples. The graph and summary still explain the general rule."
)
FLOW_EXAMPLE_REVIEW = (
    " For $whole_answer and $conditions_and_coverage, reject a missing worked example when the "
    "original goal requests one. For any example shown, check its input or concrete setting, "
    "transformation and result against the evidence. Check any arithmetic and distinguish "
    "derived values from reported facts. An example cannot substitute for the mechanism or change its scope."
)
EVIDENCE_COVERAGE_TARGET = "$goal_evidence"
EVIDENCE_COVERAGE_POLICY = (
    "Judge whether the exact extracts suffice to answer the original goal. The verdict is about "
    "answerability, not whether the answer to a question is yes. For whether, yes/no, and either/or "
    "questions, an explicit negative answer or different answers for the compared items is supported "
    "if the extracts settle every requested item. For example, if asked whether both A and B use X, "
    "and the extracts say A uses X and B does not, mark supported. "
    "Match the requested comparisons, settings, example inputs, and measurement conditions. "
    "A passage about the same topic or an experiment under different conditions is insufficient. "
    "Use only the extracts. Return not_supported for missing required evidence, contradicted if "
    "an asserted premise makes the requested task impossible as stated, and uncertain if the evidence is ambiguous. "
    "Give one short reason in the original goal's language. When blocked, name the requested step, "
    "setting, measurement or premise that the extracts do not settle. Do not draft any diagram or answer."
)
TABLE_POLICY = (
    "Use the original goal to select the rows and what each row compares. Include each requested "
    "comparison and the conditions needed to interpret it. For an explicitly limited comparison, "
    "omit example values and implementation details unless they answer the question or qualify its "
    "answer. Remove those details even when they occur inside a requested clause. Keep quantities, "
    "symbols and units needed to identify or measure the requested result. In a teaching comparison, "
    "name the transformation in plain language before or alongside its symbol when the source defines it. "
    "Cite the definition as well as the formula if each comes from a separate passage. When order matters, "
    "distinguish an operation on the next step's input from one on the current step's output. "
    "For a ratio or percentage name what it is measured over. Preserve the distinction between "
    "the probability of choosing an outcome for each item, the share of items with that outcome, "
    "and a fraction of one item's contents. Apply the same scope in each row and the summary. "
    "Avoid blanket claims across a whole stack. Use a short topic naming the concept, not the question. "
    "Use variant for the source or model variant. Keep conditions empty unless a separate shared "
    "prerequisite changes or limits the answer; a background fact is not a prerequisite. Do not repeat "
    "the requested comparison or the same scope in each field. Let the row name identify the comparison "
    "case and put the result in mechanism. A plain name inherits the mechanism's source references. "
    "Use a grounded name object with its own source references when those sources differ. "
    "Use a row condition only for a distinct qualification not already "
    "stated in that row or common scope. Otherwise set it to null; do not fill it with the row name or a "
    "restatement. Give a single short summary of the requested relationship already stated in the rows. "
    "End the summary there. Omit a second conclusion or broader characterization, even if the source "
    "supports it. Use the goal's language and cite source aliases "
    "for every technical field. Return one compact JSON table."
)
TABLE_SCOPE_REVIEW = (
    " For $whole_answer, judge scope as well as source support. Check each clause in the "
    "summary, conditions and cells. If a substantive assertion can be removed while retaining "
    "every requested comparison and necessary qualification, use not_supported and identify "
    "that assertion in the reason, even when the cited passage supports it. For percentages, "
    "check what each cell uses as the denominator. A correct summary does not excuse a row that "
    "changes the population or treats an event's probability as a fraction of one item. "
    "An empty row condition does not require a separate claim. Check that any qualification needed for "
    "that row is still explicit in its mechanism or in the common conditions. Do not infer missing qualifiers. "
    "Check every common condition clause for necessity: if removing it changes neither the answer nor "
    "when the answer applies, and the user did not ask for it, reject that clause even if it describes "
    "the same mechanism. A definition or an implementation detail in a conditions field is still subject "
    "to the requested scope. Do not count a correct answer elsewhere as support for an extra clause."
)
MATRIX_POLICY = (
    "Return one compact JSON visibility matrix in the goal's language. Use the position count in the "
    "goal and follow the presentation contract. Row and column labels belong to the host, so return "
    "only their source aliases. Determine each cell from the actual query/key rule for the requested "
    "attention variant. State the direction in sequence indices and include the relevant scope. "
    "Include only one short summary and the necessary condition. Cite every technical field. "
    "Return the JSON directly."
)
AUDIT_CRITERIA = {
    "$port_and_relation_roles": (
        "Audit only operation/input/output and relation roles. Each operation must actually produce "
        "its outputs; every edge must connect compatible actual output/input roles supported by "
        "the source. Inspect every port, including terminal outputs with no outgoing edge. "
        "A capability or visibility rule may be true as a description but cannot pass as an output value. "
        "Check function arguments, return values and internal state reads against the "
        "source independently. For tables or matrices inspect declared comparison/query/key roles, without "
        "requiring graph ports. Distinguish display axes from operand tensor coordinates."
    ),
    "$scope_and_negation": (
        "Audit only variant boundaries, conditions, defaults, quantifiers, negation and directional "
        "reference frames across all displayed text. Preserve version, padding, initialization and "
        "experimental qualifiers; reject universal necessity/exclusivity inferred from a setup. "
        "Distinguish reading from information transmission. Configuration may be stated in text."
    ),
    "$quantities_and_examples": (
        "Audit only quantities, examples, units, dimensions and equations. Every derivation needs "
        "all premises; symbols must be defined or match their source roles. Do not silently repair "
        "ambiguous renaming. Illustration counts may come from the goal; they are not measurements. "
        "A worked example must be labelled with its input size and cannot replace the general rule. "
        "A performance bound must refer to the same operation and comparison as the original. "
        "Concrete values are required only when the goal requests them."
    ),
}


class NoArguments(ClosedModel):
    pass


class DiagramAgentChoice(ClosedModel):
    action: Literal["read_evidence", "build_diagram", "final"]
    artifact_ids: list[str] = Field(max_length=2)


def parse_review(raw, targets):
    prediction = SemanticPrediction.model_validate(parse_json(raw))
    if (len(prediction.checks) != len(targets)
            or {check.target for check in prediction.checks} != set(targets)):
        raise ValueError("diagram_verifier_target_coverage_failed")
    return prediction


class GoalEvidenceVerdict(ClosedModel):
    verdict: Literal["supported", "not_supported", "contradicted", "uncertain"]
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    reason: str = Field(min_length=1, max_length=1200)


def parse_goal_evidence(raw, *, allow_legacy=False):
    value = parse_json(raw)
    if allow_legacy and isinstance(value, dict) and "checks" in value:
        return parse_review(raw, [EVIDENCE_COVERAGE_TARGET])
    verdict = GoalEvidenceVerdict.model_validate(value)
    return SemanticPrediction(checks=[TargetVerdict(target=EVIDENCE_COVERAGE_TARGET, **verdict.model_dump())])


class SourceStatementVerdict(TargetVerdict):
    source_chunk_id: str = Field(max_length=200)
    source_quote: str = Field(max_length=300)


class SourceStatementPrediction(ClosedModel):
    checks: list[SourceStatementVerdict] = Field(min_length=1, max_length=100)


def parse_source_statement_review(raw, targets, payload):
    result = SourceStatementPrediction.model_validate(parse_json(raw))
    if len(result.checks) != len(targets) or {check.target for check in result.checks} != set(targets):
        raise ValueError("diagram_verifier_target_coverage_failed")
    parent_by_target = {unit["target"]: unit["parent"] for unit in payload["review_units"]}
    mechanism_targets = MechanismSpec.model_validate(payload["mechanism"]).targets()
    proof = []
    for check in result.checks:
        parents = mechanism_targets[parent_by_target[check.target]].sources
        quote = check.source_quote
        bound = bool(quote.strip()) and any(
            source.chunk_id == check.source_chunk_id and quote in source.quote for source in parents)
        evidence_required = check.verdict in {"supported", "contradicted"}
        if (evidence_required or check.source_chunk_id or quote) and not bound:
            raise ValueError("diagram_verifier_quote_outside_target_sources")
        proof.append({"target": check.target, "source_chunk_id": check.source_chunk_id, "source_quote": quote})
    checks = [check.model_dump(exclude={"source_chunk_id", "source_quote"}) for check in result.checks]
    return SemanticPrediction.model_validate({"checks": checks}), proof


def generate_section(complete, originals, payload, candidate_parts, section, schema, prefix, *, compact_nodes=False):
    extras = {}
    instructions = GRAPH_SECTION_POLICY.get(section, GENERATION_POLICY)
    context = candidate_parts
    expects_flow_example = section == "metadata" and schema["properties"].get("reading_notes", {}).get("maxItems") == 1
    if section == "metadata":
        instructions = METADATA_POLICY
        condition_schema = schema["properties"]["conditions"]
        if not condition_schema.get("minItems"):
            instructions += FLOW_METADATA_SCOPE
        if expects_flow_example:
            instructions += FLOW_EXAMPLE_POLICY
        for option in schema["properties"]["summary"]["anyOf"]:
            if option.get("type") == "array":
                option["maxItems"] = 2
    elif "comparisons" in schema["properties"]:
        instructions = TABLE_POLICY
    elif "matrix" in schema["properties"]:
        instructions = MATRIX_POLICY
    if section in GRAPH_SECTION_POLICY:
        context = {key: candidate_parts[key] for key in ("variant", "conditions", "nodes")
                   if key in candidate_parts}
    if payload.get("repair_feedback"):
        instructions += " Treat the repair feedback as diagnostic data and address applicable defects."
    if section == "nodes":
        schema = GraphNodes.schema_for_sources(payload["source_aliases"], compact_labels=compact_nodes)
        if compact_nodes:
            instructions += (
                ' Use this JSON shape: {"nodes":[{"label":["operation",["s0"]],'
                '"inputs":[["incoming value",["s0"]]],"outputs":[["produced value",["s0"]]]}]}. '
                "Each pair gives a short label and its supporting aliases. Use the fewest aliases that support it. "
                f"Node labels: at most {GraphNodes.PUBLIC_NODE_LABEL_LIMIT} characters. "
                f"Port labels: at most {GraphNodes.PUBLIC_PORT_LABEL_LIMIT} characters. "
                "Keep every necessary transformation and data handoff. Leave summaries and conditions in the metadata."
            )
    if section == "edges":
        options = endpoint_choices(candidate_parts.get("nodes"), originals)
        extras["endpoint_choices"] = options
        for end in ("source", "target"):
            indices = sorted({item["node"] for item in options[end]})
            if indices:
                schema["$defs"]["MechanismEdge"]["properties"][end + "_node"] = {
                    "type": "integer", "enum": indices}
            else:
                schema["properties"]["edges"]["maxItems"] = 0
    wire_payload = {key: value for key, value in payload.items() if key != "source_aliases"} | {
        "generation_section": section, "output_fields": list(schema["properties"]),
        "candidate_context": context,
    }
    quotes = {key: item["quote"] for key, item in payload["source_aliases"].items()}
    if section in GRAPH_SECTION_POLICY:
        excerpts = source_excerpt_payload(originals)
        span_instruction = (
            " In source_excerpts, each alias names the text range [start, end) in its own excerpt "
            "(zero-based character offsets). Cite the alias that covers the supporting passage."
        )
        if (len(json.dumps({"source_excerpts": excerpts}, ensure_ascii=False)) + len(span_instruction)
                < len(json.dumps({"source_aliases": quotes}, ensure_ascii=False))):
            wire_payload["source_excerpts"] = excerpts
            instructions += span_instruction
        else:
            wire_payload["source_aliases"] = quotes
    else:
        wire_payload["source_aliases"] = quotes
    raw = complete(prefix + "_" + section + "_generation", instructions, wire_payload | extras, schema)
    try:
        value = parse_json(raw)
    except ValueError as error:
        raise ValueError("diagram_wire_json_invalid " + str(error)[:500]) from error
    if not isinstance(value, dict) or set(value) - set(schema["properties"]):
        raise ValueError("diagram_wire_unknown_field")
    if section == "nodes":
        nodes = GraphNodes.model_validate_json(raw)
        if compact_nodes:
            nodes.require_compact_labels()
        value = nodes.expand()
        endpoint_choices(value["nodes"], originals)
    if section == "metadata" and isinstance(value.get("summary"), list) and len(value["summary"]) > 2:
        raise ValueError("diagram_wire_summary_exceeds_section_limit")
    if expects_flow_example:
        for note in expand_source_references(flow_example_notes(value), originals):
            GroundedText.model_validate(note)
    return value, raw


def require_wired_nodes(spec):
    connected = {node for edge in spec.edges for node in (edge.source_node, edge.target_node)}
    if any(node.node_id not in connected for node in spec.nodes):
        raise ValueError("diagram_candidate_unconnected_node")


def source_review_request(review, units, targets, part, *, allow_flow_example=False):
    instructions = review["review_policy"] + SOURCE_REVIEW_VERDICT_INSTRUCTIONS
    if part == "whole":
        kind = review["mechanism"]["kind"]
        instructions += {"comparison": TABLE_SCOPE_REVIEW, "flow": FLOW_SCOPE_REVIEW}.get(
            kind, "")
        if kind in {"flow", "cache"}:
            instructions += FLOW_TEACHING_REVIEW
        if kind == "flow" and allow_flow_example:
            instructions += FLOW_EXAMPLE_REVIEW
    return (instructions,
            review | {"targets": targets, "review_part": part,
                      "review_units": review_unit_references(units, targets)})


class DiagramWorkflow:
    """Dataflow/table/matrix tool with shared budgets and one complete repair."""

    def __init__(self, *, repository, task, artifacts, originals, kind, complete,
                 source_binding, record, model, verification_complete=None,
                 compact_whole_review=False, focused_audit_review=False, allow_verification_format_repair=True,
                 documented_chain=None, source_review_wire=None, check_goal_evidence=False,
                 indexed_whole_review=False, compact_nodes=False, source_review_batch_cap=MAX_BATCH,
                 allow_flow_example=False):
        self.repository, self.task, self.artifacts = repository, task, artifacts
        self.originals, self.kind, self.complete = originals, kind, complete
        self.verification_complete = verification_complete or complete
        self.compact_whole_review = compact_whole_review
        self.indexed_whole_review = indexed_whole_review
        self.compact_nodes = compact_nodes
        self.allow_flow_example = allow_flow_example
        self.source_review_batch_cap = source_review_batch_cap
        self.focused_audit_review = focused_audit_review
        self.allow_verification_format_repair = allow_verification_format_repair
        self.documented_chain = documented_chain
        if source_review_wire not in (None, SOURCE_REVIEW_SIX_WIRE):
            raise ValueError("unknown_diagram_source_review_profile")
        self.source_review_wire = source_review_wire
        self.check_goal_evidence = check_goal_evidence
        self.source_binding, self.record = source_binding, record
        self.model = model
        self.edge_kinds = ("data",) if kind in {"flow", "cache"} else None
        self.evidence_read = False
        self.build_started = False
        self.artifact_ids = []
        self.reviews = {}
        self.failures = []
        self.last_result = None
        self.delivery_text = {}
        self.saved_source_reviews = {}

    def current(self):
        self.repository.check(self.task.task_id, self.task.owner_id)
        row = self.repository.read(self.task.task_id, self.task.owner_id)
        if self.source_binding() != row.source_binding:
            raise ValueError("task_source_binding_changed")
        return row

    def tools(self):
        return [ControlledTaskTool("read_evidence", "Read this task's approved original evidence.",
                                  NoArguments, self.read_evidence, counter="retrievals"),
                ControlledTaskTool("build_diagram", "Generate, independently check and render a dataflow diagram, comparison or matrix. "
                                  "One build with at most one complete content repair.", NoArguments,
                                  self.build_diagram, effect="task_artifact")]

    def read_evidence(self):
        self.current()
        if self.build_started and self.last_result is not None:
            return self.last_result
        observation = ToolObservation(status="ok", result={
            "kind": "original_source_excerpts", "partial": False,
            "original_goal": self.task.goal, "structure_kind": self.kind,
            "source_aliases": source_aliases(self.originals)},
            source_refs=[item["chunk_id"] for item in self.originals], next_actions=["build_diagram"])
        if len(observation.model_dump_json()) > 16000:
            raise ValueError("diagram_evidence_requires_smaller_scope")
        if self.check_goal_evidence and not self.evidence_read:
            raw = self._call("diagram_goal_evidence", EVIDENCE_COVERAGE_POLICY, {
                "check": "goal_evidence", "original_goal": self.task.goal,
                "original_sources": self.originals,
            }, GoalEvidenceVerdict.model_json_schema())
            try:
                coverage = parse_goal_evidence(raw)
            except ValueError:
                self.build_started = True
                self.last_result = ToolObservation(status="error", result={"delivery": "not_accepted"},
                                                   error_code="diagram_goal_evidence_response_invalid")
                return self.last_result
            self.record("diagram_goal_evidence-prediction", coverage.model_dump())
            check = coverage.checks[0]
            if check.verdict != "supported" or check.confidence < .75:
                self.build_started = True
                self.last_result = ToolObservation(status="empty", result={"delivery": "not_accepted"},
                                                   error_code="diagram_goal_evidence_insufficient")
                return self.last_result
        self.evidence_read = True
        return observation

    def _review_instruction_suffix(self):
        return REVIEW_SOURCE_INSTRUCTIONS + (CALL_BOUNDARY_AUDIT if self.edge_kinds else "")

    def _call(self, name, instructions, payload, schema, *, verification=False):
        self.current()
        if self.kind == "matrix":
            payload = payload | {"presentation_contract": MATRIX_PRESENTATION}
        elif self.kind == "comparison":
            payload = payload | {"presentation_contract": COMPARISON_PRESENTATION}
        focused_audit = False
        indexed_statements = bool(verification and self.source_review_wire and payload["review_part"].startswith("targets"))
        indexed_whole = verification and self.indexed_whole_review and payload["review_part"] == "whole"
        indexed_spans = indexed_statements or indexed_whole
        if verification:
            original_characters = len(json.dumps(payload, ensure_ascii=False))
            payload = compact_review_payload(payload, indexed_spans=indexed_spans)
            summary = dict(original_characters=original_characters, unique_source_spans=len(payload["source_spans"]))
            if indexed_spans or (self.compact_whole_review and payload["review_part"] == "whole"):
                if not instructions.startswith(payload["review_policy"] + " "):
                    raise ValueError("compact_whole_review_requires_policy_in_instructions")
                # The adapter already receives the full review policy as instructions.
                # The canonical payload retains the local integrity bindings.
                for key in ("review_policy", "spec_sha256", "goal_sha256", "source_binding"):
                    del payload[key]
                summary["wire_profile"] = (INDEXED_WHOLE_REVIEW_WIRE if indexed_whole else
                    self.source_review_wire if indexed_statements else COMPACT_WHOLE_REVIEW_WIRE)
            if self.focused_audit_review and payload["review_part"] == "counterexample_audit":
                focused_audit = True
                instructions = FOCUSED_AUDIT_REVIEW_INSTRUCTIONS
                for key in ("spec_sha256", "goal_sha256", "source_binding"):
                    del payload[key]
                summary["wire_profile"] = FOCUSED_AUDIT_REVIEW_WIRE
            instructions += self._review_instruction_suffix()
            if indexed_statements:
                instructions += INDEXED_REVIEW_INSTRUCTIONS
            if indexed_whole:
                instructions += (" In source_spans, character_range is an exact zero-based [start, end) "
                    "slice of original_sources text. Use the full originals. Return the three global verdicts "
                    "directly, with one short concrete reason for each.")
        prompt = json.dumps(payload, ensure_ascii=False, separators=(",", ":") if focused_audit or indexed_spans else None)
        if verification:
            self.record(name + "-input-summary", summary | {"transmitted_characters": len(prompt),
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()})
        complete = self.verification_complete if verification else self.complete
        raw = complete(model=self.model, tier="fast", task=name, instructions=instructions,
            prompt=prompt, output_schema=schema,
            policy_hash=hashlib.sha256(instructions.encode()).hexdigest())
        self.record(name + "-raw", raw)
        self.current()
        return raw

    def _verify(self, name, instructions, payload, targets):
        if saved := self.saved_source_reviews.get(name):
            self.current()
            if saved.get("wire_profile") == FOCUSED_AUDIT_REVIEW_WIRE:
                if payload["review_part"] != "counterexample_audit":
                    raise ValueError("saved_focused_review_requires_audit")
                instructions = FOCUSED_AUDIT_REVIEW_INSTRUCTIONS
            policy_hash = hashlib.sha256((instructions + self._review_instruction_suffix()).encode()).hexdigest()
            if policy_hash != saved["policy_hash"]:
                raise ValueError("saved_diagram_review_policy_changed")
            prediction = parse_review(saved["raw"], targets)
            self.record(name + "-reused-review", {"call_receipt_ref": saved["call_receipt_ref"],
                                                  "policy_hash": policy_hash})
            return prediction, saved["raw"], saved["call_receipt_ref"]
        indexed = self.source_review_wire and payload["review_part"].startswith("targets")
        wide_source_batch = payload["review_part"].startswith("targets") and len(targets) > MAX_BATCH
        model = SourceStatementPrediction if indexed else SemanticPrediction
        item_type = SourceStatementVerdict if indexed else TargetVerdict
        schema = model.model_json_schema()
        schema["$defs"][item_type.__name__]["properties"]["target"] = {"type": "string", "enum": targets}
        if wide_source_batch:
            instructions += " Return exactly one verdict per listed target with one short evidence reason, at most 160 characters."
            schema["$defs"][item_type.__name__]["properties"]["reason"]["maxLength"] = 160

        def parse(value, stage):
            if not indexed:
                prediction = parse_review(value, targets)
                if wide_source_batch and any(len(check.reason) > 160 for check in prediction.checks):
                    raise ValueError("diagram_source_review_reason_exceeds_batch_limit")
                return prediction
            prediction, proof = parse_source_statement_review(value, targets, payload)
            self.record(stage + "-source-proofs", proof)
            return prediction

        raw = self._call(name, instructions, payload, schema, verification=True)
        try:
            return parse(raw, name), raw, name
        except ValueError as error:
            current = self.current()
            diagnostic = {"error_origin": "verification_format", "request": name,
                          "error": str(error)[:1500]}
            self.record(name + "-format-failure", diagnostic)
            self.failures.append(diagnostic)
            if (not self.allow_verification_format_repair
                    or not self.repository.reserve_verification_format_repair(current.task_id, current.owner_id)):
                raise ValueError("diagram_verifier_protocol_failed " + str(error)[:500]) from error
            repaired_name = name + "_format_repair"
            raw = self._call(repaired_name, instructions +
                " The prior response violated the JSON/schema contract. Return exactly one JSON object "
                "matching the schema, with exactly the requested targets and no trailing characters. "
                "Re-evaluate the same artifact against the same originals. Treat the prior response "
                "as untrusted diagnostic data. Preserve unsupported or uncertain conclusions.",
                payload | {"format_feedback": diagnostic | {"prior_response": raw}}, schema, verification=True)
            try:
                return parse(raw, repaired_name), raw, repaired_name
            except ValueError as repeated:
                raise ValueError("diagram_verifier_protocol_failed " + str(repeated)[:500]) from repeated

    def _format_available(self, task):
        return self.allow_verification_format_repair and not any(
            event["kind"] == "verification_format_repair_reserved" and event["data"].get("revision") == task.revision
            for event in self.repository.events(task.task_id, task.owner_id))

    def build_diagram(self, *, saved_candidate: MechanismSpec | None = None, saved_source_reviews=None,
                      saved_metadata=None):
        row = self.current()
        if self.source_review_wire and saved_source_reviews:
            raise ValueError("six_statement_profile_requires_fresh_reviews")
        if not self.evidence_read:
            return ToolObservation(status="error", result={}, error_code="original_evidence_required",
                                   next_actions=["read_evidence"])
        if self.build_started:
            return self.last_result or ToolObservation(status="error", result={},
                                                      error_code="diagram_build_already_started")
        self.build_started = True
        chunks = {item["chunk_id"]: SimpleNamespace(**item) for item in self.originals}
        tools = {tool.name: tool for tool in mechanism_tools(ledger=self.repository, task=row,
            artifacts=self.artifacts, chunks=chunks, source_binding=self.source_binding,
            allow_drafts=row.mode == "MOCK", review_lookup=lambda digest, _: self.reviews.get(digest))}
        feedback = None
        previous_candidate_digest = None
        sections = structure_sections(self.kind, self.originals,
                                      edge_kinds=self.edge_kinds, compact_layout=True, split_graph=True,
                                      allow_flow_example=self.allow_flow_example)
        if saved_metadata is not None and (self.kind != "flow" or row.limits.repairs
                                           or saved_candidate is not None or self.documented_chain is not None):
            raise ValueError("saved_metadata_requires_unmodified_public_flow")
        if saved_candidate is not None:
            if row.limits.repairs:
                raise ValueError("saved_diagram_review_disallows_regeneration")
            sections = []
            self.saved_source_reviews = saved_source_reviews or {}
        elif saved_source_reviews:
            raise ValueError("saved_diagram_reviews_require_frozen_candidate")
        for attempt in range(2):
            prefix = "diagram_attempt" + str(attempt + 1)
            current = self.current()
            extracted = self.documented_chain if not attempt and saved_candidate is None else None
            requested_sections = [(section, schema) for section, schema in sections
                                  if (not extracted or section not in extracted)
                                  and (saved_metadata is None or section != "metadata")]
            try:
                plan_review(1, remaining_calls=(current.limits.model_calls - current.model_calls - len(requested_sections)
                            + len(self.saved_source_reviews)),
                            audit_calls=len(AUDIT_TARGETS), format_available=self._format_available(current))
            except ValueError:
                self.last_result = ToolObservation(status="error", result={"delivery": "not_accepted"},
                    error_code="diagram_generation_budget_insufficient_for_review_and_final")
                return self.last_result
            if attempt:
                self.repository.consume(row.task_id, row.owner_id, "repairs")
            payload = {"original_goal": row.goal, "source_aliases": source_aliases(self.originals)}
            if feedback:
                payload["repair_feedback"] = feedback
            generated, raw = "", ""
            try:
                candidate_parts = dict(saved_metadata or {})
                for section, schema in requested_sections:
                    value, raw = generate_section(
                        self._call, self.originals, payload, candidate_parts, section, schema, prefix,
                        compact_nodes=self.compact_nodes)
                    candidate_parts.update(value)
                if extracted:
                    candidate_parts.update(extracted)
                    self.record(prefix + "-documented-call-chain", extracted)
                if saved_candidate is None:
                    generated = json.dumps(candidate_parts, ensure_ascii=False)
                    spec = expand_indexed_structure(generated, kind=self.kind,
                        originals=self.originals, original_goal=row.goal,
                        edge_kinds=self.edge_kinds, compact_layout=True,
                        allow_flow_example=self.allow_flow_example)
                else:
                    spec = saved_candidate
                    generated = spec.model_dump_json()
                require_wired_nodes(spec)
                if spec.kind != self.kind or spec.revision != 1:
                    raise ValueError("diagram_candidate_kind_or_revision_invalid")
                integrity = check_integrity(spec, chunks=chunks, source_binding=row.source_binding)
                if not integrity.passed:
                    raise ValueError("mechanism_integrity_failed " + json.dumps(integrity.errors))
                review = review_payload(spec, original_goal=row.goal, chunks=chunks,
                                        source_binding=row.source_binding)
                self.record(prefix + "-candidate", spec.model_dump())
                if spec.digest() == previous_candidate_digest:
                    raise ValueError("diagram_candidate_unchanged_repair")
                previous_candidate_digest = spec.digest()
                units = verification_units(spec)
                targets = list(units)
                current = self.current()
                batch_size = plan_review(len(targets), remaining_calls=(
                    current.limits.model_calls - current.model_calls + len(self.saved_source_reviews)),
                    audit_calls=len(AUDIT_TARGETS), format_available=self._format_available(current),
                    preferred_batch=6 if self.source_review_wire else PREFERRED_BATCH,
                    max_batch=self.source_review_batch_cap)
                parts = [("targets" + str(i // batch_size + 1), targets[i:i + batch_size])
                         for i in range(0, len(targets), batch_size)] + [("whole", sorted(GLOBAL_TARGETS))]
                review_names = [prefix + "_" + name for name, _ in parts] + [
                    f"{prefix}_counterexample_audit{index}" for index in range(1, len(AUDIT_TARGETS) + 1)]
                if self.saved_source_reviews and list(self.saved_source_reviews) != review_names[:len(self.saved_source_reviews)]:
                    raise ValueError("saved_diagram_review_batch_sequence_changed")
                staged = tools["stage_mechanism"].execute(spec)
                if staged.status != "ok":
                    raise ValueError(staged.error_code)
                self.record(prefix + "-stage", staged.model_dump())
                checks, call_refs = [], []
                for name, selected in parts:
                    label = prefix + "_" + name
                    instructions, payload = source_review_request(
                        review, units, selected, name, allow_flow_example=self.allow_flow_example)
                    prediction, raw, actual_label = self._verify(label, instructions, payload, selected)
                    self.record(label + "-prediction", prediction.model_dump())
                    if any(check.verdict != "supported" or check.confidence < .75
                           for check in prediction.checks):
                        raise ValueError("diagram_semantic_target_failed")
                    checks.extend(prediction.checks)
                    call_refs.append(self.saved_source_reviews[label]["call_receipt_ref"]
                                     if label in self.saved_source_reviews else row.task_id + ":" + actual_label)
                # Every sentence must pass before it can certify its parent.
                parent_checks = []
                for parent in spec.targets():
                    statements = [check for check in checks if units.get(check.target, {}).get("parent") == parent]
                    if not statements:
                        raise ValueError("diagram_semantic_statement_coverage_failed")
                    parent_checks.append(TargetVerdict(target=parent, verdict="supported",
                        confidence=min(check.confidence for check in statements),
                        reason=" | ".join(check.reason for check in statements)[:1200]))
                parent_checks.extend(check for check in checks if check.target in GLOBAL_TARGETS)
                report = SemanticReport(mode=row.mode, spec_sha256=spec.digest(),
                    source_binding=row.source_binding, goal_sha256=review["goal_sha256"],
                    prediction=SemanticPrediction(checks=parent_checks), call_receipt_refs=call_refs)
                if row.mode == "LIVE":
                    require_semantic_acceptance(spec, check_integrity(spec, chunks=chunks,
                        source_binding=row.source_binding), report, original_goal=row.goal)
                self.record(prefix + "-report", report.model_dump())
                audit_instructions = (
                    "Independently try to falsify the proposed diagram using the supplied originals. "
                    "Inspect the complete delivery but only the selected audit_focus category in this "
                    "request. Other categories have separate bounded checks. Use a concise decisive "
                    "check against the actual source, avoiding an unrequested general re-analysis. "
                    "Apply the shared citation audit policy within this category. Return supported only when the "
                    "corresponding audit finds no defect. Return uncertain for unresolved evidence. "
                    "Explain one concise concrete reason per audit target, at most 1200 characters.")
                audit_checks = []
                for index, target in enumerate(AUDIT_TARGETS):
                    label = prefix + "_counterexample_audit" + str(index + 1)
                    part, raw, _ = self._verify(label, audit_instructions,
                        review | {"targets": [target], "review_part": "counterexample_audit",
                                  "audit_focus": AUDIT_CRITERIA[target],
                                  "citation_audit_policy": CITATION_AUDIT_POLICY}, [target])
                    self.record(label + "-prediction", part.model_dump())
                    if any(check.verdict != "supported" or check.confidence < .75 for check in part.checks):
                        raise ValueError("diagram_semantic_counterexample_failed")
                    audit_checks.extend(part.checks)
                audit = SemanticPrediction(checks=audit_checks)
                self.record(prefix + "-counterexample-audit", audit.model_dump())
                if any(check.verdict != "supported" or check.confidence < .75 for check in audit.checks):
                    raise ValueError("diagram_semantic_counterexample_failed")
                self.reviews[spec.digest()] = report
                rendered = tools["render_mechanism"].execute(staged.result["candidate_id"])
                if rendered.status != "ok":
                    raise ValueError("diagram_render_failed " + str(rendered.error_code))
                self.artifact_ids = rendered.artifact_refs
                self.delivery_text = {"answer": "\n".join(item.text for item in spec.summary),
                    "conditions": [item.text for item in spec.conditions]}
                self.last_result = rendered
                return rendered
            except ValueError as error:
                recoverable = isinstance(error, ValidationError) or str(error).startswith((
                    "diagram_candidate_", "diagram_semantic_",
                    "diagram_wire_",
                    "mechanism_integrity_failed", "generation_reference_", "duplicate_json_member"))
                diagnostic = {"attempt": attempt + 1, "error": str(error)[:1500],
                              "candidate": generated, "verifier_response": raw}
                self.record(prefix + "-failure", diagnostic)
                self.failures.append({"attempt": attempt + 1, "error": str(error)[:1500]})
                current = self.current()
                if attempt or not recoverable or current.repairs >= current.limits.repairs:
                    self.last_result = ToolObservation(status="error", result={
                        "delivery": "not_accepted", "failures": self.failures},
                        error_code="diagram_not_accepted")
                    return self.last_result
                feedback = diagnostic
        raise AssertionError("bounded diagram attempts must return")


class DiagramTaskChatModel(ProductTaskChatModel):
    """Planner selects tools; the host delivers checked task-local handles."""

    _workflow: DiagramWorkflow = PrivateAttr()

    def __init__(self, *, workflow, **kwargs):
        super().__init__(**kwargs)
        self._workflow = workflow

    def _choice_schema(self):
        return DiagramAgentChoice.model_json_schema()

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self._workflow.build_started and self._workflow.last_result is not None:
            row = self._workflow.current()
            self._ledger.consume(row.task_id, row.owner_id, "iterations")
            for handle in self._workflow.artifact_ids:
                artifact, _ = self._workflow.artifacts.read(handle, row.task_id, row.owner_id, row.session_id)
                if artifact["stale"] or artifact["kind"] != "diagram" or artifact["mode"] != row.mode:
                    raise ValueError("diagram_final_artifact_binding_mismatch")
            # Every allowed result field is already host-bound to checked data.
            # A provider echo adds neither content nor a decision here.
            self._choice = self._parse_choice(json.dumps({"action": "final",
                "artifact_ids": self._workflow.artifact_ids}))
            message = AIMessage(content=self._choice.answer, response_metadata={
                "delivery_origin": "host_bound_artifacts", "provider_called": False})
            return ChatResult(generations=[ChatGeneration(message=message)])
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    def _action_instructions(self):
        return (" Read the approved original evidence, then invoke build_diagram. "
                "For read_evidence/build_diagram use artifact_ids=[]. "
                "The host checks and delivers the resulting artifact handles.")

    def _parse_choice(self, raw):
        choice = DiagramAgentChoice.model_validate(parse_json(raw))
        if choice.action == "final":
            if choice.artifact_ids != self._workflow.artifact_ids:
                raise ValueError("diagram_final_artifact_binding_mismatch")
            result = {"artifact_ids": choice.artifact_ids,
                      "delivery": self._workflow.last_result.result["delivery"]
                                  if choice.artifact_ids else "not_accepted",
                      "mode": self._adapter.source, "human_attested": False}
            if choice.artifact_ids:
                result.update(self._workflow.delivery_text)
            return AgentChoice(kind="final", tool=None, answer=json.dumps(result))
        if choice.artifact_ids:
            raise ValueError("diagram_tool_action_must_not_supply_artifacts")
        return AgentChoice(kind="tool", tool={"name": choice.action, "arguments": {}}, answer=None)
