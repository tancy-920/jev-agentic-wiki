"""Versioned technical structure. Quotes are integrity, never semantic proof."""

import hashlib
import json
import re
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .contracts import ClosedModel

Identifier = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,63}$")]


class SourceRef(ClosedModel):
    chunk_id: str = Field(min_length=1, max_length=200)
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    quote: str = Field(min_length=1, max_length=1200)


class GroundedText(ClosedModel):
    text: str = Field(min_length=1, max_length=360)
    sources: list[SourceRef] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def xml_safe(self):
        if not self.text.strip() or any(ord(c) < 32 and c not in "\n\t" for c in self.text):
            raise ValueError("nonempty XML-compatible text required")
        return self


class Port(ClosedModel):
    port_id: Identifier
    label: GroundedText


class MechanismNode(ClosedModel):
    node_id: Identifier
    label: GroundedText
    inputs: list[Port] = Field(default_factory=list, max_length=4)
    outputs: list[Port] = Field(default_factory=list, max_length=4)
    stage_id: Identifier


class Stage(ClosedModel):
    stage_id: Identifier
    label: GroundedText


class MechanismEdge(ClosedModel):
    edge_id: Identifier
    source_node: Identifier
    source_port: Identifier
    target_node: Identifier
    target_port: Identifier
    kind: Literal["data", "order", "dependency", "reference", "iteration"]
    label: GroundedText


class ComparisonRow(ClosedModel):
    name: GroundedText
    mechanism: GroundedText
    condition: GroundedText | None = None


class VisibilityMatrix(ClosedModel):
    row_axis: GroundedText
    column_axis: GroundedText
    # The fixed host labels q1..qn/k1..kn are symbolic illustration indices.
    cells: list[list[Literal["visible", "blocked", "not_applicable"]]] = Field(
        min_length=1, max_length=8)
    rule: GroundedText
    illustrative_not_measurement: Literal[True] = True

    @model_validator(mode="after")
    def rectangular(self):
        if not 1 <= len(self.cells[0]) <= 8 or any(
                len(row) != len(self.cells[0]) for row in self.cells):
            raise ValueError("bounded rectangular matrix required")
        return self


class Quantity(ClosedModel):
    """A displayed formula/value is data, never evaluated executable code."""

    value: GroundedText
    unit: GroundedText
    dimensions: GroundedText
    scope: GroundedText
    basis: GroundedText


class MechanismSpec(ClosedModel):
    schema_version: Literal["mechanism-v1"] = "mechanism-v1"
    mechanism_id: Identifier
    revision: int = Field(ge=1)
    kind: Literal["flow", "cache", "comparison", "matrix"]
    topic: GroundedText
    variant: GroundedText
    conditions: list[GroundedText] = Field(max_length=6)
    summary: list[GroundedText] = Field(min_length=1, max_length=6)
    reading_notes: list[GroundedText] = Field(default_factory=list, max_length=4)
    stages: list[Stage] = Field(default_factory=list, max_length=6)
    nodes: list[MechanismNode] = Field(default_factory=list, max_length=12)
    edges: list[MechanismEdge] = Field(default_factory=list, max_length=24)
    comparisons: list[ComparisonRow] = Field(default_factory=list, max_length=8)
    matrix: VisibilityMatrix | None = None
    quantities: list[Quantity] = Field(default_factory=list, max_length=6)

    @model_validator(mode="after")
    def closed_relations(self):
        if self.kind in {"cache", "matrix"} and not self.conditions:
            raise ValueError("cache and matrix mechanisms require conditions")

        def unique(values):
            if len(set(values)) != len(values):
                raise ValueError("duplicate structural identifier")
        unique([n.node_id for n in self.nodes])
        unique([s.stage_id for s in self.stages])
        unique([e.edge_id for e in self.edges])
        by_id = {n.node_id: n for n in self.nodes}
        stages = {s.stage_id for s in self.stages}
        for node in self.nodes:
            if node.stage_id not in stages:
                raise ValueError("node stage missing")
            unique([p.port_id for p in node.inputs + node.outputs])
        for edge in self.edges:
            if edge.source_node not in by_id or edge.target_node not in by_id:
                raise ValueError("edge node missing")
            start, end = by_id[edge.source_node], by_id[edge.target_node]
            if (edge.source_port not in {p.port_id for p in start.outputs}
                    or edge.target_port not in {p.port_id for p in end.inputs}):
                raise ValueError("edge requires a named output and named input")
        # Iteration cycles are valid; navigation 'related' is not an edge kind.
        if self.kind in {"flow", "cache"}:
            if not self.nodes or not self.edges or self.matrix or self.comparisons:
                raise ValueError("graph requires nodes/edges and no matrix/comparison")
        elif self.nodes or self.edges or self.stages:
            raise ValueError("table/matrix must not mix graph structures")
        if self.kind == "comparison" and (not self.comparisons or self.matrix):
            raise ValueError("comparison rows required without matrix")
        if self.kind == "matrix" and (self.matrix is None or self.comparisons):
            raise ValueError("matrix required without comparison rows")
        return self

    def digest(self):
        return hashlib.sha256(json.dumps(self.model_dump(), ensure_ascii=False,
                                        sort_keys=True).encode()).hexdigest()

    def targets(self):
        """Every technical string, including conditions, axes and units, is audited."""
        found = {}

        def walk(value, path):
            if isinstance(value, GroundedText):
                found[path] = value
            elif isinstance(value, ClosedModel):
                for key in type(value).model_fields:
                    walk(getattr(value, key), path + "/" + key)
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    walk(item, path + "/" + str(index))
        walk(self, "")
        return found


class IntegrityReport(ClosedModel):
    spec_sha256: str
    source_binding: str
    passed: bool
    checked_targets: int
    errors: list[str]
    semantic_support_certified: Literal[False] = False


def matrix_text_conflicts(spec):
    """Reject explicit uniform-region claims that disagree with displayed cells.

    This recognizes bounded English/Chinese region assertions. Unparsed or
    qualified prose still needs independent semantic review.
    """
    if spec.matrix is None:
        return []
    region = r"(?:strict(?:ly)?\s+|严格)?(?:upper[- ]triang(?:le|ular)|lower[- ]triang(?:le|ular)|(?:main )?diagonal|上三角|下三角|(?:主)?对角线)"
    state = r"(?:\b(?:not\s+visible|not\s+masked|unmasked|invisible|blocked|masked|visible)\b|不可见|不屏蔽|未屏蔽|被屏蔽|被掩码|屏蔽|可见|不合法|非法|合法)"
    diagonal = r"(?:\s*(?:及|和|与|and|including)\s*(?:the )?(?:main )?(?:diagonal|对角线))?"
    forward = re.compile(r"(?P<region>" + region + r")(?P<diagonal>" + diagonal +
        r")\s*(?:均为|全部为|为|是|均|都|are|is|=|：|:)?\s*(?P<state>" + state + r")", re.I)
    backward = re.compile(r"(?P<state>" + state + r")\s*(?:=|为|是|：|:)\s*(?P<region>" +
                          region + r")(?P<diagonal>" + diagonal + r")", re.I)
    qualified = re.compile(r"部分|某些|有些|可能|未提及|未规定|并非|不是|不完全|\b(?:some|partly|may|might)\b", re.I)
    errors = []
    for path, item in spec.targets().items():
        for clause in re.split(r"[\n，,。；;]", item.text):
            if qualified.search(clause):
                continue
            for pattern in [forward, backward]:
                for match in pattern.finditer(clause):
                    label = match.group("region").lower()
                    area = "upper" if "upper" in label or "上三角" in label else "lower"
                    if "diagonal" in label or "对角线" in label:
                        area = "diagonal"
                    predicate = " ".join(match.group("state").lower().split())
                    if predicate == "masked" and not re.search(r"\b(?:is|are)\b|=|:", match.group(0), re.I):
                        continue
                    visible = predicate in {"visible", "unmasked", "not masked", "可见", "合法", "不屏蔽", "未屏蔽"}
                    expected = "visible" if visible else "blocked"
                    for i, row in enumerate(spec.matrix.cells):
                        for j, cell in enumerate(row):
                            selected = {"upper": i < j, "lower": i > j, "diagonal": i == j}[area]
                            selected = selected or bool(match.group("diagonal") and i == j)
                            if selected and cell != expected:
                                errors.append(f"{path}:matrix_text_cell_conflict:{area}:{expected}:cell[{i},{j}]={cell}")
    return sorted(set(errors))


def check_integrity(spec, *, chunks, source_binding):
    errors = []
    for path, target in spec.targets().items():
        for ref in target.sources:
            chunk = chunks.get(ref.chunk_id)
            if chunk is None:
                errors.append(path + ":unknown_source")
            elif chunk.source_sha256 != ref.source_sha256:
                errors.append(path + ":source_version_changed")
            elif ref.quote not in chunk.text:
                errors.append(path + ":quote_not_exact")
    errors.extend(matrix_text_conflicts(spec))
    return IntegrityReport(spec_sha256=spec.digest(), source_binding=source_binding,
                           passed=not errors, checked_targets=len(spec.targets()), errors=errors)


class TargetVerdict(ClosedModel):
    target: str
    verdict: Literal["supported", "not_supported", "contradicted", "uncertain"]
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    reason: str = Field(min_length=1, max_length=1200)


class SemanticPrediction(ClosedModel):
    checks: list[TargetVerdict] = Field(min_length=1, max_length=100)


class SemanticReport(ClosedModel):
    """Constructed by trusted verifier adapter, not accepted inside MechanismSpec."""

    mode: Literal["MOCK", "LIVE"]
    spec_sha256: str
    source_binding: str
    goal_sha256: str
    prediction: SemanticPrediction
    call_receipt_refs: list[str] = Field(min_length=1)
    human_attested: Literal[False] = False
    ground_truth_release: Literal[False] = False


GLOBAL_TARGETS = {"$relations_and_variants", "$conditions_and_coverage", "$whole_answer"}


def verification_units(spec):
    """Audit each sentence while preserving its full parent scope and sources."""
    units = {}
    for parent, item in spec.targets().items():
        sentences = [part.strip() for part in re.split(
            r"(?<=[。；;!?！？])\s*|(?<=\.)\s+(?=[A-Z\u3400-\u9fff])", item.text) if part.strip()]
        for index, sentence in enumerate(sentences):
            target = parent if len(sentences) == 1 else parent + "::statement/" + str(index)
            units[target] = dict(target=target, parent=parent, text=sentence,
                context=item.text, sources=[ref.model_dump() for ref in item.sources])
    return units


def compact_review_payload(payload, *, indexed_spans=False):
    """Losslessly intern repeated exact evidence spans for model transmission.

    The canonical spec, digest and saved review retain full references. Every
    technical string and full original stays in this view. Indexed spans
    reference an exact slice of a complete original when it is unambiguous.
    """
    if "source_spans" in payload:
        raise ValueError("review_payload_already_compacted")
    spans, identities = {}, {}
    originals = {item["chunk_id"]: item for item in payload["original_sources"]} if indexed_spans else {}

    def walk(value):
        if isinstance(value, dict):
            if set(value) == {"chunk_id", "source_sha256", "quote"}:
                identity = (value["chunk_id"], value["source_sha256"], value["quote"])
                if identity not in identities:
                    key = "r" + str(len(spans))
                    identities[identity] = key
                    spans[key] = dict(value)
                    if indexed_spans:
                        original = originals.get(value["chunk_id"])
                        quote = value["quote"]
                        if original is None or original["source_sha256"] != value["source_sha256"]:
                            raise ValueError("indexed_review_source_changed")
                        text = original["text"]
                        start = text.find(quote)
                        if start < 0 or not quote:
                            raise ValueError("indexed_review_quote_missing")
                        if text.find(quote, start + 1) < 0 and len(quote) >= 64:
                            spans[key] = {"chunk_id": value["chunk_id"], "character_range": [start, start + len(quote)]}
                return {"source_span": identities[identity]}
            return {key: walk(item) for key, item in value.items()}
        if isinstance(value, list):
            return [walk(item) for item in value]
        return value

    compact = walk(payload)
    return compact | {"source_spans": spans}


def review_unit_references(units, selected):
    """Keep the exact sentence; its full context and citations are in mechanism."""
    return [{key: units[target][key] for key in ("target", "parent", "text")}
            for target in selected if target in units]


def require_semantic_acceptance(spec, integrity, report, *, original_goal):
    if not integrity.passed or integrity.spec_sha256 != spec.digest():
        raise ValueError("mechanism_integrity_failed_or_stale")
    if report is None or report.mode != "LIVE":
        raise ValueError("live_semantic_review_required_for_verified_delivery")
    if (report.spec_sha256 != spec.digest() or report.source_binding != integrity.source_binding):
        raise ValueError("semantic_review_binding_changed")
    if report.goal_sha256 != hashlib.sha256(original_goal.encode()).hexdigest():
        raise ValueError("semantic_review_goal_changed")
    targets = list(spec.targets()) + sorted(GLOBAL_TARGETS)
    checks = report.prediction.checks
    if len(checks) != len(targets) or {c.target for c in checks} != set(targets):
        raise ValueError("semantic_review_coverage_incomplete_or_duplicate")
    if any(c.verdict != "supported" or c.confidence < 0.75 for c in checks):
        raise ValueError("mechanism_semantic_review_failed")


def review_payload(spec, *, original_goal, chunks, source_binding):
    integrity = check_integrity(spec, chunks=chunks, source_binding=source_binding)
    if not integrity.passed:
        raise ValueError("mechanism_integrity_failed")
    if len(spec.targets()) + len(GLOBAL_TARGETS) > 100:
        raise ValueError("mechanism_requires_partitioned_review")
    identifiers = sorted({r.chunk_id for t in spec.targets().values() for r in t.sources})
    return {
        "original_goal": original_goal, "spec_sha256": spec.digest(),
        "goal_sha256": hashlib.sha256(original_goal.encode()).hexdigest(),
        "source_binding": source_binding, "mechanism": spec.model_dump(),
        "targets": list(spec.targets()) + sorted(GLOBAL_TARGETS),
        "original_sources": [{"chunk_id": key, "text": chunks[key].text,
                              "source_sha256": chunks[key].source_sha256} for key in identifiers],
        "review_policy": (
            "Independently judge every target against original sources and original goal. "
            "For a local target judge its own assertion in the full parent context; it is one "
            "component of the answer. Complete goal coverage is judged by the global targets, "
            "not required independently of each correct component. "
            "Evaluate paraphrases and deductions from supported source premises; identical wording "
            "is not required. A deduction must preserve the premises' scope and conditions. "
            "Exact quotes are not entailment. Check port direction, edge types, variants, loops, "
            "conditions, mask axes/cells, formulas/units/dimensions/scope, omissions and contradictions. "
            "Treat explicitly declared symbolic indices and layout orientation as presentation choices. "
            "Verify query/key roles, ordering and every visibility cell against the cited rule under "
            "that declaration. Reject swapped roles, unstated roles, incompatible cells and unsupported "
            "technical conditions. "
            "Check directional language against named source/target roles, declared indices and "
            "layout. Distinguish attending/reading direction from information transmission direction. "
            "Separate coordinates in the displayed result from coordinates or storage in an operand "
            "tensor. Check each actual phrase, including extra claims in conditions and summaries. "
            "Do not silently reinterpret a false label as a nearby true claim. Preserve architecture, "
            "initialization, setup and experimental qualifiers; a reported behavior does not establish "
            "universal necessity, sufficiency or exclusivity. "
            "The original goal can specify symbolic illustration counts and positions. "
            "Check those counts against the goal and the technical relationships against originals. "
            "Wiki navigation is not evidence. Do not invent measured numbers from an illustration. "
            "Return uncertain when evidence cannot decide. Confidence is not ground truth."
        ),
    }
