"""Compact provenance on the model wire, canonical source binding in host code."""

import ast
import hashlib
import json
import re
from typing import Annotated, ClassVar

from pydantic import Field

from jev_rag.llm.structured import parse_json

from .contracts import ClosedModel
from .mechanisms import GroundedText, MechanismSpec
from .rendering import MATRIX_PRESENTATION


class CompactSourceRef(ClosedModel):
    source: str = Field(pattern=r"^s[0-9]+$")


class IndexedNode(ClosedModel):
    label: dict
    inputs: list[dict] = Field(max_length=4)
    outputs: list[dict] = Field(max_length=4)
    stage: int = Field(ge=0, le=5)


GraphLabel = tuple[
    Annotated[str, Field(min_length=1, max_length=360)],
    Annotated[list[Annotated[str, Field(pattern=r"^s[0-9]+$")]], Field(min_length=1, max_length=4)],
]


class GraphNode(ClosedModel):
    label: GraphLabel
    inputs: list[GraphLabel] = Field(max_length=4)
    outputs: list[GraphLabel] = Field(max_length=4)


class GraphNodes(ClosedModel):
    nodes: list[GraphNode] = Field(min_length=1, max_length=12)

    PUBLIC_NODE_LABEL_LIMIT: ClassVar[int] = 64
    PUBLIC_PORT_LABEL_LIMIT: ClassVar[int] = 48

    @staticmethod
    def schema_for_sources(aliases, *, compact_labels=False):
        schema = GraphNodes.model_json_schema()
        fields = schema["$defs"]["GraphNode"]["properties"]
        for field, limit in ((fields["label"], GraphNodes.PUBLIC_NODE_LABEL_LIMIT),
                             (fields["inputs"]["items"], GraphNodes.PUBLIC_PORT_LABEL_LIMIT),
                             (fields["outputs"]["items"], GraphNodes.PUBLIC_PORT_LABEL_LIMIT)):
            field["prefixItems"][1]["items"] = {"enum": list(aliases)}
            if compact_labels:
                field["prefixItems"][0]["maxLength"] = limit
        return schema

    def require_compact_labels(self):
        for node in self.nodes:
            if (len(node.label[0]) > self.PUBLIC_NODE_LABEL_LIMIT
                    or any(len(port[0]) > self.PUBLIC_PORT_LABEL_LIMIT for port in (*node.inputs, *node.outputs))):
                raise ValueError("diagram_graph_label_exceeds_public_limit")

    def expand(self):
        def label(pair):
            text, aliases = pair
            return {"text": text, "sources": [{"source": alias} for alias in aliases]}

        return {"nodes": [{"label": label(node.label), "inputs": [label(port) for port in node.inputs],
                           "outputs": [label(port) for port in node.outputs]} for node in self.nodes]}


class IndexedEdge(ClosedModel):
    source_node: int = Field(ge=0, le=11)
    source_port: int = Field(ge=0, le=3)
    target_node: int = Field(ge=0, le=11)
    target_port: int = Field(ge=0, le=3)
    kind: str
    label: dict


def _source_windows(text):
    for start in range(0, len(text), 700):
        window = text[start:start + 1100]
        quote = window.strip()
        if quote:
            offset = start + len(window) - len(window.lstrip())
            yield offset, offset + len(quote)


def source_aliases(originals):
    units = []
    for item in originals:
        for start, end in _source_windows(item["text"]):
            units.append(dict(chunk_id=item["chunk_id"], source_sha256=item["source_sha256"],
                              quote=item["text"][start:end]))
    return {"s" + str(index): item for index, item in enumerate(units)}


def source_excerpt_payload(originals):
    """Send each original once while retaining all existing citation windows."""
    excerpts = []
    next_alias = 0
    for item in originals:
        spans = {f"s{index}": [start, end] for index, (start, end) in
                 enumerate(_source_windows(item["text"]), start=next_alias)}
        if spans:
            excerpts.append({"text": item["text"], "aliases": spans})
        next_alias += len(spans)
    return excerpts


def _documented_calls(code):
    """Read a small straight-line Python example as syntax only."""
    if len(code) > 800:
        return None
    try:
        statements = ast.parse(code).body
    except SyntaxError:
        return None
    if not 2 <= len(statements) <= 3:
        return None
    calls, produced, seen_inputs = [], set(), set()
    for statement in statements:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            return None
        call, target = statement.value, statement.targets[0]
        if not isinstance(call, ast.Call) or call.keywords or not 1 <= len(call.args) <= 4:
            return None
        outputs = target.elts if isinstance(target, ast.Tuple) else [target]
        if not 1 <= len(outputs) <= 4 or any(not isinstance(item, ast.Name) for item in [*call.args, *outputs]):
            return None
        name = ast.get_source_segment(code, call.func)
        if not name or len(name) > 120 or not re.fullmatch(r"[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*", name, re.ASCII):
            return None
        inputs = tuple(ast.get_source_segment(code, arg) for arg in call.args)
        results = tuple(ast.get_source_segment(code, item) for item in outputs)
        if any(not value or not re.fullmatch(r"[a-zA-Z_]\w{0,119}", value, re.ASCII) for value in inputs + results):
            return None
        seen_inputs.update(inputs)
        if len(set(results)) != len(results) or set(results) & (produced | seen_inputs):
            return None
        calls.append((name, inputs, results))
        produced.update(results)
    return tuple(calls)


def source_call_chain(originals):
    """Propose nodes and edges when the originals give one unambiguous call chain."""
    aliases = source_aliases(originals)
    chains = {}
    for item in originals:
        for block in re.finditer(r"(?m)^```(?:py|python)[ \t]*\r?\n([\s\S]*?)^```[ \t]*\r?$", item["text"]):
            calls = _documented_calls(block[1])
            alias = next((key for key, ref in aliases.items()
                          if ref["chunk_id"] == item["chunk_id"] and block[1].strip() in ref["quote"]), None)
            if calls and alias:
                chains.setdefault(calls, alias)
    if len(chains) != 1:
        return None
    (calls, alias), = chains.items()

    def label(value):
        return {"text": value, "sources": [{"source": alias}]}

    produced, nodes, edges = {}, [], []
    for index, (name, inputs, outputs) in enumerate(calls):
        nodes.append(dict(label=label(name), inputs=[label(port) for port in inputs],
                          outputs=[label(port) for port in outputs]))
        for port, value in enumerate(inputs):
            if value in produced:
                src, src_port = produced[value]
                edges.append(dict(source_node=src, source_port=src_port, target_node=index,
                                  target_port=port, kind="data", label=label(value)))
        produced.update({value: (index, port) for port, value in enumerate(outputs)})
    # Require one connected chain in which each call feeds the immediately following call.
    if any(not any(edge["source_node"] == index and edge["target_node"] == index + 1 for edge in edges)
           for index in range(len(nodes) - 1)):
        return None
    return {"nodes": nodes, "edges": edges}


def generation_schema(kind, originals):
    if kind not in {"flow", "cache", "comparison", "matrix"}:
        raise ValueError("generation_kind_unknown")
    schema = MechanismSpec.model_json_schema()
    schema["$defs"]["SourceRef"] = CompactSourceRef.model_json_schema()
    schema["$defs"]["SourceRef"]["properties"]["source"]["enum"] = list(source_aliases(originals))
    schema["properties"]["kind"] = {"type": "string", "enum": [kind]}
    if kind in {"cache", "matrix"}:
        schema["properties"]["conditions"]["minItems"] = 1
    unused = {"flow": ["comparisons", "matrix"], "cache": ["comparisons", "matrix"],
              "comparison": ["stages", "nodes", "edges", "matrix"],
              "matrix": ["stages", "nodes", "edges", "comparisons"]}[kind]
    for name in unused:
        del schema["properties"][name]
    schema["required"] = [name for name in schema["required"] if name not in unused]
    referenced = set()

    def collect(value):
        if isinstance(value, dict):
            reference = value.get("$ref", "")
            if reference.startswith("#/$defs/"):
                name = reference.removeprefix("#/$defs/")
                if name not in referenced:
                    referenced.add(name)
                    collect(schema["$defs"][name])
            for item in value.values():
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    collect(schema["properties"])
    schema["$defs"] = {name: value for name, value in schema["$defs"].items() if name in referenced}
    return schema


def expand_source_references(value, originals):
    aliases = source_aliases(originals)

    def expand(value):
        if isinstance(value, list):
            return [expand(item) for item in value]
        if not isinstance(value, dict):
            return value
        result = value.copy()
        for key, item in result.items():
            if key == "sources":
                refs = [CompactSourceRef.model_validate(ref) for ref in item]
                if any(ref.source not in aliases for ref in refs):
                    raise ValueError("generation_reference_outside_case")
                result[key] = [dict(chunk_id=aliases[ref.source]["chunk_id"],
                    source_sha256=aliases[ref.source]["source_sha256"],
                    quote=aliases[ref.source]["quote"]) for ref in refs]
            else:
                result[key] = expand(item)
        return result

    return expand(value)


def expand_candidate(raw, originals):
    # Canonical validation preserves all original structural and provenance rules.
    return MechanismSpec.model_validate(expand_source_references(parse_json(raw), originals))


def indexed_structure_schema(kind, originals, *, edge_kinds=None, compact_layout=False,
                             allow_flow_example=False):
    schema = generation_schema(kind, originals)
    owned = {"mechanism_id", "schema_version", "revision", "kind"}
    schema["properties"] = {key: value for key, value in schema["properties"].items() if key not in owned}
    schema["required"] = [key for key in schema["required"] if key not in owned]
    for key in ["summary", "reading_notes"]:
        schema["properties"][key] = {"anyOf": [schema["properties"][key],
                                               {"$ref": "#/$defs/GroundedText"}]}
    if compact_layout:
        for key in ["reading_notes", "quantities"]:
            if key == "reading_notes" and kind == "flow" and allow_flow_example:
                schema["properties"][key] = {"type": "array", "maxItems": 1,
                                             "items": {"$ref": "#/$defs/GroundedText"}}
                continue
            schema["properties"].pop(key, None)
            if key in schema["required"]:
                schema["required"].remove(key)
        if kind == "matrix":
            # The Q/K template declares its display axes. The model selects
            # evidence for those roles, without inventing operand storage axes.
            axis = {"type": "object", "properties": {
                "sources": schema["$defs"]["GroundedText"]["properties"]["sources"]},
                "required": ["sources"], "additionalProperties": False}
            for key in ["row_axis", "column_axis"]:
                schema["$defs"]["VisibilityMatrix"]["properties"][key] = axis
        if kind == "comparison":
            name = schema["$defs"]["ComparisonRow"]["properties"]["name"]
            schema["$defs"]["ComparisonRow"]["properties"]["name"] = {
                "anyOf": [name, {"type": "string", "minLength": 1}],
            }
    if kind in {"flow", "cache"}:
        grounded = {"$ref": "#/$defs/GroundedText"}
        nodes = IndexedNode.model_json_schema()
        if compact_layout:
            nodes["properties"].pop("stage")
            nodes["required"].remove("stage")
        nodes["properties"]["label"] = grounded
        for key in ["inputs", "outputs"]:
            nodes["properties"][key]["items"] = grounded
        edges = IndexedEdge.model_json_schema()
        edges["properties"]["label"] = grounded
        edges["properties"]["kind"] = schema["$defs"]["MechanismEdge"]["properties"]["kind"]
        if edge_kinds is not None:
            if not edge_kinds or set(edge_kinds) - set(edges["properties"]["kind"]["enum"]):
                raise ValueError("diagram_wire_edge_kind_policy_invalid")
            edges["properties"]["kind"] = {"type": "string", "enum": list(edge_kinds)}
        schema["$defs"]["MechanismNode"] = nodes
        schema["$defs"]["MechanismEdge"] = edges
        schema["properties"]["stages"]["items"] = grounded
        if compact_layout:
            schema["properties"].pop("stages")
            if "stages" in schema["required"]:
                schema["required"].remove("stages")
        schema["$defs"].pop("Port", None)
        schema["$defs"].pop("Stage", None)
    return schema


def flow_example_notes(metadata):
    notes = metadata.get("reading_notes", [])
    if not isinstance(notes, list) or len(notes) > 1:
        raise ValueError("diagram_wire_expected_at_most_one_flow_example")
    return notes


def expand_indexed_structure(raw, *, kind, originals, original_goal, edge_kinds=None,
                             compact_layout=False, allow_flow_example=False):
    value = parse_json(raw)
    allowed = set(indexed_structure_schema(kind, originals, compact_layout=compact_layout,
                                           allow_flow_example=allow_flow_example)["properties"])
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError("diagram_wire_unknown_field")
    if compact_layout and kind == "flow" and allow_flow_example:
        flow_example_notes(value)
    value = value | {"schema_version": "mechanism-v1", "kind": kind, "revision": 1,
                     "mechanism_id": "diagram-" + hashlib.sha256(original_goal.encode()).hexdigest()[:24]}
    for key in ["summary", "reading_notes"]:
        if isinstance(value.get(key), dict):
            value[key] = [value[key]]
    if compact_layout and kind == "matrix":
        matrix = value.get("matrix")
        if not isinstance(matrix, dict):
            raise ValueError("diagram_wire_matrix_required")
        for key in ["row_axis", "column_axis"]:
            axis = matrix.get(key)
            if not isinstance(axis, dict) or set(axis) != {"sources"}:
                raise ValueError("diagram_wire_axis_text_owned_by_template " + key)
            matrix[key] = axis | {"text": MATRIX_PRESENTATION[key + "_text"]}
    if compact_layout and kind == "comparison" and isinstance(value.get("comparisons"), list):
        for row in value["comparisons"]:
            if isinstance(row, dict) and isinstance(row.get("name"), str):
                mechanism = row.get("mechanism")
                sources = mechanism.get("sources") if isinstance(mechanism, dict) else None
                if isinstance(sources, list) and sources:
                    # The row label remains a separately checked factual target.
                    row["name"] = {"text": row["name"], "sources": sources}
    if kind in {"flow", "cache"}:
        if compact_layout:
            if "variant" not in value:
                raise ValueError("diagram_wire_missing_variant")
            if not isinstance(value.get("nodes", []), list):
                raise ValueError("diagram_wire_array_required /nodes")
            if any(not isinstance(node, dict) or "stage" in node for node in value.get("nodes", [])):
                raise ValueError("diagram_wire_stage_owned_by_template")
            value["stages"] = [value["variant"]]
            value["nodes"] = [node | {"stage": 0} for node in value.get("nodes", [])]
        for key in ["stages", "nodes", "edges"]:
            if not isinstance(value.get(key, []), list):
                raise ValueError("diagram_wire_array_required /" + key)
        stages = value.get("stages", [])
        nodes = [IndexedNode.model_validate(node) for node in value.get("nodes", [])]
        edges = [IndexedEdge.model_validate(edge) for edge in value.get("edges", [])]
        if edge_kinds is not None and any(edge.kind not in edge_kinds for edge in edges):
            raise ValueError("diagram_wire_edge_kind_not_allowed " + json.dumps(list(edge_kinds)))
        errors = []
        for index, node in enumerate(nodes):
            if node.stage >= len(stages):
                errors.append({"target": f"/nodes/{index}/stage", "value": node.stage,
                               "valid_indices": list(range(len(stages)))})
        for index, edge in enumerate(edges):
            for end, ports in [("source", "outputs"), ("target", "inputs")]:
                node_index = getattr(edge, end + "_node")
                port_index = getattr(edge, end + "_port")
                if node_index >= len(nodes):
                    errors.append({"target": f"/edges/{index}/{end}_node", "value": node_index,
                                   "valid_indices": list(range(len(nodes)))})
                elif port_index >= len(getattr(nodes[node_index], ports)):
                    errors.append({"target": f"/edges/{index}/{end}_port", "value": port_index,
                                   "port_role": ports, "node": node_index,
                                   "valid_indices": list(range(len(getattr(nodes[node_index], ports))))})
        if errors:
            raise ValueError("diagram_wire_invalid_connection " + json.dumps(errors))
        try:
            value["stages"] = [dict(stage_id="stage" + str(i), label=label) for i, label in enumerate(stages)]
            value["nodes"] = [dict(node_id="node" + str(i), label=node.label,
                stage_id=value["stages"][node.stage]["stage_id"],
                inputs=[dict(port_id="in" + str(j), label=label) for j, label in enumerate(node.inputs)],
                outputs=[dict(port_id="out" + str(j), label=label) for j, label in enumerate(node.outputs)])
                for i, node in enumerate(nodes)]
            value["edges"] = [dict(edge_id="edge" + str(i), kind=edge.kind, label=edge.label,
                source_node=value["nodes"][edge.source_node]["node_id"],
                source_port=value["nodes"][edge.source_node]["outputs"][edge.source_port]["port_id"],
                target_node=value["nodes"][edge.target_node]["node_id"],
                target_port=value["nodes"][edge.target_node]["inputs"][edge.target_port]["port_id"])
                for i, edge in enumerate(edges)]
        except (IndexError, KeyError, TypeError):
            raise ValueError("diagram_wire_invalid_connection") from None
    return expand_candidate(json.dumps(value, ensure_ascii=False), originals)


def structure_sections(kind, originals, *, edge_kinds=None, compact_layout=False, split_graph=False,
                       allow_flow_example=False):
    """Bound graph construction into metadata and relation requests."""
    schema = indexed_structure_schema(kind, originals, edge_kinds=edge_kinds, compact_layout=compact_layout,
                                      allow_flow_example=allow_flow_example)
    graph = set(schema["properties"]) & {"stages", "nodes", "edges"}
    selections = [("complete", set(schema["properties"]))]
    if kind in {"flow", "cache"}:
        selections = [("metadata", set(schema["properties"]) - graph), ("graph", graph)]
        if split_graph:
            selections = [("metadata", set(schema["properties"]) - graph),
                          ("nodes", graph - {"edges"}), ("edges", {"edges"})]
    result = []
    for name, selected in selections:
        part = schema.copy()
        part["properties"] = {key: value for key, value in schema["properties"].items() if key in selected}
        part["required"] = [key for key in schema["required"] if key in selected]
        referenced = set()

        def collect(value):
            if isinstance(value, dict):
                reference = value.get("$ref", "")
                if reference.startswith("#/$defs/"):
                    key = reference.removeprefix("#/$defs/")
                    if key not in referenced:
                        referenced.add(key)
                        collect(schema["$defs"][key])
                for item in value.values():
                    collect(item)
            elif isinstance(value, list):
                for item in value:
                    collect(item)

        collect(part["properties"])
        part["$defs"] = {key: value for key, value in schema["$defs"].items() if key in referenced}
        result.append((name, part))
    return result


def endpoint_choices(nodes, originals):
    """Finite node/port pairs for the next edge-only generation request."""
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 12:
        raise ValueError("diagram_wire_node_array_required")
    validated = []
    for node in nodes:
        if not isinstance(node, dict) or "stage" in node:
            raise ValueError("diagram_wire_stage_owned_by_template")
        typed = IndexedNode.model_validate(node | {"stage": 0})
        # Validate each field/source without weakening the full graph contract,
        # which continues to require actual edges at final assembly.
        for label in [typed.label, *typed.inputs, *typed.outputs]:
            GroundedText.model_validate(expand_source_references(label, originals))
        validated.append(typed)
    result = {end: [{"node": i, "port": j} for i, node in enumerate(validated)
                  for j, _ in enumerate(getattr(node, ports))]
            for end, ports in [("source", "outputs"), ("target", "inputs")]}
    if not result["source"] or not result["target"]:
        raise ValueError("diagram_wire_nodes_have_no_edge_endpoints")
    return result
