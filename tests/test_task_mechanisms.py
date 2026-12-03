"""MOCK mechanism contracts and deterministic render safety, never factual evidence."""

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace
from xml.etree.ElementTree import fromstring

import pytest
from pydantic import ValidationError

from frontend.task_diagram_view import diagram_component
from jev_rag.task_agent.mechanisms import (
    MechanismSpec,
    SemanticReport,
    check_integrity,
    require_semantic_acceptance,
    review_payload,
)
from jev_rag.task_agent.rendering import RenderError, render, wrap

HASH = "a" * 64
CHUNKS = {"MOCK:source": SimpleNamespace(source_sha256=HASH, text="MOCK source evidence")}


def grounded(text="MOCK technical label"):
    return {"text": text, "sources": [{"chunk_id": "MOCK:source", "source_sha256": HASH,
                                       "quote": "MOCK source evidence"}]}


def fixture(kind="flow"):
    common = dict(mechanism_id="mock-"+kind, revision=1, kind=kind,
                  topic=grounded("MOCK主题"), variant=grounded("MOCK变体"),
                  conditions=[grounded("MOCK限定条件")], summary=[grounded("MOCK必要回答")])
    if kind in {"flow", "cache"}:
        common |= dict(stages=[dict(stage_id="stage", label=grounded("MOCK阶段"))],
            nodes=[dict(node_id=key, label=grounded("MOCK "+key), stage_id="stage",
                        inputs=[dict(port_id="input", label=grounded("MOCK输入"))],
                        outputs=[dict(port_id="output", label=grounded("MOCK输出"))]) for key in ["one", "two"]],
            edges=[dict(edge_id="edge", source_node="one", source_port="output",
                target_node="two", target_port="input", kind="data", label=grounded("MOCK关系"))])
    elif kind == "comparison":
        common["comparisons"] = [dict(name=grounded("MOCK Pre-LN"), mechanism=grounded("MOCK顺序甲"),
            condition=grounded("MOCK条件甲")), dict(name=grounded("MOCK Post-LN"),
            mechanism=grounded("MOCK顺序乙"), condition=grounded("MOCK条件乙"))]
    else:
        common["matrix"] = dict(row_axis=grounded("MOCK query位置"), column_axis=grounded("MOCK key位置"),
            cells=[["visible", "blocked"], ["visible", "visible"]], rule=grounded("MOCK可见规则"))
    return common


def report(spec, *, mode="MOCK"):
    payload = review_payload(spec, original_goal="MOCK goal", chunks=CHUNKS, source_binding="MOCK-binding")
    return SemanticReport(mode=mode, spec_sha256=spec.digest(), source_binding="MOCK-binding",
        goal_sha256=hashlib.sha256(b"MOCK goal").hexdigest(), call_receipt_refs=["MOCK:receipt"],
        prediction={"checks": [dict(target=t, verdict="supported", confidence=.9, reason="MOCK verdict")
                               for t in payload["targets"]]})


@pytest.mark.parametrize("kind", ["flow", "cache", "comparison", "matrix"])
def test_cross_topic_contract_and_desktop_narrow_export(kind):
    spec = MechanismSpec.model_validate(fixture(kind))
    integrity = check_integrity(spec, chunks=CHUNKS, source_binding="MOCK-binding")
    assert integrity.passed and not integrity.semantic_support_certified
    large = render(spec, integrity=integrity, original_goal="MOCK goal")
    small = render(spec, integrity=integrity, original_goal="MOCK goal", width=320)
    for result in [large, small]:
        tree = fromstring(result.svg)
        assert tree.tag.endswith("svg") and result.height > 100
        assert "尚未通过语义验收" in result.svg and result.verified_delivery is False
        assert "MOCK限定条件" in result.svg
    html = diagram_component(spec, large, small)
    assert "查看原文依据" in html and "download=" in html and "<script" not in html
    assert large.cache_key != small.cache_key


def test_flow_download_prints_summary_outside_data_ports():
    data = fixture("flow")
    data["stages"][0]["label"] = data["variant"]
    data["nodes"][-1]["outputs"] = []
    spec = MechanismSpec.model_validate(data)
    integrity = check_integrity(spec, chunks=CHUNKS, source_binding="MOCK-binding")
    for width in (860, 320):
        for embedded in (False, True):
            drawing = render(spec, integrity=integrity, original_goal="MOCK goal", width=width, embedded=embedded)
            labels = [node.text for node in fromstring(drawing.svg).iter("{http://www.w3.org/2000/svg}text")]
            assert ("MOCK必要回答" in labels) == (not embedded)
            assert "MOCK必要回答" in drawing.description
            assert "MOCK变体" not in labels
            assert labels.count("预览草稿 · 尚未通过语义验收") == 1


@pytest.mark.parametrize("kind", ["flow", "cache"])
@pytest.mark.parametrize("width", [320, 860])
def test_dense_graph_retains_each_branch_and_parallel_port(kind, width):
    data = fixture(kind)
    original = data["nodes"][0]
    data["nodes"] = [original | {
        "node_id": f"step-{i}", "label": grounded(f"MOCK 操作 {i}"),
        "inputs": [original["inputs"][0], {"port_id": "branch-in", "label": grounded("MOCK 支路输入")}],
        "outputs": [original["outputs"][0], {"port_id": "branch-out", "label": grounded("MOCK 支路输出")}],
    } for i in range(8)]
    links = [(i, i + 1, "output", "input") for i in range(7)] + [
        (a, b, "branch-out", "branch-in") for a, b in
        [(0, 1), (0, 4), (1, 5), (2, 6), (3, 7), (4, 0), (7, 7), (1, 6)]]
    data["edges"] = [data["edges"][0] | {
        "edge_id": f"link-{i}", "source_node": f"step-{a}", "target_node": f"step-{b}",
        "source_port": outgoing, "target_port": incoming,
        "label": grounded(f"MOCK 传递内容 {i}"),
    } for i, (a, b, outgoing, incoming) in enumerate(links, 1)]
    spec = MechanismSpec.model_validate(data)
    integrity = check_integrity(spec, chunks=CHUNKS, source_binding="MOCK-binding")
    drawing = render(spec, integrity=integrity, original_goal="MOCK goal", width=width)
    svg = fromstring(drawing.svg)
    ns = {"s": "http://www.w3.org/2000/svg"}
    edge_paths = [path.get("data-edge-id") for path in svg.findall(".//s:path[@data-edge-id]", ns)]
    assert len(edge_paths) == len(set(edge_paths)) > 8
    assert set(f"link-{i}" for i in range(1, 9)) <= set(edge_paths)
    assert len(edge_paths) < len(links)  # Crowded branches still have paired port numbers.
    svg_text = "\n".join("".join(line.itertext()) for line in svg.findall(".//s:text", ns))
    for i in range(1, len(links) + 1):
        assert svg_text.count(f"[{i}]") >= 3  # Output, input, and connection explanation.
        assert f"MOCK 传递内容 {i}" in drawing.description
    assert "MOCK 操作 0（MOCK 支路输出） → MOCK 操作 1（MOCK 支路输入）" in drawing.description
    assert "MOCK 操作 7（MOCK 支路输出） → MOCK 操作 7（MOCK 支路输入）" in drawing.description


@pytest.mark.parametrize("has_row_condition", [False, True])
def test_comparison_renders_only_present_row_conditions(has_row_condition):
    data = fixture("comparison")
    data["comparisons"][0].pop("condition")
    if not has_row_condition:
        data["comparisons"][1]["condition"] = None
    spec = MechanismSpec.model_validate(data)
    integrity = check_integrity(spec, chunks=CHUNKS, source_binding="MOCK-binding")
    targets = review_payload(spec, original_goal="MOCK goal", chunks=CHUNKS,
                             source_binding="MOCK-binding")["targets"]
    assert "/comparisons/0/condition" not in targets
    assert ("/comparisons/1/condition" in targets) == has_row_condition
    desktop, narrow = [render(spec, integrity=integrity, original_goal="MOCK goal", width=width)
                       for width in (860, 320)]
    for drawing in (desktop, narrow):
        svg = fromstring(drawing.svg)
        labels = [node.text for node in svg.iter("{http://www.w3.org/2000/svg}text")]
        assert labels.count("适用条件") == int(has_row_condition)
        assert "条件：MOCK限定条件" in labels
        assert "MOCK顺序甲" in labels and "MOCK顺序乙" in labels
        assert ("MOCK条件乙" in labels) == has_row_condition
        assert "MOCK限定条件" in drawing.description
        assert ("MOCK条件乙" in drawing.description) == has_row_condition
        assert svg.attrib["aria-describedby"] == "mechanism-description"
    html = diagram_component(spec, desktop, narrow)
    assert ("<th scope=col>适用条件</th>" in html) == has_row_condition
    assert ("<td></td>" in html) == has_row_condition


def test_comparison_can_omit_common_conditions_and_preserve_variant_scope():
    data = fixture("comparison") | {"conditions": []}
    spec = MechanismSpec.model_validate(data)
    integrity = check_integrity(spec, chunks=CHUNKS, source_binding="MOCK-binding")
    desktop = render(spec, integrity=integrity, original_goal="MOCK goal")
    narrow = render(spec, integrity=integrity, original_goal="MOCK goal", width=320)
    assert "变体：MOCK变体" in desktop.svg and "变体：MOCK变体" in narrow.svg
    assert "<h3>适用条件</h3>" not in diagram_component(spec, desktop, narrow)


def test_flow_conditions_are_optional_but_distinct_limits_remain_visible():
    empty = MechanismSpec.model_validate(fixture("flow") | {"conditions": []})
    limited = MechanismSpec.model_validate(fixture("flow"))
    for spec in (empty, limited):
        integrity = check_integrity(spec, chunks=CHUNKS, source_binding="MOCK-binding")
        rendered = render(spec, integrity=integrity, original_goal="MOCK goal", width=320)
        labels = [node.text for node in fromstring(rendered.svg).iter("{http://www.w3.org/2000/svg}text")]
        assert ("条件：MOCK限定条件" in labels) == bool(spec.conditions)
        assert "变体：MOCK变体" in labels and "MOCK必要回答" in labels
    for kind in ("cache", "matrix"):
        with pytest.raises(ValidationError, match="cache and matrix mechanisms require conditions"):
            MechanismSpec.model_validate(fixture(kind) | {"conditions": []})


@pytest.mark.parametrize("mutation", ["missing_node", "input_as_output", "duplicate", "related", "mixed_variant", "ragged_matrix"])
def test_invalid_or_ambiguous_structure_is_rejected(mutation):
    data = fixture("matrix" if mutation == "ragged_matrix" else "flow")
    if mutation == "missing_node":
        data["edges"][0]["target_node"] = "absent"
    elif mutation == "input_as_output":
        data["edges"][0]["source_port"] = "input"
    elif mutation == "duplicate":
        data["nodes"][1]["node_id"] = "one"
    elif mutation == "related":
        data["edges"][0]["kind"] = "related"
    elif mutation == "mixed_variant":
        data["variant"] = "Pre-LN/Post-LN without evidence"
    else:
        data["matrix"]["cells"][1].append("visible")
    with pytest.raises(ValidationError):
        MechanismSpec.model_validate(data)


def test_real_iteration_cycle_is_allowed_and_not_converted_to_dag():
    data = fixture("cache")
    edge = deepcopy(data["edges"][0])
    edge |= dict(edge_id="loop", source_node="two", target_node="one", kind="iteration")
    data["edges"].append(edge)
    spec = MechanismSpec.model_validate(data)
    integrity = check_integrity(spec, chunks=CHUNKS, source_binding="MOCK-binding")
    assert "迭代" in render(spec, integrity=integrity, original_goal="MOCK").description


@pytest.mark.parametrize("reason", ["unknown_source", "source_version_changed", "quote_not_exact"])
def test_literal_provenance_checks_fail_closed(reason):
    data = fixture()
    ref = data["edges"][0]["label"]["sources"][0]
    ref[{"unknown_source": "chunk_id", "source_version_changed": "source_sha256",
         "quote_not_exact": "quote"}[reason]] = HASH if reason == "source_version_changed" else "MOCK missing"
    if reason == "source_version_changed":
        ref["source_sha256"] = "b"*64
    spec = MechanismSpec.model_validate(data)
    integrity = check_integrity(spec, chunks=CHUNKS, source_binding="MOCK-binding")
    assert not integrity.passed and any(reason in e for e in integrity.errors)
    with pytest.raises(RenderError, match="integrity_failed"):
        render(spec, integrity=integrity, original_goal="MOCK")


def test_mock_predictions_cannot_release_verified_diagrams_or_human_ground_truth():
    spec = MechanismSpec.model_validate(fixture())
    integrity = check_integrity(spec, chunks=CHUNKS, source_binding="MOCK-binding")
    with pytest.raises(ValueError, match="live_semantic_review_required"):
        render(spec, integrity=integrity, original_goal="MOCK goal", review=report(spec), verified=True)
    with pytest.raises(ValidationError):
        SemanticReport.model_validate(report(spec).model_dump() | {"human_attested": True})


def test_matching_quotes_alone_do_not_certify_an_incorrect_visibility_matrix():
    data=fixture("matrix")
    data["matrix"]["cells"]=[["blocked","visible"],["blocked","blocked"]]
    spec=MechanismSpec.model_validate(data)
    integrity=check_integrity(spec,chunks=CHUNKS,source_binding="MOCK-binding")
    assert integrity.passed and not integrity.semantic_support_certified
    with pytest.raises(ValueError,match="live_semantic_review_required"):
        render(spec,integrity=integrity,original_goal="MOCK goal",review=report(spec),verified=True)


def test_rectangular_cached_attention_keeps_query_and_key_axes_in_svg():
    # openai/gpt-2 src/model.py, attention_mask. With three cached keys and
    # two new queries, the current queries correspond to key positions 4 and 5.
    data = fixture("matrix")
    data["matrix"]["cells"] = [
        ["visible", "visible", "visible", "visible", "blocked"],
        ["visible", "visible", "visible", "visible", "visible"],
    ]
    data["matrix"]["rule"] = grounded("MOCK q1 对应第 4 个键位置，q2 对应第 5 个键位置。")
    spec = MechanismSpec.model_validate(data)
    integrity = check_integrity(spec, chunks=CHUNKS, source_binding="MOCK-binding")
    for width in (320, 860):
        drawing = render(spec, integrity=integrity, original_goal="MOCK rectangular mask", width=width)
        svg = fromstring(drawing.svg)
        labels = [element.text for element in svg.iter("{http://www.w3.org/2000/svg}text")]
        assert [label for label in labels if label in {"q1", "q2", "q3"}] == ["q1", "q2"]
        assert [label for label in labels if label in {"k1", "k2", "k3", "k4", "k5", "k6"}] == [
            "k1", "k2", "k3", "k4", "k5"]
        assert [label for label in labels if label in {"可见", "屏蔽"}] == ["可见"] * 4 + ["屏蔽"] + ["可见"] * 5
        assert not drawing.verified_delivery


def test_semantic_binding_coverage_threshold_and_original_goal_are_independent_gates():
    spec = MechanismSpec.model_validate(fixture())
    integrity = check_integrity(spec, chunks=CHUNKS, source_binding="MOCK-binding")
    # LIVE enum here is a synthetic validation fixture, not a provider receipt.
    valid = report(spec, mode="LIVE")
    require_semantic_acceptance(spec, integrity, valid, original_goal="MOCK goal")
    for checks in [valid.prediction.checks[:-1], valid.prediction.checks + [valid.prediction.checks[0]]]:
        bad = valid.model_copy(update={"prediction": valid.prediction.model_copy(update={"checks": checks})})
        with pytest.raises(ValueError, match="coverage"):
            require_semantic_acceptance(spec, integrity, bad, original_goal="MOCK goal")
    bad_checks = [c.model_copy(update={"confidence": .74}) for c in valid.prediction.checks]
    with pytest.raises(ValueError, match="semantic_review_failed"):
        require_semantic_acceptance(spec, integrity, valid.model_copy(update={
            "prediction": valid.prediction.model_copy(update={"checks": bad_checks})}), original_goal="MOCK goal")
    with pytest.raises(ValueError, match="goal_changed"):
        require_semantic_acceptance(spec, integrity, valid, original_goal="MOCK changed")


def test_escaped_svg_html_and_render_failure_do_not_execute_generated_content():
    data = fixture()
    data["nodes"][0]["label"] = grounded('<script>alert("MOCK")</script> & 中文长标签' * 4)
    spec = MechanismSpec.model_validate(data)
    integrity = check_integrity(spec, chunks=CHUNKS, source_binding="MOCK-binding")
    drawing = render(spec, integrity=integrity, original_goal="MOCK", width=320)
    assert "<script>" not in drawing.svg and "&lt;script&gt;" in drawing.svg
    assert "<foreignObject" not in drawing.svg and "href=" not in drawing.svg
    with pytest.raises(RenderError, match="backend_unavailable"):
        render(spec, integrity=integrity, original_goal="MOCK", backend="origin")
    changed = MechanismSpec.model_validate(data | {"revision": 2})
    with pytest.raises(RenderError, match="stale"):
        render(changed, integrity=integrity, original_goal="MOCK")
    assert drawing.cache_key != render(spec, integrity=integrity, original_goal="MOCK new", width=320).cache_key
    assert json.loads(spec.model_dump_json())["nodes"][0]["label"]["text"].startswith("<script>")


def test_shared_wrap_keeps_technical_tokens_and_chinese_punctuation_readable():
    value = "Pre-LN 采用 LayerNorm，Post-LN 属于 Transformer 变体。"
    lines = wrap(value, 20)
    assert "".join(lines).replace(" ", "") == value.replace(" ", "")
    assert any("LayerNorm" in line for line in lines) and any("Transformer" in line for line in lines)
    assert all(not line.startswith(tuple("，。；：！？、）】》")) for line in lines)
    symbol = "UnboundedSymbolWithoutBreaks" * 5
    wrapped = wrap(symbol, 12)
    assert "".join(wrapped) == symbol and all(len(line) <= 12 for line in wrapped)


@pytest.mark.parametrize("width", [320, 860])
def test_svg_positions_supported_scripts_and_preserves_literal_notation(width):
    data = fixture("comparison")
    expression = "先计算R^d_{Θ,m}，再计算 y_{n-1}、z^{abc}_{i} 和 t_i^{2}。"
    literal = r"cache_position、x^2、q_i、`x^{2}`、x_{a + y^{2}}、\(j_{k}\)。"
    data["comparisons"][0]["mechanism"] = grounded(expression)
    data["comparisons"][1]["mechanism"] = grounded(literal)
    spec = MechanismSpec.model_validate(data)
    integrity = check_integrity(spec, chunks=CHUNKS, source_binding="MOCK-binding")
    drawing = render(spec, integrity=integrity, original_goal="MOCK goal", width=width)
    svg = fromstring(drawing.svg)
    text = svg.findall(".//{*}text")
    shifts = [(span.get("baseline-shift"), span.text) for node in text for span in node if span.get("baseline-shift")]
    assert shifts == [("super", "d"), ("sub", "Θ,m"), ("sub", "n-1"), ("super", "abc"), ("sub", "i"),
                      ("super", "2"), ("sub", "i")]
    assert any("R^d_{Θ,m}" in (node.get("aria-label") or "") for node in text)
    assert expression in drawing.description and literal in drawing.description
    plain = "".join(node.text or "" for node in text if not len(node))
    for token in ("cache_position", "x^2", "q_i", "`x^{2}`", "x_{a + y^{2}}", r"\(j_{k}\)"):
        assert token.replace(" ", "") in plain.replace(" ", "")


def test_inline_script_pair_stays_together_on_wrapped_lines():
    pairs = ["R^d_{Θ,m}", "R^d_{Θ,n}", "A^{12345}_{v}", "B_{abcd}^{x}"]
    goal = "计算式「" + " + ".join(pairs) + "」，然后代入。"
    lines = wrap(goal, 12)
    assert len(lines) > 2
    assert all(any(symbol in line for line in lines) for symbol in pairs)
    assert "".join(lines).replace(" ", "") == goal.replace(" ", "")
    unsupported = "x^{morethan12letters}_i"
    assert "".join(wrap(unsupported, 8)) == unsupported


def test_six_grounded_summary_items_remain_bounded_and_all_get_reviewed():
    data = fixture("matrix")
    data["summary"] = [grounded("MOCK bounded explanation " + str(i)) for i in range(6)]
    spec = MechanismSpec.model_validate(data)
    assert all("/summary/" + str(i) in spec.targets() for i in range(6))
    data["summary"].append(grounded("MOCK beyond bound"))
    with pytest.raises(ValueError):
        MechanismSpec.model_validate(data)
