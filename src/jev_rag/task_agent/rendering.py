"""Deterministic geometry only. No generated SVG/JS, URLs, scripts or evaluation."""

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

from .mechanisms import require_semantic_acceptance

TEMPLATE_VERSION = "technical-svg-v4"
INK, ACCENT, MUTED, LINE, SOFT = "#183c37", "#176450", "#536e67", "#dbe5df", "#e6f0eb"
EDGE_LABELS = {"data": "数据流", "order": "执行顺序", "dependency": "依赖",
               "reference": "共享或引用", "iteration": "迭代"}
CELL_LABELS = {"visible": "可见", "blocked": "屏蔽", "not_applicable": "不适用"}
MATRIX_PRESENTATION = {"rows": "query", "columns": "key", "row_label_prefix": "q",
                       "column_label_prefix": "k", "symbolic_index_start": 1,
                       "row_axis_text": "query 位置（显示矩阵的行）",
                       "column_axis_text": "key 位置（显示矩阵的列）"}
COMPARISON_PRESENTATION = {"structure": "comparison_table", "ports": False,
    "wide_columns": ["variant", "mechanism"], "optional_column": "condition",
    "narrow_layout": "stacked variants"}
PLAIN_TOKEN = re.compile(r"\[\d{1,2}\]|[A-Za-z0-9_]+(?:[-/.][A-Za-z0-9_]+)*|[^\S\n]+|\n|.")
MATH_LETTER = "A-Za-zΑ-Ωα-ω"
BRACED_SCRIPT = rf"\{{[{MATH_LETTER}0-9,=+−-]{{1,12}}\}}"
SINGLE_SCRIPT = rf"[{MATH_LETTER}0-9]"
# Require a brace somewhere so identifiers such as q_i and code such as x^2 stay literal.
INLINE_RUN = re.compile(
    r"`+[^`\n]*(?:`+|(?=\n|$))|\\\([^\n]*?(?:\\\)|(?=\n|$))|"
    r"\\\[[^\n]*?(?:\\\]|(?=\n|$))|\${1,2}[^$\n]+\${1,2}|"
    rf"(?<![{MATH_LETTER}0-9_./\\^{{])(?P<base>[{MATH_LETTER}])"
    rf"(?P<scripts>\^(?:{BRACED_SCRIPT}|{SINGLE_SCRIPT})_{BRACED_SCRIPT}|"
    rf"_{BRACED_SCRIPT}\^(?:{BRACED_SCRIPT}|{SINGLE_SCRIPT})|"
    rf"\^{BRACED_SCRIPT}_{SINGLE_SCRIPT}|_{SINGLE_SCRIPT}\^{BRACED_SCRIPT}|[\^_]{BRACED_SCRIPT})"
    rf"(?![{MATH_LETTER}0-9_\^{{])"
)
SCRIPT_PART = re.compile(rf"([\^_])({BRACED_SCRIPT}|{SINGLE_SCRIPT})")


class RenderError(ValueError):
    pass


@dataclass(frozen=True)
class ScriptedSymbol:
    source: str
    base: str
    upper: str
    lower: str


def _plain_tokens(value, capacity):
    for token in PLAIN_TOKEN.findall(value):
        if len(token) > capacity and re.fullmatch(r"[A-Za-z0-9_./-]+", token):
            yield from (token[index:index + capacity] for index in range(0, len(token), capacity))
        else:
            yield token


def _tokens(value, capacity):
    offset, brace_depth = 0, 0
    for match in INLINE_RUN.finditer(value):
        prefix = value[offset:match.start()]
        yield from _plain_tokens(prefix, capacity)
        for brace in re.findall(r"[{}]", prefix):
            brace_depth = max(0, brace_depth + (1 if brace == "{" else -1))
        source = match.group()
        if match["base"] and brace_depth == 0:
            scripts = {mark: content.strip("{}") for mark, content in SCRIPT_PART.findall(match["scripts"])}
            symbol = ScriptedSymbol(source, match["base"], scripts.get("^", ""), scripts.get("_", ""))
            if _width(symbol) <= capacity:
                yield symbol
                offset = match.end()
                continue
        yield from _plain_tokens(source, capacity)
        offset = match.end()
    yield from _plain_tokens(value[offset:], capacity)


def _width(token):
    if isinstance(token, ScriptedSymbol):
        # Reserve the base and the wider of the two scripts in the wrap budget.
        return 2 + max(len(token.upper), len(token.lower))
    return sum(0 if unicodedata.combining(c) else (2 if unicodedata.east_asian_width(c) in "WF" else 1)
               for c in token)


def _plain(line):
    return "".join(token.source if isinstance(token, ScriptedSymbol) else token for token in line)


def _wrap_runs(value, capacity):
    lines, line, used = [], [], 0
    closing, opening = "，。；：！？、）》】〕〉…,.!?;:%)]}", "（《【〔〈([{"
    for token in _tokens(value, capacity):
        plain = isinstance(token, str)
        size = _width(token)
        if token == "\n" or (used + size > capacity and line and not (plain and len(token) == 1 and token in closing)):
            carry = []
            if isinstance(line[-1], str) and len(line[-1]) == 1 and line[-1] in opening:
                carry.append(line.pop())
            if line and isinstance(line[-1], str) and line[-1].isspace():
                line.pop()
            lines.append(line)
            line, used = carry, 2 if carry else 0
        if token != "\n" and (line or not (plain and token.isspace())):
            line.append(token)
            used += size
        elif token == "\n":
            line, used = [], 0
    if line:
        lines.append(line)
    return lines or [[]]


def wrap(text, capacity):
    """Wrap technical text while preserving the source spelling of each line."""
    return [_plain(line) for line in _wrap_runs(text, capacity)]


def element(parent, name, **attrs):
    return SubElement(parent, name, {key.replace("_", "-"): str(value) for key, value in attrs.items()})


def text(parent, value, x, y, *, size=16, weight=400, fill=INK):
    node = element(parent, "text", x=x, y=y, font_size=size, font_weight=weight, fill=fill)
    node.text = value
    return node


def _draw_line(parent, runs, x, y, *, size, weight=400, fill=INK):
    if all(isinstance(run, str) for run in runs):
        return text(parent, _plain(runs), x, y, size=size, weight=weight, fill=fill)
    node = text(parent, None, x, y, size=size, weight=weight, fill=fill)
    node.set("xml:space", "preserve")
    node.set("aria-label", _plain(runs))
    pending_space = 0
    for run in runs:
        attrs = {"dx": pending_space} if pending_space else {}
        pending_space = 0
        if isinstance(run, str):
            if attrs:
                element(node, "tspan", **attrs).text = run
            elif len(node):
                node[-1].tail = (node[-1].tail or "") + run
            else:
                node.text = (node.text or "") + run
            continue
        element(node, "tspan", font_style="italic", **attrs).text = run.base
        upper_width, lower_width = (round(len(script) * size * .46, 2) for script in (run.upper, run.lower))
        if run.upper:
            element(node, "tspan", baseline_shift="super", font_size="75%",
                    textLength=upper_width, lengthAdjust="spacingAndGlyphs").text = run.upper
        if run.lower:
            element(node, "tspan", baseline_shift="sub", font_size="75%", dx=-upper_width,
                    textLength=lower_width, lengthAdjust="spacingAndGlyphs").text = run.lower
            pending_space = max(0, upper_width - lower_width)
    return node


def block(parent, value, x, y, width, *, size=16, weight=400, fill=INK):
    lines = _wrap_runs(value, max(4, int(width / (size * .56))))
    for index, line in enumerate(lines):
        _draw_line(parent, line, x, y + index * (size + 8), size=size, weight=weight, fill=fill)
    return len(lines) * (size + 8)


@dataclass(frozen=True)
class RenderedMechanism:
    svg: str
    description: str
    width: int
    height: int
    cache_key: str
    spec_sha256: str
    source_binding: str
    template_version: str
    template_sha256: str
    verified_delivery: bool
    embedded: bool = False


def describe(spec):
    parts = [spec.topic.text, "变体：" + spec.variant.text]
    parts += [s.text for s in spec.summary]
    parts += ["条件：" + c.text for c in spec.conditions]
    parts += ["说明：" + c.text for c in spec.reading_notes]
    endpoints = {(node.node_id, port.port_id): f"{node.label.text}（{port.label.text}）"
                 for node in spec.nodes for port in node.inputs + node.outputs}
    for number, edge in enumerate(spec.edges, 1):
        source = endpoints[edge.source_node, edge.source_port]
        target = endpoints[edge.target_node, edge.target_port]
        parts.append(f"[{number}] {source} → {target}（{EDGE_LABELS[edge.kind]}）：{edge.label.text}")
    for row in spec.comparisons:
        condition = f"；条件：{row.condition.text}" if row.condition else ""
        parts.append(f"{row.name.text}：{row.mechanism.text}{condition}")
    if spec.matrix:
        matrix = spec.matrix
        parts += ["行轴：" + matrix.row_axis.text, "列轴：" + matrix.column_axis.text, matrix.rule.text,
                  "符号位置示意，不是性能测量。"]
        for index, row in enumerate(matrix.cells):
            parts.append(f"q{index + 1}：" + "，".join(CELL_LABELS[c] for c in row))
    for quantity in spec.quantities:
        parts.append("；".join(getattr(quantity, field).text for field in
                              ["value", "unit", "dimensions", "scope", "basis"]))
    return "\n".join(parts)


def render(spec, *, integrity, original_goal, width=860, backend="svg", review=None,
           verified=False, embedded=False):
    if backend != "svg":
        raise RenderError("render_backend_unavailable")
    if type(width) is not int or not 320 <= width <= 1440:
        raise RenderError("render_width_out_of_bounds")
    if not integrity.passed or integrity.spec_sha256 != spec.digest():
        raise RenderError("mechanism_integrity_failed_or_stale")
    if verified:
        require_semantic_acceptance(spec, integrity, review, original_goal=original_goal)
    if spec.matrix:
        width = max(width, 96 + 52 * len(spec.matrix.cells[0]))
    svg = Element("svg", {"xmlns": "http://www.w3.org/2000/svg", "role": "img",
                          "aria-labelledby": "mechanism-title mechanism-description",
                          "font-family": "Segoe UI,PingFang SC,Microsoft YaHei,sans-serif"})
    if spec.kind == "comparison":
        svg.set("aria-labelledby", "mechanism-title")
        svg.set("aria-describedby", "mechanism-description")
    element(svg, "title", id="mechanism-title").text = spec.topic.text
    description = describe(spec)
    element(svg, "desc", id="mechanism-description").text = description
    defs = element(svg, "defs")
    marker = element(defs, "marker", id="arrow", markerWidth=8, markerHeight=8,
                     refX=7, refY=4, orient="auto", markerUnits="userSpaceOnUse")
    element(marker, "path", d="M0 0 L8 4 L0 8 Z", fill=ACCENT)
    background = element(svg, "rect", width=width, height=1, fill="#ffffff")
    status = "已通过独立语义检查 · 非人工真值" if verified else "预览草稿 · 尚未通过语义验收"
    y = 28
    if not embedded:
        y += block(svg, spec.topic.text, 24, y, width - 48, size=22, weight=650)
        if spec.kind in {"cache", "matrix"}:
            y += block(svg, status, 24, y + 4, width - 48, size=14, fill=MUTED) + 12
        y += block(svg, "变体：" + spec.variant.text, 24, y, width - 48, size=14, fill=MUTED) + 12
        if spec.kind == "flow":
            for statement in spec.summary:
                y += block(svg, statement.text, 24, y, width - 48, size=15) + 8
    if spec.kind in {"flow", "cache"}:
        y = _graph(svg, spec, y, width)
    elif spec.kind == "comparison":
        y = _comparison(svg, spec, y, width)
    else:
        y = _matrix(svg, spec, y, width)
    y += 20
    if spec.edges:
        y += block(svg, "连线说明 · 同一编号对应一个输出和它传入的位置。",
                   24, y, width - 48, size=14, weight=600) + 8
        for number, edge in enumerate(spec.edges, 1):
            y += block(svg, f"[{number}] {EDGE_LABELS[edge.kind]}：{edge.label.text}",
                       24, y, width - 48, size=14) + 8
    for note in ([] if embedded else spec.reading_notes):
        y += block(svg, "说明：" + note.text, 24, y, width - 48, size=14) + 8
    for quantity in spec.quantities:
        for label, field in [("数值或公式", "value"), ("单位", "unit"), ("维度", "dimensions"),
                             ("范围", "scope"), ("计算依据", "basis")]:
            y += block(svg, label + "：" + getattr(quantity, field).text,
                       24, y, width - 48, size=14) + 8
    for condition in ([] if embedded else spec.conditions):
        y += block(svg, "条件：" + condition.text, 24, y, width - 48, size=14, fill=MUTED) + 8
    # Draft status remains inside downloaded SVG, not just in the surrounding UI.
    y += block(svg, status, 24, y + 8, width - 48, size=13, fill=MUTED) + 24
    if y > 14000:
        raise RenderError("mechanism_requires_staged_views")
    height = int(y)
    background.set("height", str(height))
    svg.set("viewBox", f"0 0 {width} {height}")
    svg.set("width", str(width))
    svg.set("height", str(height))
    template_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    binding = {"spec": spec.digest(), "sources": integrity.source_binding,
               "goal": original_goal, "template": template_hash, "width": width,
               "backend": backend, "verified": verified,
               "embedded": embedded,
               "review": review.model_dump() if verified else None}
    key = hashlib.sha256(json.dumps(binding, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return RenderedMechanism(tostring(svg, encoding="unicode"), description, width, height,
                             key, spec.digest(), integrity.source_binding, TEMPLATE_VERSION,
                             template_hash, verified, embedded)


def _graph(svg, spec, y, width):
    left, node_width, positions = 74, width - 100, {}
    port_numbers = defaultdict(list)
    for number, edge in enumerate(spec.edges, 1):
        port_numbers[edge.source_node, edge.source_port].append(number)
        port_numbers[edge.target_node, edge.target_port].append(number)
    port_y = {}
    stage_labels = {stage.stage_id: stage.label.text for stage in spec.stages}
    last_stage = None
    for node in spec.nodes:
        stage_lines = []
        if node.stage_id != last_stage:
            label = stage_labels[node.stage_id]
            if spec.kind != "flow" or label != spec.variant.text:
                stage_lines = _wrap_runs(label, max(4, int((node_width - 28) / 8)))
            last_stage = node.stage_id
        start = y
        label_lines = _wrap_runs(node.label.text, max(4, int((node_width-28) / 9)))
        port_lines = []
        label_y = start + 28 + len(stage_lines) * 22
        py = label_y + len(label_lines) * 26
        for prefix, ports in [("输入", node.inputs), ("输出", node.outputs)]:
            for port in ports:
                key = (node.node_id, port.port_id)
                port_y[key] = py + len(port_lines) * 22 - 5
                numbers = "".join(f" [{number}]" for number in port_numbers.get(key, ()))
                port_lines += _wrap_runs(prefix + "：" + port.label.text + numbers,
                                         max(4, int((node_width - 28) / 8)))
        height = py - start + len(port_lines) * 22 + 8
        element(svg, "rect", x=left, y=start, width=node_width, height=height, rx=12,
                fill=SOFT, stroke=LINE)
        for index, line in enumerate(stage_lines):
            _draw_line(svg, line, left + 14, start + 26 + index * 22, size=14, weight=600, fill=ACCENT)
        for index, line in enumerate(label_lines):
            _draw_line(svg, line, left + 14, label_y + index * 26, size=17, weight=600)
        for index, line in enumerate(port_lines):
            _draw_line(svg, line, left + 14, py + index * 22, size=14, fill=MUTED)
        positions[node.node_id] = (start, start + height)
        y += height + 58
    _draw_graph_links(svg, spec, positions, port_y, left, node_width)
    return y - 32


def _draw_graph_links(svg, spec, positions, port_y, left, node_width):
    adjacent = {(a.node_id, b.node_id) for a, b in zip(spec.nodes, spec.nodes[1:])}
    lanes = {x: [] for x in (18, 30, 42, 54)}
    used_endpoints = set()
    cx = left + node_width / 2
    for number, edge in enumerate(spec.edges, 1):
        pair = (edge.source_node, edge.target_node)
        if pair in adjacent:
            adjacent.remove(pair)
            start, end = positions[edge.source_node][1], positions[edge.target_node][0]
            path = f"M{cx} {start} L{cx} {end - 6}"
            text(svg, f"[{number}] {EDGE_LABELS[edge.kind]}", cx + 12, (start + end) / 2 + 4,
                 size=13, fill=MUTED)
        else:
            start = port_y[edge.source_node, edge.source_port]
            end = port_y[edge.target_node, edge.target_port]
            low, high = sorted((start, end))
            # Matching port numbers still represent the link when there is no clear route.
            if start in used_endpoints or end in used_endpoints:
                continue
            lane = next((x for x, intervals in lanes.items()
                         if all(high + 8 <= lo or low >= hi + 8 for lo, hi in intervals)), None)
            if lane is None:
                continue
            lanes[lane].append((low, high))
            used_endpoints.update((start, end))
            path = f"M{left} {start} H{lane} V{end} H{left - 4}"
        attrs = {"d": path, "fill": "none", "stroke": ACCENT, "stroke_width": 2,
                 "data-edge-id": edge.edge_id}
        if edge.kind != "reference":
            attrs["marker_end"] = "url(#arrow)"  # Fixed internal marker, never model SVG/URL.
        if edge.kind in {"reference", "dependency", "iteration", "order"}:
            attrs["stroke_dasharray"] = {"reference": "2 4", "dependency": "5 3",
                                        "iteration": "7 4", "order": "9 4"}[edge.kind]
        element(svg, "path", **attrs)


def _comparison(svg, spec, y, width):
    if width < 520:
        for row in spec.comparisons:
            element(svg, "line", x1=24, x2=width-24, y1=y, y2=y, stroke=LINE)
            y += block(svg, row.name.text, 24, y+28, width-48, size=17, weight=650) + 20
            y += block(svg, "机制", 24, y, width-48, size=13, fill=MUTED) + 2
            y += block(svg, row.mechanism.text, 24, y, width-48, size=15) + 12
            if row.condition:
                y += block(svg, "适用条件", 24, y, width-48, size=13, fill=MUTED) + 2
                y += block(svg, row.condition.text, 24, y, width-48, size=14)
            y += 24
        return y
    has_conditions = any(row.condition for row in spec.comparisons)
    name_width = int((width-48)*.22)
    widths = [name_width, int((width-48)*.42)] if has_conditions else [name_width]
    widths.append(width-48-sum(widths))
    xvalues = [24+sum(widths[:index]) for index in range(len(widths))]
    headers = ["变体", "机制", "适用条件"] if has_conditions else ["变体", "机制"]
    for name, x in zip(headers, xvalues, strict=True):
        text(svg, name, x+8, y+20, size=14, weight=650)
    y += 38
    for row in spec.comparisons:
        values = [row.name.text, row.mechanism.text]
        if has_conditions:
            values.append(row.condition.text if row.condition else "")
        element(svg, "line", x1=24, x2=width-24, y1=y, y2=y, stroke=LINE)
        heights = [block(svg, value, x+8, y+24, cell_width-16, size=14)
                   for value, x, cell_width in zip(values, xvalues, widths, strict=True) if value]
        y += max(heights) + 24
    return y


def _matrix(svg, spec, y, width):
    matrix = spec.matrix
    y += block(svg, "行："+matrix.row_axis.text, 24, y, width-48, size=14) + 8
    y += block(svg, "列："+matrix.column_axis.text, 24, y, width-48, size=14) + 16
    cols = len(matrix.cells[0])
    cell = min(68, int((width-80)/(cols+1)))
    left = 28
    for index in range(cols):
        text(svg, MATRIX_PRESENTATION["column_label_prefix"]+str(index+1), left+cell*(index+1)+6, y+20, size=14)
    y += 36
    for index, row in enumerate(matrix.cells):
        text(svg, MATRIX_PRESENTATION["row_label_prefix"]+str(index+1), left, y+cell/2+5, size=14)
        for col, value in enumerate(row):
            x = left+cell*(col+1)
            element(svg, "rect", x=x, y=y, width=cell, height=cell,
                    fill=SOFT if value == "visible" else "#f7f9f6", stroke="#ffffff")
            text(svg, CELL_LABELS[value], x+5, y+cell/2+5, size=13,
                 fill=INK if value == "visible" else MUTED)
        y += cell
    y += 28
    y += block(svg, "符号位置示意，非测量结果。" + matrix.rule.text,
               24, y, width-48, size=14, fill=MUTED)
    return y
