"""Accessible extension of the existing Wiki reading surface; no model requests."""

import base64
from html import escape
from pathlib import Path


def svg_uri(rendered):
    return "data:image/svg+xml;base64," + base64.b64encode(rendered.svg.encode()).decode()


def diagram_component(spec, desktop, narrow, *, provenance="预置结构示例，非模型自主生成",
                      embedded_desktop=None, embedded_narrow=None):
    if (desktop.spec_sha256 != spec.digest() or narrow.spec_sha256 != spec.digest()
            or desktop.verified_delivery != narrow.verified_delivery
            or desktop.source_binding != narrow.source_binding):
        raise ValueError("diagram_view_binding_changed")
    image_large, image_small = embedded_desktop or desktop, embedded_narrow or narrow
    for drawing in [image_large, image_small]:
        if (drawing.spec_sha256 != desktop.spec_sha256
                or drawing.source_binding != desktop.source_binding
                or drawing.verified_delivery != desktop.verified_delivery):
            raise ValueError("diagram_view_binding_changed")
    topic = escape(spec.topic.text)
    status = ("通过独立语义检查，仍非人工真值" if desktop.verified_delivery
              else "预览草稿 · 尚未通过模型语义验收")
    summaries = "".join("<p>" + escape(s.text) + "</p>" for s in spec.summary)
    notes = "".join("<li>"+escape(s.text)+"</li>" for s in spec.reading_notes)
    conditions = "".join("<li>"+escape(s.text)+"</li>" for s in spec.conditions)
    sources, seen = [], set()
    for target in spec.targets().values():
        for ref in target.sources:
            key = (ref.chunk_id, ref.quote)
            if key not in seen:
                seen.add(key)
                sources.append("<li><span class=source-id>"+escape(ref.chunk_id)+"</span><blockquote>"
                               +escape(ref.quote)+"</blockquote></li>")
    tables = ""
    if spec.comparisons:
        has_conditions = any(row.condition for row in spec.comparisons)
        rows = []
        for row in spec.comparisons:
            cells = [row.name, row.mechanism]
            if has_conditions:
                cells.append(row.condition)
            rows.append("<tr>" + "".join("<td>" + (escape(cell.text) if cell else "") + "</td>"
                                       for cell in cells) + "</tr>")
        condition_header = "<th scope=col>适用条件</th>" if has_conditions else ""
        tables = ("<div class=diagram-table><table><caption>结构化对比</caption>"
                  "<thead><tr><th scope=col>变体</th><th scope=col>机制</th>"
                  + condition_header + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")
    if spec.matrix:
        from jev_rag.task_agent.rendering import CELL_LABELS
        matrix = spec.matrix
        heads = "".join(f"<th scope=col>k{i+1}</th>" for i in range(len(matrix.cells[0])))
        rows = "".join(f"<tr><th scope=row>q{i+1}</th>"+"".join(
            "<td>"+CELL_LABELS[c]+"</td>" for c in row)+"</tr>" for i, row in enumerate(matrix.cells))
        tables = ("<div class=diagram-table><table><caption>行："+escape(matrix.row_axis.text)+
            "；列："+escape(matrix.column_axis.text)+"。符号位置示意，非测量结果。</caption>"
            "<thead><tr><th scope=col>query / key</th>"+heads+"</tr></thead><tbody>"+rows+"</tbody></table></div>")
    return (f'<section class="task-diagram" aria-label="{topic}"><header><h2>{topic}</h2>'
            f'<p class="diagram-status">{status}</p><p class="diagram-provenance">{escape(provenance)}</p>'
            f'</header><div class="diagram-answer">{summaries}</div>'
            f'<figure><picture><source media="(max-width: 600px)" srcset="{svg_uri(image_small)}">'
            f'<img src="{svg_uri(image_large)}" alt="{topic}。下方提供完整文字描述。" '
            f'width="{image_large.width}" height="{image_large.height}"></picture>'
            f'<figcaption>{escape(spec.variant.text)}</figcaption></figure>'
            f'<a class="diagram-download" href="{svg_uri(desktop)}" download="{spec.mechanism_id}.svg">下载 SVG</a>'
            + (f'<h3>适用条件</h3><ul>{conditions}</ul>' if conditions else '')
            + (f'<h3>读图说明</h3><ul>{notes}</ul>' if notes else '')
            + '<details><summary>查看完整文字与结构</summary><p class="diagram-description">'
            + escape(desktop.description)+'</p>'+tables+'</details>'
            + '<details><summary>查看原文依据</summary><p>引文与版本匹配是完整性检查，不等于语义支持。</p><ol>'
            + "".join(sources)+'</ol></details></section>')


def preview_document(components, *, title="Wiki 图文预览"):
    foundation = Path(__file__).with_name("design-system.css").read_text(encoding="utf-8")
    component_css = Path(__file__).with_name("task-diagram.css").read_text(encoding="utf-8")
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
            'img-src data:; style-src \'unsafe-inline\'">'
            '<title>'+escape(title)+'</title><style>'+foundation+component_css+'</style>'
            '<body><main class="diagram-reader"><h1>'+escape(title)+'</h1>'
            '<p>本地来源支持的候选示例。图文仍待独立语义验收；此页不发模型请求。</p>'
            +"".join(components)+'</main></body></html>')
