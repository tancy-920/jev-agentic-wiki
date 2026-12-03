"""Turn local document blocks into reviewable notes and stable PDF page previews."""

import hashlib
import json
import os
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from threading import Lock

from frontend.wiki_graph_photo import import_photo
from jev_rag.wiki_graph import (
    MAX_DEPTH,
    MAX_DOCUMENT_CONTENT,
    MAX_NODES,
    Graph,
    GraphError,
    Node,
    PdfLine,
    Region,
)

PDF_LIMIT = 20 * 1024 * 1024
PDF_PAGE_LIMIT = 8
PDF_READER = Path(__file__).resolve().parents[1] / "scripts/read_wiki_graph_pdf.py"
PDF_LOCK = Lock()
NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+)*)(?:[.、)]?\s+|[、)]|(?=[\u3400-\u9fff]))")
FORMULA_AS_HEADING = re.compile(r"^[A-Za-z][\w.]{0,31}\s*\([^)]{1,90}\)\s*[=＝]")
CONTINUED_TABLE = re.compile(r"\s*[(（]\s*(?:continued|cont\.?|续|续表)\s*[)）]\s*$", re.IGNORECASE)
TEXT_BLOCKS = {"text", "list", "code", "quote", "paragraph_title", "doc_title"}


class TableCells(HTMLParser):
    """Read table text without passing generated HTML to the browser."""

    def __init__(self):
        super().__init__()
        self.rows = []
        self.cell = None
        self.spans = {}
        self.column = 0

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
            self.column = 0
        elif tag in {"td", "th"} and self.rows:
            self._skip_spans()
            self.cell = []
            attrs = dict(attrs)
            self.width = self._size(attrs.get("colspan"))
            self.height = self._size(attrs.get("rowspan"))
        elif self.cell is not None and tag in {"sup", "sub", "br"}:
            self.cell.append({"sup": "^", "sub": "_", "br": " "}[tag])

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self.cell is not None:
            self.rows[-1].extend([" ".join("".join(self.cell).split()), *([""] * (self.width - 1))])
            if self.height > 1:
                for column in range(self.column, self.column + self.width):
                    self.spans[column] = len(self.rows) + self.height - 1
            self.column += self.width
            self.cell = None
        elif tag == "tr" and self.rows:
            self._skip_spans()

    @staticmethod
    def _size(value):
        return min(max(int(value), 1), 50) if value and re.fullmatch(r"[0-9]{1,3}", value) else 1

    def _skip_spans(self):
        while self.spans.get(self.column, 0) >= len(self.rows):
            self.rows[-1].append("")
            self.column += 1


def content_text(value):
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return ""
    parts = []
    for child in value:
        text = content_text(child.get("content"))
        styles = child.get("styles", ())
        if "superscript" in styles or "subscript" in styles:
            text = ("^" if "superscript" in styles else "_") + text
        if child.get("type") in {"list_item", "code_line"}:
            text += "\n"
        parts.append(text)
    return "".join(parts)


def block_source(block, page):
    kind = block.get("type")
    content = block.get("content")
    text = content_text(content)
    label = text
    if kind in {"table", "image", "chart"}:
        caption = next((content_text(child.get("content")) for child in content or ()
                        if child.get("type", "").endswith("_caption")), "")
        label = caption or ("表格" if kind == "table" else "插图")
        if kind == "table":
            table = TableCells()
            html = next((child.get("content", "") for child in content or ()
                         if child.get("type") == "table_body"), "")
            if isinstance(html, str):
                table.feed(html)
            text = "\n".join("\t".join(row) for row in table.rows)
        else:
            kind, text = "figure", caption
    elif kind == "equation":
        label = f"公式（第 {page} 页）"
    elif kind in TEXT_BLOCKS:
        if not text.strip():
            return None
        kind = "heading" if kind in {"doc_title", "paragraph_title"} else "text"
    else:
        return None
    box = block.get("bbox")
    if not box:
        box = (0, 0, 1, 1)
    left, top, right, bottom = box
    if len(text) > MAX_DOCUMENT_CONTENT:
        raise GraphError(f"第 {page} 页有内容过长的区域，请分拆 PDF 后重试。")
    return label, PdfLine(
        page=page, kind=kind, text=text,
        region=Region(left=left, top=top, right=right, bottom=bottom),
    )


def concise(text, limit=85):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def continues_table(previous, source, first_caption, caption, parser_flag):
    if previous.page + 1 != source.page or not previous.text or not source.text:
        return False
    widths = {row.count("\t") + 1 for text in (previous.text, source.text) for row in text.split("\n")}
    if len(widths) != 1 or min(widths) < 2:
        return False
    left, right = previous.region, source.region
    if max(abs(left.left - right.left), abs(left.right - right.right)) > 0.04:
        return False
    # Explicit continuation captions also link pages parsed in different tiers.
    first_name = CONTINUED_TABLE.sub("", first_caption).casefold()
    name = CONTINUED_TABLE.sub("", caption).casefold()
    if caption != "表格" and name != first_name:
        return False
    return parser_flag is True or bool(CONTINUED_TABLE.search(caption))


def scanned_page_nodes(image, page, group, local_recognizer):
    recognized = import_photo(image, local_recognizer=local_recognizer)
    # The document root and scan-page wrapper take two levels. Keep every
    # recognized line and attach over-deep lines to the nearest fitting ancestor.
    parents = {node.id: node.parent for node in recognized.nodes}
    nodes = []
    for node in recognized.nodes:
        ancestors = []
        parent = node.parent
        while parent is not None:
            ancestors.append(parent)
            parent = parents[parent]
        if len(ancestors) >= MAX_DEPTH - 2:
            ancestors = ancestors[-(MAX_DEPTH - 3):]
        parent = group + ancestors[0] if ancestors else group
        kind = "heading" if node.relation == "title" else "text"
        nodes.append(Node(id=group + node.id, parent=parent, relation="source", text=node.text,
                          needs_review=True, source=PdfLine(page=page, kind=kind,
                              text=node.source.text, region=node.source.region)))
    return nodes, recognized.incomplete_ocr


def build_pdf_graph(result, source_sha256, name, images, *, local_recognizer=None):
    pages = tuple(result["pages"])
    blocks = result["blocks"]
    scans = set(result["scans"])
    title = next((block_source(block, page) for page in pages for block in blocks.get(str(page), ())
                  if block.get("type") == "doc_title" and content_text(block.get("content")).strip()), None)
    file_name = concise(PureWindowsPath(name).stem)
    nodes = [Node(id=1, relation="title", text=(concise(title[0]) if title else file_name) or "PDF 笔记",
                  source=title[1] if title else None)]
    headings = [(0, 1)]
    incomplete = False
    last_table = None
    table_captions = {}
    for page in pages:
        previous_table, last_table = last_table, None
        if page in scans:
            group = len(nodes) + 1
            nodes.append(Node(id=group, parent=1, relation="source", text=f"第 {page} 页扫描内容",
                              source=PdfLine(page=page, kind="heading", text="",
                                             region=Region(left=0, top=0, right=1, bottom=1))))
            outline, partial = scanned_page_nodes(images[page], page, group, local_recognizer)
            nodes.extend(outline)
            incomplete |= partial
            continue
        equation = 0
        first_body = True
        for block in blocks[str(page)]:
            parsed = block_source(block, page)
            if not parsed or parsed == title:
                continue
            raw_label, source = parsed
            label = concise(raw_label)
            identifier = len(nodes) + 1
            formula_as_heading = source.kind == "heading" and bool(FORMULA_AS_HEADING.match(source.text))
            if formula_as_heading:
                source = source.model_copy(update={"kind": "text"})
            if source.kind == "heading":
                numbered = NUMBERED_HEADING.match(label)
                depth = numbered[1].count(".") + 1 if numbered else max(1, (block.get("level") or 2) - 1)
                depth = min(depth, MAX_DEPTH - 2)
                while headings[-1][0] >= depth:
                    headings.pop()
            # Floated figures and tables may appear before the section that refers to them.
            parent = 1 if source.kind in {"table", "figure"} else headings[-1][1]
            if source.kind == "table":
                caption = " ".join(raw_label.split())
                table_captions[identifier] = caption
                if first_body and previous_table:
                    start = previous_table.source.table_start or previous_table.id
                    if continues_table(previous_table.source, source, table_captions[start],
                                       caption, block.get("continues_prev")):
                        parent = start
                        source = source.model_copy(update={"table_start": start})
                        label = f"续表（第 {page} 页）"
            if source.kind == "heading":
                headings.append((depth, identifier))
            if source.kind == "equation":
                equation += 1
                label = f"公式 {equation}（第 {page} 页）"
            nodes.append(Node(id=identifier, parent=parent, relation="source", text=label, source=source,
                              needs_review=formula_as_heading or source.kind in {"heading", "equation", "table"}))
            # Flash can emit a bottom page number as a normal text block on selected ranges.
            if source.kind != "text" or source.region.top < 0.90 or source.text.strip() != str(page):
                first_body = False
                last_table = nodes[-1] if source.kind == "table" else None
    if len(nodes) > MAX_NODES:
        raise GraphError(f"本次内容超过 {MAX_NODES} 个节点。请缩小页码范围。")
    if len(nodes) == 1 and not title:
        raise GraphError("所选页未读到文字、公式或图片。请选择其他页。")
    return Graph(source_sha256=source_sha256, source_origin="pdf", pdf_pages=pages,
                 incomplete_ocr=incomplete, nodes=tuple(nodes))


def import_pdf(data, *, name, pages, formulas, runtime, models, local_recognizer):
    if len(data) > PDF_LIMIT or not data.startswith(b"%PDF-"):
        raise GraphError("请选择不超过 20 MB 的有效 PDF。")
    if not PDF_LOCK.acquire(blocking=False):
        raise GraphError("本机正在读取另一份 PDF，请稍后再试。")
    try:
        with TemporaryDirectory(prefix="jev-pdf-") as directory:
            folder = Path(directory)
            source = folder / "source.pdf"
            source.write_bytes(data)
            config = folder / "config.yaml"
            config.write_text(json.dumps({"model": {
                "source": "local", "base_dir": str(models), "small_backend": "onnx",
            }}), encoding="utf-8")
            env = {key: value for key, value in os.environ.items() if not key.upper().startswith("MINERU_")}
            env.update(PYTHONPATH=str(runtime), PYTHONUTF8="1", MINERU_HOME=str(folder), MINERU_CONFIG=str(config),
                       MINERU_MODEL_ONNX_DEVICE="cpu", MINERU_TELEMETRY_DISABLED="1")
            subprocess.run(
                [sys.executable, str(PDF_READER), str(source), str(folder),
                 f"--pages={pages.strip()}", f"--formulas={formulas.strip()}", f"--limit={PDF_PAGE_LIMIT}"],
                env=env, capture_output=True, check=True, timeout=145,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            if result.get("error"):
                raise GraphError(result["error"])
            images = {page: (folder / f"page-{page}.png").read_bytes() for page in result["pages"]}
        return build_pdf_graph(result, hashlib.sha256(data).hexdigest(), name, images,
                               local_recognizer=local_recognizer), images
    except subprocess.TimeoutExpired as error:
        raise GraphError("PDF 读取超时，请缩小页码范围或减少公式页。") from error
    except GraphError:
        raise
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as error:
        raise GraphError("无法读取 PDF，请检查是否为有效文件，或缩小页码范围重试。") from error
    finally:
        PDF_LOCK.release()
