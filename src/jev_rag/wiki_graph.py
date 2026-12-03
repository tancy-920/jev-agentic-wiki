"""Local photo-note drafts and immutable, owner-scoped confirmations."""

import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from statistics import median
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

MAX_NODES = 100
MAX_DEPTH = 8
MAX_LINKS = 120
MAX_DOCUMENT_CONTENT = 12_000
OCR_ORIGINS = {"windows_ocr", "local_ocr"}
CONCEPT_LABELS = {
    "defines": "定义", "uses": "使用", "constrains": "约束",
    "derives": "推导出", "compares": "对照", "extends": "扩展",
}
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
HAN = r"[\u3400-\u9fff]"
NUMBER = re.compile(r"^(\d+(?:\s*\.\s*\d+)*)(?=\s|[.、)]|[\u3400-\u9fff]|$)")
CHINESE_SECTION = re.compile(r"^[一二三四五六七八九十]+\s*[、.]")
CIRCLED_SECTION = re.compile(r"^[①-⑳]")
PARENTHESIZED_SECTION = re.compile(r"^\([0-9]{1,2}\)\s*(?=[\u3400-\u9fff]|[A-Za-z]{2})")
FIRST_SECTION = re.compile(r"^(?:1\s*[.、)]|一\s*[、.])\s*(?=[^\W\d_])")
SENTENCE_MARK = re.compile(r"[:：、，。.;；=]")
FORMULA_MARK = re.compile(r"[=＝≠≈≤≥∫∑∏√÷±⊙×∠△∥⊥≅≡℃℉°²³]|\\[A-Za-z{}]|[{}^]\$|_\{")
BULLET = re.compile(r"^(?:[•●▪·]|[-*]\s)")
LIST_MARKS = str.maketrans("０１２３４５６７８９．（）", "0123456789.()")
OUTLINE_INDENT = 0.045
SUBSECTION_INDENT = 0.020


class GraphError(ValueError):
    pass


class GraphMissing(GraphError):
    pass


class GraphConflict(GraphError):
    pass


class GraphModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Region(GraphModel):
    left: Unit
    top: Unit
    right: Unit
    bottom: Unit

    @model_validator(mode="after")
    def positive_area(self):
        if self.left >= self.right or self.top >= self.bottom:
            raise ValueError("来源区域必须有正面积。")
        return self

    @property
    def height(self):
        return self.bottom - self.top


class NoteLine(GraphModel):
    text: Label
    region: Region
    manual: bool = False


class PdfLine(NoteLine):
    text: str = Field(max_length=MAX_DOCUMENT_CONTENT)
    page: int = Field(ge=1, strict=True)
    kind: Literal["heading", "text", "equation", "table", "figure"]
    table_start: int | None = Field(default=None, ge=1, strict=True)


class WordImage(GraphModel):
    filename: str = Field(pattern=r"^[a-f0-9]{64}\.(?:png|jpg)$")
    alt: str = Field(default="", max_length=300)


class WordLine(GraphModel):
    text: str = Field(max_length=MAX_DOCUMENT_CONTENT)
    block: int = Field(ge=1, strict=True)
    ordinal: int = Field(ge=1, strict=True)
    kind: Literal["heading", "text", "table", "equation", "image"]
    images: tuple[WordImage, ...] = Field(default=(), max_length=32)


class Suggestion(GraphModel):
    parent: int
    reason: str


class Node(GraphModel):
    id: int
    text: Label
    source: PdfLine | WordLine | NoteLine | None = None
    parent: int | None = None
    relation: Literal["title", "source", "unclassified", "user"] = "unclassified"
    suggestion: Suggestion | None = None
    needs_review: bool = False
    pdf_content: str | None = Field(default=None, max_length=MAX_DOCUMENT_CONTENT)
    pdf_join_row: int | None = Field(default=None, ge=0, le=1, strict=True)
    word_content: str | None = Field(default=None, max_length=MAX_DOCUMENT_CONTENT)


def pdf_table_start(node):
    source = node.source
    return (source.table_start or node.id) if isinstance(source, PdfLine) and source.kind == "table" else None


def pdf_join_candidate(node, nodes):
    """Return the previous table node and the leading row index for review."""
    start = pdf_table_start(node)
    if start is None or start == node.id:
        return None
    tables = sorted((item for item in nodes if pdf_table_start(item) == start), key=lambda item: item.source.page)
    if not tables or tables[0].id != start:
        return None
    index = next(i for i, item in enumerate(tables) if item.id == node.id)
    previous = tables[index - 1]
    if previous.source.page + 1 != node.source.page:
        return None

    def rows(text):
        return [tuple(cell.strip() for cell in row.split("\t")) for row in text.split("\n")]

    originals = [rows(item.source.text) for item in tables]
    edited = [rows(item.pdf_content if item.pdf_content is not None else item.source.text) for item in tables]
    header = originals[0][0]
    width = len(header)
    if not 2 <= width < 80 or any(len(row) != width for table in originals + edited for row in table):
        return None
    repeated = [bool(i and len(table) > 1 and all(header) and table[0] == header)
                for i, table in enumerate(originals)]
    row = int(repeated[index])
    if len(edited[index]) <= row or (row and edited[index][0] != edited[0][0]):
        return None
    previous_rows = edited[index - 1]
    previous_header = any(repeated) if index == 1 else repeated[index - 1] and previous_rows[0] == edited[0][0]
    if len(previous_rows) == 1 and previous_header:
        return None
    leading = edited[index][row]
    if leading[0] or not any(leading[1:]) or not previous_rows[-1][0]:
        return None
    return previous.id, row


class ConceptLink(GraphModel):
    source: int = Field(ge=1, strict=True)
    target: int = Field(ge=1, strict=True)
    kind: Literal["defines", "uses", "constrains", "derives", "compares", "extends"]
    evidence: int = Field(ge=1, strict=True)


class Graph(GraphModel):
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_origin: Literal["windows_ocr", "local_ocr", "source_review", "manual_photo", "pdf", "word"] = "windows_ocr"
    incomplete_ocr: bool = False
    nodes: tuple[Node, ...] = Field(max_length=MAX_NODES)
    links: tuple[ConceptLink, ...] = Field(default=(), max_length=MAX_LINKS)
    pdf_pages: tuple[Annotated[int, Field(ge=1, strict=True)], ...] = ()
    word_partial: bool = False

    @model_validator(mode="after")
    def tree(self):
        if not self.nodes and (self.source_origin == "source_review" or not self.incomplete_ocr):
            raise ValueError("空草稿只用于尚未转录的原图。")
        pages = set(self.pdf_pages)
        if (self.source_origin == "pdf") != bool(pages) or self.pdf_pages != tuple(sorted(pages)):
            raise ValueError("PDF 来源页码无效。")
        word = self.source_origin == "word"
        if self.word_partial and not word:
            raise ValueError("Word 导入提示没有对应文档。")
        word_blocks = set()
        by_id = {node.id: node for node in self.nodes}
        titles = [node for node in self.nodes if node.relation == "title"]
        if len(by_id) != len(self.nodes) or len(titles) > 1:
            raise ValueError("节点重复或标题冲突。")
        link_keys = {(link.source, link.target, link.kind) for link in self.links}
        if len(link_keys) != len(self.links):
            raise ValueError("图谱中已有相同的概念关系。")
        for link in self.links:
            if link.source == link.target or not {link.source, link.target, link.evidence} <= by_id.keys():
                raise ValueError("概念关系必须连接两个不同的现有节点。")
            if by_id[link.evidence].source is None:
                raise ValueError("概念关系须关联一个有原图区域的依据节点。")
        for node in self.nodes:
            if isinstance(node.source, PdfLine):
                if node.source.page not in pages:
                    raise ValueError("节点来源页不在此 PDF 的导入范围内。")
                if node.source.table_start is not None:
                    start = by_id.get(node.source.table_start)
                    origin = start.source if start else None
                    if (node.source.kind != "table" or not isinstance(origin, PdfLine)
                            or origin.kind != "table" or origin.table_start is not None
                            or origin.page >= node.source.page):
                        raise ValueError("续表须关联较早页面的首段表格。")
            elif node.pdf_content is not None or (pages and node.source is not None):
                raise ValueError("PDF 正文须与 PDF 原页关联。")
            if node.pdf_join_row is not None:
                candidate = pdf_join_candidate(node, self.nodes)
                if candidate is None or candidate[1] != node.pdf_join_row:
                    raise ValueError("找不到可合并的跨页断行，请重新核对两页原表。")
            if isinstance(node.source, WordLine):
                if not word or node.source.block in word_blocks:
                    raise ValueError("Word 原文位置无效或重复。")
                word_blocks.add(node.source.block)
            elif node.word_content is not None or (word and node.source is not None):
                raise ValueError("Word 正文须与 Word 段落或表格关联。")
            if node.relation in {"title", "unclassified"} and node.parent is not None:
                raise ValueError("无归属节点不能包含上级。")
            if node.suggestion and (
                node.parent is not None or node.suggestion.parent not in by_id
                or node.suggestion.parent == node.id
            ):
                raise ValueError("无效的归类建议。")
            seen = {node.id}
            parent = node.parent
            while parent is not None:
                if parent in seen or parent not in by_id:
                    raise ValueError("上级不存在或会形成循环。")
                seen.add(parent)
                if len(seen) > MAX_DEPTH:
                    raise ValueError(f"图谱最多支持 {MAX_DEPTH} 层。")
                parent = by_id[parent].parent
        return self

    @property
    def name(self):
        return next((node.text for node in self.nodes if node.relation == "title"),
                    "笔记图谱" if self.nodes else "待补录照片")

    @property
    def word_image_names(self):
        return {image.filename for node in self.nodes if isinstance(node.source, WordLine)
                for image in node.source.images}


def draft_graph(lines: list[NoteLine], source_sha256: str, *, incomplete_ocr=False,
                source_origin="windows_ocr") -> Graph:
    if not 1 <= len(lines) <= MAX_NODES:
        raise GraphError(f"请使用有 1 至 {MAX_NODES} 行可识别文字的单页照片。")
    ordered = sorted(lines, key=lambda line: (line.region.top, line.region.left))
    typical_height = median(line.region.height for line in ordered[1:]) if len(lines) > 1 else 0
    body_left = min(line.region.left for line in (ordered[1:] or ordered))
    nodes, numbered, outline = [], {}, []
    title = current_branch = chapter = None
    for index, line in enumerate(ordered, 1):
        # WinRT can insert spaces between individual Han glyphs and around list markers.
        normalized = re.sub(rf"(?<={HAN})\s+(?={HAN})", "", line.text)
        markers = normalized.translate(LIST_MARKS)
        number = NUMBER.match(markers)
        hierarchy = tuple(re.split(r"\s*\.\s*", number[1])) if number else ()
        suffix = markers[number.end():].lstrip() if number else ""
        if len(hierarchy) == 1 and not suffix.startswith((".", "、", ")")):
            number, hierarchy = None, ()
        chinese_section = CHINESE_SECTION.match(markers)
        circled_section = CIRCLED_SECTION.match(markers)
        parenthesized_section = PARENTHESIZED_SECTION.match(markers)
        left = line.region.left
        parent, suggestion, relation = None, None, "unclassified"
        # A narrow upper-right note can precede the body in OCR order.
        if index == 1 and len(ordered) > 1 and left < .78 and not markers.isdecimal() and not (
            number or chinese_section or circled_section or parenthesized_section or BULLET.match(normalized)
        ) and (
            line.region.height >= typical_height * 1.28
            or (len(ordered) > 1 and line.region.left > ordered[1].region.left + 0.12
                and ordered[1].region.top - line.region.bottom > typical_height)
            or (len(ordered) > 1 and line.region.top < 0.08
                and ordered[1].region.top - line.region.bottom > typical_height * 1.7)
            or (len(ordered) > 1 and line.region.top < 0.05 and len(normalized) <= 32
                and not SENTENCE_MARK.search(normalized)
                and ordered[1].region.top - line.region.bottom > line.region.height * 1.1)
            or (len(ordered) > 1 and len(normalized) <= 32
                and not SENTENCE_MARK.search(normalized)
                and FIRST_SECTION.match(ordered[1].text.translate(LIST_MARKS))
                and abs(left - ordered[1].region.left) <= OUTLINE_INDENT
                and 0 <= ordered[1].region.top - line.region.bottom <= typical_height * 2.5)
        ):
            title, relation = index, "title"
        elif title is None and 1 < index < len(ordered) and _starts_topic_after_continuation(
            ordered[index - 2], line, ordered[index], normalized, typical_height,
        ):
            title, relation = index, "title"
            current_branch = chapter = None
            outline.clear()
        elif len(hierarchy) == 1 or chinese_section:
            parent = title
            if chinese_section:
                chapter = index
            elif chapter is not None:
                chapter_left = nodes[chapter - 1].source.region.left
                follows_chapter_item = outline and nodes[outline[0][1] - 1].parent == chapter
                if (
                    .01 <= left - chapter_left <= 2 * OUTLINE_INDENT
                    and (hierarchy[0] == "1" or follows_chapter_item)
                ):
                    parent = chapter
                else:
                    chapter = None
            current_branch, relation = index, "source"
            outline = [(left, index, False)]
        elif len(hierarchy) > 1 and (chapter, hierarchy[:-1]) in numbered and len(hierarchy) < MAX_DEPTH:
            parent, relation = numbered[chapter, hierarchy[:-1]], "source"
        elif parenthesized_section and outline and (
            SUBSECTION_INDENT <= left - outline[0][0] <= 2 * OUTLINE_INDENT
        ):
            heading = outline[0]
            parent, relation, current_branch = heading[1], "source", index
            outline = [heading, (left, index, True)]
        elif circled_section:
            while outline and left - outline[-1][0] < (
                SUBSECTION_INDENT if outline[-1][2] else OUTLINE_INDENT
            ):
                outline.pop()
            if outline or left - body_left < OUTLINE_INDENT:
                parent = outline[-1][1] if outline else title
                current_branch, relation = index, "source"
                if len(outline) < MAX_DEPTH - (title is not None) - 1:
                    outline.append((left, index, False))
        elif outline and left <= outline[0][0] + OUTLINE_INDENT / 3 and not number:
            # An unnumbered line at the branch margin can begin another section.
            previous = nodes[-1]
            previous_region = previous.source.region
            if (current_branch is not None
                and (len(normalized) <= 18 or line.region.right - left >= .60)
                and previous_region.right - previous_region.left >= .60
                and 0 <= line.region.top - previous_region.bottom <= typical_height * .6
                and previous.text[-1] not in "。！!.？?；;"):
                suggestion = Suggestion(
                    parent=current_branch, reason="可能是上一行的续写，请对照原图核对。",
                )
            else:
                outline.clear()
                current_branch = chapter = None
        elif BULLET.match(normalized) and current_branch is not None and (
            left - nodes[current_branch - 1].source.region.left >= OUTLINE_INDENT
        ):
            parent, relation = current_branch, "source"
        elif current_branch is not None:
            branch = nodes[current_branch - 1]
            suggestion = Suggestion(parent=current_branch, reason=f"上方最近的编号分支为「{branch.text}」。")
        if number:
            prefix_tail = re.match(r"^\s*([.、)])", markers[number.end():])
            remainder = normalized[number.end():]
            if prefix_tail:
                remainder = prefix_tail[1] + remainder[prefix_tail.end():]
            normalized = ".".join(hierarchy) + remainder
            numbered.setdefault((chapter, hierarchy), index)
        needs_review = bool(
            FORMULA_MARK.search(normalized) or re.search(r"[�□■\x00-\x1f]|\?{2,}", normalized)
        )
        nodes.append(Node(id=index, text=normalized, source=line, parent=parent, relation=relation,
                          suggestion=suggestion, needs_review=needs_review))
    return Graph(source_sha256=source_sha256, nodes=tuple(nodes), incomplete_ocr=incomplete_ocr,
                 source_origin=source_origin)


def _starts_topic_after_continuation(previous, heading, following, text, typical_height):
    marker = following.text.translate(LIST_MARKS)
    return (
        len(text) <= 32 and not SENTENCE_MARK.search(text) and text[0].isalpha()
        and previous.text[-1] in "。！!.？?"
        and heading.region.top - previous.region.bottom >= typical_height * .65
        and 0 <= following.region.top - heading.region.bottom <= typical_height * 1.1
        and heading.region.left - following.region.left >= .08
        and FIRST_SECTION.match(marker) is not None
        and CHINESE_SECTION.match(marker) is not None
    )


class ManualSource(GraphModel):
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    region: Region


class Edit(GraphModel):
    revision: int = Field(ge=1, strict=True)
    node_id: int | None = Field(ge=1, strict=True)
    text: Label
    parent: int | None = Field(ge=1, strict=True)
    reviewed: bool = Field(default=False, strict=True)
    manual_source: ManualSource | None = None
    pdf_content: str | None = Field(default=None, max_length=MAX_DOCUMENT_CONTENT)
    pdf_join_row: int | None = Field(default=None, ge=0, le=1, strict=True)
    word_content: str | None = Field(default=None, max_length=MAX_DOCUMENT_CONTENT)


class Confirm(GraphModel):
    revision: int = Field(ge=1, strict=True)


class LinkEdit(Confirm):
    link: ConceptLink
    remove: bool = Field(default=False, strict=True)


class OCRVisibility(Confirm):
    node_id: int = Field(ge=1, strict=True)
    restore: bool = Field(default=False, strict=True)


class RemoveGraph(Confirm):
    scope: Literal["draft", "graph"]
    confirmed_revision: int | None = Field(ge=1, strict=True)


class WorkspaceGraph(GraphModel):
    id: str
    revision: int
    confirmed_revision: int | None
    has_pending: bool
    graph: Graph


class GraphLibrary:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS graphs (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, revision INTEGER NOT NULL,
                    draft TEXT NOT NULL, confirmed_revision INTEGER
                );
                CREATE INDEX IF NOT EXISTS graphs_by_owner ON graphs(owner);
                CREATE TABLE IF NOT EXISTS confirmations (
                    graph_id TEXT NOT NULL REFERENCES graphs(id), revision INTEGER NOT NULL,
                    graph TEXT NOT NULL, PRIMARY KEY (graph_id, revision)
                );
                CREATE TABLE IF NOT EXISTS ignored_ocr (
                    graph_id TEXT NOT NULL REFERENCES graphs(id), node_id INTEGER NOT NULL,
                    node TEXT NOT NULL, PRIMARY KEY (graph_id, node_id)
                );
                CREATE TABLE IF NOT EXISTS graph_pdf_pages (
                    graph_id TEXT NOT NULL REFERENCES graphs(id), page INTEGER NOT NULL,
                    png BLOB NOT NULL, PRIMARY KEY (graph_id, page)
                );
                CREATE TABLE IF NOT EXISTS graph_word_images (
                    graph_id TEXT NOT NULL REFERENCES graphs(id), filename TEXT NOT NULL,
                    data BLOB NOT NULL, PRIMARY KEY (graph_id, filename)
                );
            """)

    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    @contextmanager
    def transaction(self):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def row(db, owner, identifier):
        row = db.execute("""
            SELECT g.*, c.graph AS confirmed_graph
            FROM graphs g LEFT JOIN confirmations c
              ON c.graph_id = g.id AND c.revision = g.confirmed_revision
            WHERE g.id = ? AND g.owner = ?
        """, (identifier, owner)).fetchone()
        if row is None:
            raise GraphMissing("找不到该图谱。")
        return row

    @staticmethod
    def workspace(row):
        return WorkspaceGraph(id=row["id"], revision=row["revision"],
                              confirmed_revision=row["confirmed_revision"],
                              has_pending=row["draft"] != row["confirmed_graph"],
                              graph=Graph.model_validate_json(row["draft"]))

    def create(self, owner, graph: Graph, *, pdf_pages=None, word_images=None):
        pages = pdf_pages or {}
        images = word_images or {}
        if set(pages) != set(graph.pdf_pages):
            raise GraphError("PDF 草稿与原页预览不一致。")
        if set(images) != graph.word_image_names:
            raise GraphError("Word 草稿与嵌入图片不一致。")
        identifier = str(uuid4())
        with self.transaction() as db:
            db.execute("INSERT INTO graphs VALUES (?, ?, 1, ?, NULL)",
                       (identifier, owner, graph.model_dump_json(exclude_defaults=True)))
            db.executemany("INSERT INTO graph_pdf_pages VALUES (?, ?, ?)",
                           ((identifier, page, png) for page, png in pages.items()))
            db.executemany("INSERT INTO graph_word_images VALUES (?, ?, ?)",
                           ((identifier, filename, data) for filename, data in images.items()))
            return self.workspace(self.row(db, owner, identifier))

    def pdf_page(self, owner, identifier, page):
        with closing(self.connect()) as db:
            result = db.execute("""
                SELECT p.png FROM graph_pdf_pages p JOIN graphs g ON g.id = p.graph_id
                WHERE g.owner = ? AND g.id = ? AND p.page = ?
            """, (owner, identifier, page)).fetchone()
        if result is None:
            raise GraphMissing("找不到此图谱的 PDF 原页。")
        return result["png"]

    def word_image(self, owner, identifier, filename):
        with closing(self.connect()) as db:
            result = db.execute("""
                SELECT i.data FROM graph_word_images i JOIN graphs g ON g.id = i.graph_id
                WHERE g.owner = ? AND g.id = ? AND i.filename = ?
            """, (owner, identifier, filename)).fetchone()
        if result is None:
            raise GraphMissing("找不到此笔记的 Word 图片。")
        return result["data"]

    def read(self, owner, identifier):
        with closing(self.connect()) as db:
            return self.workspace(self.row(db, owner, identifier))

    def saved(self, owner):
        with closing(self.connect()) as db:
            rows = db.execute("""
                SELECT g.id, g.confirmed_revision, c.graph
                FROM graphs g JOIN confirmations c
                  ON c.graph_id = g.id AND c.revision = g.confirmed_revision
                WHERE g.owner = ? ORDER BY g.rowid DESC
            """, (owner,)).fetchall()
        return [{"id": row["id"], "revision": row["confirmed_revision"],
                 "name": Graph.model_validate_json(row["graph"]).name} for row in rows]

    def pending(self, owner):
        with closing(self.connect()) as db:
            rows = db.execute("""
                SELECT g.*, c.graph AS confirmed_graph
                FROM graphs g LEFT JOIN confirmations c
                  ON c.graph_id = g.id AND c.revision = g.confirmed_revision
                WHERE g.owner = ? AND g.draft IS NOT c.graph
                ORDER BY g.rowid DESC
            """, (owner,)).fetchall()
        return [self.workspace(row) for row in rows]

    def remove(self, owner, identifier, request: RemoveGraph):
        with self.transaction() as db:
            row = self.row(db, owner, identifier)
            current = self.workspace(row)
            confirmed = current.confirmed_revision
            if (request.revision, request.confirmed_revision) != (current.revision, confirmed):
                raise GraphConflict("图谱已更新，请重新选择后再删除。")
            if request.scope == "graph" and confirmed is None:
                raise GraphConflict("这份图谱尚未确认，请从草稿列表删除。")
            if request.scope == "draft" and not current.has_pending:
                raise GraphConflict("这份图谱没有待确认草稿。")
            if request.scope == "draft" and confirmed is not None:
                snapshot = row["confirmed_graph"]
                restored = Graph.model_validate_json(snapshot)
                restored_ids = {node.id for node in restored.nodes}
                db.executemany("DELETE FROM ignored_ocr WHERE graph_id = ? AND node_id = ?",
                               ((identifier, node_id) for node_id in restored_ids))
                if restored.source_origin in OCR_ORIGINS:
                    # A draft may have restored an ignored line after confirmation.
                    # Keep its original transcription available in the ignored list.
                    db.executemany("INSERT OR IGNORE INTO ignored_ocr VALUES (?, ?, ?)", (
                        (identifier, node.id, node.model_copy(update={
                            "text": node.source.text, "needs_review": True,
                        }).model_dump_json())
                        for node in current.graph.nodes
                        if node.id not in restored_ids and node.source and not node.source.manual
                    ))
                db.execute("UPDATE graphs SET revision = revision + 1, draft = ? WHERE id = ?",
                           (snapshot, identifier))
                return self.workspace(self.row(db, owner, identifier))
            db.execute("DELETE FROM confirmations WHERE graph_id = ?", (identifier,))
            db.execute("DELETE FROM ignored_ocr WHERE graph_id = ?", (identifier,))
            db.execute("DELETE FROM graph_pdf_pages WHERE graph_id = ?", (identifier,))
            db.execute("DELETE FROM graph_word_images WHERE graph_id = ?", (identifier,))
            db.execute("DELETE FROM graphs WHERE id = ? AND owner = ?", (identifier, owner))
            return None

    def edit(self, owner, identifier, request: Edit):
        with self.transaction() as db:
            current = self.workspace(self.row(db, owner, identifier))
            if request.revision != current.revision:
                raise GraphConflict("草稿已变更，请重新打开再编辑。")
            source = None
            if request.manual_source:
                if current.graph.source_origin in {"pdf", "word"}:
                    raise GraphError("文档节点的原文位置来自导入时的解析结果。")
                if request.manual_source.source_sha256 != current.graph.source_sha256:
                    raise GraphConflict("框选区域必须来自导入时的原照片。")
                source = NoteLine(text=request.text, region=request.manual_source.region, manual=True)
            nodes = list(current.graph.nodes)
            if request.node_id is None:
                if request.pdf_content is not None or request.word_content is not None or request.pdf_join_row is not None:
                    raise GraphError("请先选择有文档来源的节点。")
                ignored_max = db.execute("SELECT MAX(node_id) FROM ignored_ocr WHERE graph_id = ?",
                                         (current.id,)).fetchone()[0] or 0
                nodes.append(Node(id=max(ignored_max, max((node.id for node in nodes), default=0)) + 1,
                                  text=request.text,
                                  source=source, parent=request.parent, relation="user",
                                  needs_review=source is not None))
            else:
                index = next((i for i, n in enumerate(nodes) if n.id == request.node_id), None)
                if index is None:
                    raise GraphMissing("找不到该节点。")
                old = nodes[index]
                content_updates = {}
                content_changed = False
                for field, kind, label in (("pdf_content", PdfLine, "PDF"), ("word_content", WordLine, "Word")):
                    value = getattr(request, field)
                    previous = getattr(old, field)
                    content_updates[field] = previous
                    if value is not None:
                        if not isinstance(old.source, kind):
                            raise GraphError(f"此节点没有 {label} 原文。")
                        content_changed |= value != (previous if previous is not None else old.source.text)
                        content_updates[field] = None if value == old.source.text else value
                if old.relation == "title" and request.parent is not None:
                    raise GraphError("标题须保留在图谱顶层。")
                if source and old.source and not old.source.manual:
                    raise GraphError("该节点已有原始识别区域。请补录新的节点。")
                set_join = "pdf_join_row" in request.model_fields_set
                join_row = request.pdf_join_row if set_join else old.pdf_join_row
                if content_changed and not set_join:
                    join_row = None
                nodes[index] = Node(
                    id=old.id, text=request.text, source=source or old.source, parent=request.parent,
                    relation="user" if old.relation != "title" and (
                        old.parent != request.parent or old.suggestion is not None
                    ) else old.relation,
                    needs_review=source is not None or ((old.needs_review or content_changed) and not request.reviewed),
                    pdf_join_row=join_row,
                    **content_updates,
                )
                if content_changed and pdf_table_start(old) is not None:
                    for i, table in enumerate(nodes):
                        if table.id == old.id or table.pdf_join_row is None or pdf_table_start(table) != pdf_table_start(old):
                            continue
                        candidate = pdf_join_candidate(table, nodes)
                        if candidate is None or candidate[0] == old.id or candidate[1] != table.pdf_join_row:
                            nodes[i] = table.model_copy(update={"pdf_join_row": None})
            graph = Graph.model_validate({**current.graph.model_dump(), "nodes": tuple(nodes)})
            return self.write_draft(db, owner, current, graph)

    def ignored_ocr(self, owner, identifier, revision):
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            if self.row(db, owner, identifier)["revision"] != revision:
                raise GraphConflict("草稿已变更，请重新打开。")
            rows = db.execute("SELECT node FROM ignored_ocr WHERE graph_id = ? ORDER BY node_id",
                              (identifier,))
            return [Node.model_validate_json(row["node"]) for row in rows]

    def set_ocr_visibility(self, owner, identifier, request: OCRVisibility):
        with self.transaction() as db:
            current = self.workspace(self.row(db, owner, identifier))
            if request.revision != current.revision:
                raise GraphConflict("草稿已变更，请重新打开再编辑。")
            graph = current.graph
            nodes = {node.id: node for node in graph.nodes}
            key = (identifier, request.node_id)
            if request.restore:
                row = db.execute("SELECT node FROM ignored_ocr WHERE graph_id = ? AND node_id = ?",
                                 key).fetchone()
                if row is None:
                    raise GraphMissing("找不到这条忽略的文字。")
                node = Node.model_validate_json(row["node"])
                if node.parent is not None and node.parent not in nodes:
                    node = node.model_copy(update={"parent": None, "relation": "unclassified"})
                if node.suggestion and node.suggestion.parent not in nodes:
                    node = node.model_copy(update={"suggestion": None})
                nodes[node.id] = node
                db.execute("DELETE FROM ignored_ocr WHERE graph_id = ? AND node_id = ?", key)
            else:
                node = nodes.get(request.node_id)
                if node is None:
                    raise GraphMissing("找不到该节点。")
                if graph.source_origin not in OCR_ORIGINS or node.source is None or node.source.manual:
                    raise GraphError("只能忽略自动识别的文字。")
                if any(other.parent == node.id or (other.suggestion and other.suggestion.parent == node.id)
                       for other in nodes.values()) or any(
                    node.id in (link.source, link.target, link.evidence) for link in graph.links
                ):
                    raise GraphConflict("这条文字还有下级、归类建议或连线。请先调整相关内容。")
                del nodes[node.id]
                db.execute("INSERT INTO ignored_ocr VALUES (?, ?, ?)", (*key, node.model_dump_json()))
            updated = Graph.model_validate({**graph.model_dump(),
                                            "nodes": sorted(nodes.values(), key=lambda item: item.id),
                                            "incomplete_ocr": graph.incomplete_ocr or not nodes})
            return self.write_draft(db, owner, current, updated)

    def edit_link(self, owner, identifier, request: LinkEdit):
        with self.transaction() as db:
            current = self.workspace(self.row(db, owner, identifier))
            if request.revision != current.revision:
                raise GraphConflict("草稿已变更，请重新打开再编辑。")
            links = current.graph.links
            if request.remove:
                if request.link not in links:
                    raise GraphMissing("找不到该概念关系。")
                links = tuple(link for link in links if link != request.link)
            elif request.link not in links:
                links += (request.link,)
            graph = Graph.model_validate({**current.graph.model_dump(), "links": links})
            return self.write_draft(db, owner, current, graph)

    def write_draft(self, db, owner, current, graph):
        if graph != current.graph:
            db.execute("UPDATE graphs SET revision = revision + 1, draft = ? WHERE id = ?",
                       (graph.model_dump_json(exclude_defaults=True), current.id))
        return self.workspace(self.row(db, owner, current.id))

    def confirm(self, owner, identifier, revision):
        with self.transaction() as db:
            current = self.workspace(self.row(db, owner, identifier))
            if revision != current.revision:
                raise GraphConflict("当前草稿已变更，请重新核对后确认。")
            if not current.graph.nodes:
                raise GraphConflict("请补录至少一条文字，再确认图谱。")
            if any(node.needs_review for node in current.graph.nodes):
                raise GraphConflict("请先校对标记的识别文字。")
            if current.has_pending:
                db.execute("INSERT INTO confirmations VALUES (?, ?, ?)",
                           (identifier, revision, current.graph.model_dump_json(exclude_defaults=True)))
                db.execute("UPDATE graphs SET confirmed_revision = ? WHERE id = ?",
                           (revision, identifier))
            return self.workspace(self.row(db, owner, identifier))

    def confirmed(self, owner, identifier, revision):
        with closing(self.connect()) as db:
            self.row(db, owner, identifier)
            result = db.execute("SELECT graph FROM confirmations WHERE graph_id = ? AND revision = ?",
                                (identifier, revision)).fetchone()
        if result is None:
            raise GraphConflict("请先确认该版本。")
        return Graph.model_validate_json(result["graph"])
