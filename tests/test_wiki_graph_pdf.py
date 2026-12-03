"""Offline checks of PDF intake and owner-scoped source review."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from frontend.wiki_graph_pdf import build_pdf_graph
from frontend.wiki_graph_workspace import create_workspace
from jev_rag.wiki_graph import MAX_DEPTH, Graph, GraphLibrary, Node, NoteLine, Region
from scripts.read_wiki_graph_pdf import (
    PdfInputError,
    formula_pages,
    read_text_pages,
    selected_pages,
)
from tests.test_task_service import request


def sample():
    box = [0.1, 0.2, 0.7, 0.3]
    heading = {"type": "paragraph_title", "bbox": box, "level": 2}
    return {"pages": [3, 4], "scans": [], "blocks": {
        "3": [{**heading, "content": [{"content": "3.2 Attention"}]}],
        "4": [{**heading, "content": [{"content": "Score(Q, K) = QK"}]},
              {**heading, "content": [{"content": "3.2.1 Scaled Dot-Product Attention"}]},
              {"type": "equation", "bbox": box, "content": r"\frac{x}{y}"},
              {"type": "table", "bbox": box, "content": [
                  {"type": "table_body", "content": "<table><tr><th rowspan=2>A</th><th colspan=2>B</th></tr>"
                   "<tr><td>x<sup>2</sup></td><td>y</td></tr></table>"},
              ]}],
    }}


def test_pdf_page_ranges():
    assert selected_pages("3-4", 8, 8) == [3, 4]
    assert formula_pages("4，3", [3, 4]) == {3, 4}
    with pytest.raises(PdfInputError, match="最多"):
        selected_pages("", 9, 8)
    with pytest.raises(PdfInputError, match="导入的范围"):
        formula_pages("5", [3, 4])
    with pytest.raises(PdfInputError, match="连续范围"):
        selected_pages("3,4", 8, 8)


def test_pdf_recovers_sections_from_collapsed_page_but_preserves_real_tables():
    def block(kind, text, left, top, right):
        return {"type": kind, "content": text, "bbox": [left, top, right, top + .02]}

    table = {
        "type": "table", "bbox": [.03, .06, .97, .92],
        "content": [{"type": "table_body", "content": "<table><tr><td>Text</td></tr></table>"}],
    }
    with_caption = {**table, "content": table["content"] + [
        {"type": "table_caption", "content": "Table 1. Readings"},
    ]}
    recovered = [
        block("paragraph_title", "Training", .1, .11, .2),
        block("text", "Recorded instrument readings and calibration results.", .1, .15, .42),
        block("paragraph_title", "Lab work", .4, .10, .49),
        block("paragraph_title", "Temperature measurement", .4, .16, .72),
        block("text", "2024.01 – 2024.03", .8, .16, .95),
        block("text", "Repeated sampling at regular intervals to estimate variance.", .4, .20, .91),
        block("text", "Pressure measurement", .4, .25, .70),
        block("text", "2024.03 – 2024.04", .8, .25, .95),
        block("text", "Checked sensor settings and recorded the experimental conditions.", .4, .29, .91),
        block("paragraph_title", "Review", .4, .35, .5),
        block("text", "Compare the two measurements and retain the written source citations.", .4, .39, .91),
    ]
    calls = []

    def parse(_path, *, tier, ocr_mode, page_range):
        assert ocr_mode == "txt"
        calls.append((tier, page_range))
        sources = {1: [table], 2: [with_caption], 3: [table]}
        if tier == "basic":
            sources[1] = recovered
        return SimpleNamespace(to_dict=lambda: {
            "schema": "docvortex.middle", "schema_version": "2.0",
            "pages": [{"page_idx": page - 1, "blocks": sources[page]}
                      for page in map(int, page_range.split(","))],
        })

    result = read_text_pages(parse, Path("MOCK.pdf"), {1, 2, 3}, set())
    assert calls == [("flash", "1,2,3"), ("basic", "1,3")]
    assert result[2] == [with_caption] and result[3] == [table]
    graph = build_pdf_graph({"pages": [1, 2, 3], "scans": [], "blocks": {
        str(page): blocks for page, blocks in result.items()
    }}, "0" * 64, "MOCK.pdf", {})
    nodes = {node.text: node for node in graph.nodes}
    for title, date in (("Temperature measurement", "2024.01 – 2024.03"),
                        ("Pressure measurement", "2024.03 – 2024.04")):
        entry = nodes[title]
        assert entry.parent == nodes["Lab work"].id and entry.needs_review
        assert nodes[date].parent == entry.id and nodes[date].source.page == 1
    assert nodes["Review"].parent == 1


def test_pdf_keeps_initial_result_when_automatic_layout_retry_fails(caplog):
    table = {"type": "table", "bbox": [0, .1, 1, .9], "content": []}

    def parse(_path, *, tier, **_options):
        if tier == "basic":
            raise RuntimeError("private failure detail")
        return SimpleNamespace(to_dict=lambda: {
            "schema": "docvortex.middle", "schema_version": "2.0",
            "pages": [{"page_idx": 3, "blocks": [table]}],
        })

    assert read_text_pages(parse, Path("MOCK.pdf"), {4}, set()) == {4: [table]}
    assert "Could not recheck collapsed PDF layout" in caplog.text
    assert "private failure detail" not in caplog.text


def test_scanned_pdf_keeps_recognized_outline_and_page_regions(monkeypatch):
    import frontend.wiki_graph_pdf as intake

    source = NoteLine(text="MOCK source", region=Region(left=.1, top=.2, right=.8, bottom=.3))
    scanned = Graph(source_sha256="0" * 64, nodes=(
        Node(id=1, text="MOCK page title", source=source, relation="title"),
        Node(id=2, text="MOCK numbered heading", source=source, relation="source", parent=1),
        Node(id=3, text="MOCK nested heading", source=source, relation="source", parent=2),
        Node(id=4, text="MOCK aside", source=source),
    ))
    monkeypatch.setattr(intake, "import_photo", lambda *args, **kwargs: scanned)
    graph = build_pdf_graph({"pages": [2], "scans": [2], "blocks": {}}, "0" * 64, "MOCK.pdf", {2: b"scan"})
    _, page, title, heading, nested, aside = graph.nodes
    assert [title.parent, heading.parent, nested.parent, aside.parent] == [page.id, title.id, heading.id, page.id]
    assert all(node.needs_review and node.source.page == 2 and node.source.region == source.region
               for node in (title, heading, nested, aside))


def test_scanned_pdf_bounds_depth_without_dropping_lines(monkeypatch):
    import frontend.wiki_graph_pdf as intake

    source = NoteLine(text="MOCK source", region=Region(left=.1, top=.2, right=.8, bottom=.3))
    scanned = Graph(source_sha256="0" * 64, nodes=tuple(
        Node(id=i, text=f"MOCK line {i}", source=source, relation="source", parent=i - 1 or None)
        for i in range(1, MAX_DEPTH + 1)
    ))
    monkeypatch.setattr(intake, "import_photo", lambda *args, **kwargs: scanned)
    graph = build_pdf_graph({"pages": [2], "scans": [2], "blocks": {}}, "0" * 64, "MOCK.pdf", {2: b"scan"})
    assert [node.text for node in graph.nodes[2:]] == [node.text for node in scanned.nodes]
    deepest_parent = graph.nodes[MAX_DEPTH - 2].id
    assert [node.parent for node in graph.nodes[-3:]] == [deepest_parent] * 3


@pytest.mark.parametrize(("flag", "caption", "page", "right", "extra_cell", "interrupted", "linked"), [
    (True, "", 5, 0.9, "", False, True),
    (False, "Table 1. Samples (continued)", 5, 0.9, "", False, True),
    (True, "Table 2. Samples", 5, 0.9, "", False, False),
    (False, "Table 1. Samples", 5, 0.9, "", False, False),
    (True, "", 6, 0.9, "", False, False),
    (True, "", 5, 0.7, "", False, False),
    (True, "", 5, 0.9, "<td>extra</td>", False, False),
    (True, "", 5, 0.9, "", True, False),
])
def test_pdf_table_continuation(flag, caption, page, right, extra_cell, interrupted, linked):
    def table(title, box, flag=False, extra=""):
        return {"type": "table", "bbox": box, "continues_prev": flag, "content": [
            {"type": "table_caption", "content": title},
            {"type": "table_body", "content": f"<table><tr><td>ID</td><td>Value</td>{extra}</tr></table>"},
        ]}

    first = table("Table 1. Samples", [0.1, 0.65, 0.9, 0.95])
    tail = table(caption, [0.1, 0.08, right, 0.42], flag, extra_cell)
    blocks = [first, {"type": "text", "bbox": [0.4, 0.96, 0.6, 0.99], "content": "4"}]
    if interrupted:
        blocks.append({"type": "text", "bbox": [0.1, 0.95, 0.9, 0.98], "content": "Separate section"})
    model = {"pages": [4, page], "scans": [], "blocks": {"4": blocks, str(page): [tail]}}
    graph = build_pdf_graph(model, "0" * 64, "notes.pdf", {})
    start, continuation = [node for node in graph.nodes if node.source and node.source.kind == "table"]
    assert continuation.source.page == page and continuation.source.region.top == 0.08
    assert continuation.source.table_start == (start.id if linked else None)
    assert continuation.parent == (start.id if linked else 1)
    if linked:
        assert Graph.model_validate_json(graph.model_dump_json()) == graph
        document = graph.model_dump()
        document["nodes"][-1]["source"]["table_start"] = continuation.id
        with pytest.raises(ValidationError, match="较早页面"):
            Graph.model_validate(document)


def test_pdf_split_row_approval_and_invalidation(tmp_path):
    def table(html, top, linked=False):
        return {"type": "table", "bbox": [0.1, top, 0.9, top + 0.25], "continues_prev": linked,
                "content": [{"type": "table_body", "content": f"<table>{html}</table>"}]}

    header = "<tr><th>Record</th><th>Notes</th></tr>"
    result = {"pages": [1, 2, 3], "scans": [], "blocks": {
        "1": [table(header + "<tr><td>A1</td><td>start</td></tr>", 0.7)],
        "2": [table(header + "<tr><td></td><td>end</td></tr><tr><td>A2</td><td>next</td></tr>", 0.05, True)],
        "3": [table("<tr><td>A3</td><td>different record</td></tr>", 0.05, True)],
    }}
    graph = build_pdf_graph(result, "0" * 64, "notes.pdf", {})
    first, continuation, full_row = graph.nodes[1:]
    library = GraphLibrary(tmp_path / "wiki.sqlite3")
    state = library.create("alice", graph, pdf_pages={page: b"test-preview" for page in graph.pdf_pages})
    app = create_workspace(library, {"one": "alice"}, Path("unused"))
    endpoint = f"/graphs/{state.id}/edit"

    def edit(node, revision, **values):
        return request(app, "POST", endpoint, headers={"Host": "127.0.0.1", "Authorization": "Bearer one"}, json={
            "revision": revision, "node_id": node.id, "text": node.text, "parent": node.parent, **values,
        })

    assert edit(continuation, 1, pdf_join_row=0).status_code == 400
    assert edit(full_row, 1, pdf_join_row=0).status_code == 400
    approved = edit(continuation, 1, pdf_join_row=1)
    assert approved.status_code == 200 and approved.json()["graph"]["nodes"][2]["pdf_join_row"] == 1
    assert edit(continuation, 1, pdf_join_row=None).status_code == 409
    changed = edit(first, 2, pdf_content=first.source.text.replace("start", "first half"))
    assert changed.status_code == 200
    assert changed.json()["graph"]["nodes"][2]["pdf_join_row"] is None
    assert changed.json()["graph"]["nodes"][2]["source"] == continuation.source.model_dump()
    assert edit(continuation, 3, pdf_join_row=1).status_code == 200
    unmerged = edit(continuation, 4, pdf_join_row=None)
    assert unmerged.status_code == 200 and unmerged.json()["graph"]["nodes"][2]["pdf_join_row"] is None
    assert edit(continuation, 5, pdf_content="Record\tNotes").status_code == 200
    assert edit(full_row, 6, pdf_content="\tdifferent record", pdf_join_row=0).status_code == 400


def test_delete_pdf_removes_cached_pages_but_keeps_other_graphs(tmp_path):
    library = GraphLibrary(tmp_path / "wiki.sqlite3")
    graph = build_pdf_graph(sample(), "0" * 64, "MOCK.pdf", {})
    pages = {page: b"source preview" for page in graph.pdf_pages}
    target = library.create("alice", graph, pdf_pages=pages)
    retained = library.create("alice", graph, pdf_pages=pages)
    app = create_workspace(library, {"one": "alice"}, Path("unused"))
    headers = {"Host": "127.0.0.1", "Authorization": "Bearer one"}
    target_path = f"/graphs/{target.id}"
    assert request(app, "POST", f"{target_path}/delete", headers=headers,
                   json={"scope": "draft", "revision": 1, "confirmed_revision": None}).status_code == 200
    assert request(app, "GET", f"{target_path}/pages/3", headers=headers).status_code == 404
    assert request(app, "GET", f"/graphs/{retained.id}/pages/3", headers=headers).content == pages[3]


def test_pdf_edit_and_page_access(tmp_path):
    graph = build_pdf_graph(sample(), "0" * 64, "论文.pdf", {})
    assert graph.nodes[2].source.kind == "text" and graph.nodes[2].needs_review
    assert graph.nodes[3].parent == graph.nodes[1].id
    assert graph.nodes[-1].source.text == "A\tB\t\n\tx^2\ty"
    assert graph.nodes[-1].source.page == 4
    library = GraphLibrary(tmp_path / "wiki.sqlite3")
    app = create_workspace(library, {"one": "alice", "two": "bob"}, Path("unused"), pdf_importer=lambda *_a, **_k: (
        graph, {3: b"test-preview-3", 4: b"test-preview-4"},
    ))
    def send(method, path, *, token="one", **kwargs):
        return request(app, method, path, headers={"Host": "127.0.0.1", "Authorization": f"Bearer {token}"}, **kwargs)

    state = send("POST", "/graphs/pdf", params={"name": "论文.pdf"}, content=b"test-document")
    assert state.status_code == 201
    entry = "/graphs/" + state.json()["id"]
    assert send("GET", entry + "/pages/4").content == b"test-preview-4"
    assert send("GET", entry + "/pages/1").status_code == 404
    assert send("GET", entry + "/pages/4", token="two").status_code == 404
    assert send("POST", entry + "/confirm", json={"revision": 1}).status_code == 409
    equation = graph.nodes[-2]
    edit = {"revision": 1, "node_id": equation.id, "text": equation.text,
            "parent": equation.parent, "pdf_content": r"\frac{a}{b}", "reviewed": True}
    update = send("POST", entry + "/edit", json=edit)
    assert update.status_code == 200
    assert send("POST", entry + "/edit", json=edit).status_code == 409
    actual = send("GET", entry).json()["graph"]["nodes"][-2]
    assert actual["pdf_content"] == r"\frac{a}{b}" and not actual["needs_review"]
    assert actual["source"]["text"] == r"\frac{x}{y}" and actual["source"]["page"] == 4
