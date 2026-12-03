"""Offline checks with clearly marked MOCK Word blocks and malformed packages."""

import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from frontend.wiki_graph_word import build_word_graph
from frontend.wiki_graph_workspace import create_workspace
from jev_rag.wiki_graph import GraphLibrary
from scripts.read_wiki_graph_word import WordInputError, validate_package
from tests.test_task_service import request


def test_word_rejects_non_docx_packages():
    with pytest.raises(WordInputError, match="有效"):
        validate_package(b"MOCK not a ZIP archive")
    mock = BytesIO()
    with ZipFile(mock, "w") as package:
        package.writestr("[Content_Types].xml", "MOCK")
    with pytest.raises(WordInputError, match="有效"):
        validate_package(mock.getvalue())


def test_word_positions_and_review_survive_edits(tmp_path):
    records = [
        (1, 1, "title", 1, "MOCK 文档"),
        (3, 3, "heading", 1, "MOCK 第一节"),
        (4, 4, "heading", 2, "MOCK 小节"),
        (5, 1, "table", 0, "列一\t列二\n甲\t乙"),
        (6, 5, "text", 0, "MOCK 表后段落"),
    ]
    graph = build_word_graph({"partial": False, "blocks": [
        dict(block=block, ordinal=ordinal, kind=kind, level=level, text=text, omitted=False)
        for block, ordinal, kind, level, text in records
    ]}, "0" * 64, "MOCK.docx")
    assert [node.parent for node in graph.nodes] == [None, 1, 2, 3, 3]
    app = create_workspace(GraphLibrary(tmp_path / "library.sqlite3"), {"a": "one", "b": "two"},
                           Path("unused"), word_importer=lambda *_a, **_k: (graph, {}))

    def send(method, path, *, token="a", **kwargs):
        return request(app, method, path, headers={"Host": "127.0.0.1", "Authorization": f"Bearer {token}"}, **kwargs)

    state = send("POST", "/graphs/word?name=MOCK.docx", content=b"MOCK")
    assert state.status_code == 201
    entry = "/graphs/" + state.json()["id"]
    assert send("GET", entry, token="b").status_code == 404
    assert send("POST", entry + "/confirm", json={"revision": 1}).status_code == 409
    edit = {"revision": 1, "node_id": 4, "text": "校对表格", "parent": 3, "reviewed": True}
    assert send("POST", entry + "/edit", json={**edit, "pdf_content": "MOCK"}).status_code == 400
    assert send("POST", entry + "/edit", json={**edit, "word_content": "列一\t列二\n甲\t丙"}).status_code == 200
    reopened = send("GET", entry).json()["graph"]["nodes"][3]
    assert reopened["word_content"].endswith("丙") and not reopened["needs_review"]
    assert reopened["source"] == {"block": 5, "ordinal": 1, "kind": "table",
                                  "text": "列一\t列二\n甲\t乙", "images": []}


def test_word_images_are_scoped_to_the_owner(tmp_path):
    blob = b"MOCK embedded image"
    filename = hashlib.sha256(blob).hexdigest() + ".png"
    graph = build_word_graph({"partial": False, "blocks": [
        dict(block=1, ordinal=1, kind="image", level=0, text="〔图片 1〕", omitted=False,
             images=[{"filename": filename, "alt": "MOCK image"}]),
    ]}, "0" * 64, "MOCK.docx")
    library = GraphLibrary(tmp_path / "images.sqlite3")
    app = create_workspace(library, {"a": "one", "b": "two"}, Path("unused"),
                           word_importer=lambda *_a, **_k: (graph, {filename: blob}))
    state = request(app, "POST", "/graphs/word?name=MOCK.docx", content=b"MOCK",
                    headers={"Host": "127.0.0.1", "Authorization": "Bearer a"})
    assert state.status_code == 201
    route = f"/graphs/{state.json()['id']}/word-images/{filename}"
    own = request(app, "GET", route, headers={"Host": "127.0.0.1", "Authorization": "Bearer a"})
    other = request(app, "GET", route, headers={"Host": "127.0.0.1", "Authorization": "Bearer b"})
    assert own.content == blob and own.headers["content-type"] == "image/png"
    assert other.status_code == 404
