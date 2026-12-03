"""Offline regressions. The recognized note lines in this suite are MOCK."""

import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageDraw, ImageStat
from pypdf import PdfReader

from frontend import wiki_graph_photo
from frontend.wiki_graph_workspace import create_workspace
from jev_rag import wiki_graph_render
from jev_rag.wiki_graph import MAX_NODES, GraphLibrary
from tests.test_task_service import request


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    image = BytesIO()
    Image.new("RGB", (500, 500), "#ffffff").save(image, "PNG")
    photo = image.getvalue()
    calls = []

    def mock_ocr(png):
        calls.append(png)
        return [
            {"text": "2 ． 路 线 安 排", "box": [32, 230, 210, 252]},
            {"text": "周 末 骑 行 计 划", "box": [135, 35, 380, 73]},
            {"text": "查 看 天 气", "box": [225, 365, 340, 387]},
            {"text": "1 ． 1 检 查 车 胎", "box": [72, 146, 265, 168]},
            {"text": "1 ． 出 发 准 备", "box": [32, 97, 210, 119]},
            {"text": "• 沿 河 骑 行", "box": [73, 280, 246, 302]},
        ]

    monkeypatch.setattr(wiki_graph_photo, "recognize", mock_ocr)
    path = tmp_path / "library.sqlite3"
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if not font.is_file():
        font = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    owner = {"Authorization": "Bearer writer"}
    other = {"Authorization": "Bearer reader"}

    def open_client(local_recognizer=None):
        app = create_workspace(GraphLibrary(path), {"writer": "owner", "reader": "other"}, font,
                               local_recognizer=local_recognizer)
        def send(method, endpoint, *, headers=None, **kwargs):
            return request(app, method, endpoint, headers={"Host": "127.0.0.1", **owner,
                           **(headers or {})}, **kwargs)
        return send

    return open_client, photo, calls, other


def upload(client, photo):
    response = client("POST", "/graphs/photo", content=photo)
    assert response.status_code == 201
    return response.json()


def test_photo_structure_and_location(workspace):
    open_client, photo, calls, _ = workspace
    client = open_client()
    state = upload(client, photo)
    graph = state["graph"]
    assert graph["source_sha256"] == hashlib.sha256(photo).hexdigest()
    assert [node["text"] for node in graph["nodes"]] == [
        "周末骑行计划", "1. 出发准备", "1.1 检查车胎", "2. 路线安排", "• 沿河骑行", "查看天气",
    ]
    assert [node["parent"] for node in graph["nodes"]] == [None, 1, 2, 1, 4, None]
    assert graph["nodes"][-1]["suggestion"]["parent"] == 4
    assert "路线安排" in graph["nodes"][-1]["suggestion"]["reason"]
    assert graph["nodes"][-1]["source"]["region"] == {
        "left": .45, "top": .73, "right": .68, "bottom": .774,
    }
    assert len(calls) == 1
    assert client("GET", "/graphs").json() == []
    assert client("GET", "/graphs/drafts").json() == [
        {"id": state["id"], "revision": 1, "name": "周末骑行计划"}
    ]
    assert client("GET", f'/graphs/{state["id"]}/pdf?revision=1').status_code == 409


def test_configured_local_recognizer_preserves_source_and_review(workspace):
    open_client, photo, windows_calls, _ = workspace
    local_calls = []

    def local_recognizer(png):
        local_calls.append(png)
        return [{"text": "26℃", "box": [100, 90, 140, 120]}]

    client = open_client(local_recognizer)
    state = upload(client, photo)
    node, = state["graph"]["nodes"]
    assert node["relation"] == "unclassified" and node["needs_review"]
    assert state["graph"]["source_origin"] == "local_ocr"
    assert state["graph"]["source_sha256"] == hashlib.sha256(photo).hexdigest()
    assert client("POST", f'/graphs/{state["id"]}/ignored-ocr',
                  json={"revision": 1, "node_id": node["id"]}).status_code == 200
    assert client("POST", "/graphs/photo?manual=true", content=photo).status_code == 201
    assert len(local_calls) == 1 and not windows_calls


def test_low_score_photo_line_is_kept_for_review(workspace):
    open_client, photo, _, _ = workspace

    def local_recognizer(_png):
        return [
            {"text": "低分文字保留", "score": .82, "box": [10, 21, 150, 50]},
            {"text": "高分文字", "score": .96, "box": [10, 60, 150, 88]},
        ]

    client = open_client(local_recognizer)
    state = upload(client, photo)
    first, second = state["graph"]["nodes"]
    assert first["source"]["text"] == "低分文字保留" and first["needs_review"]
    assert second["source"]["text"] == "高分文字" and not second["needs_review"]
    response = client("POST", f'/graphs/{state["id"]}/confirm', json={"revision": 1})
    assert response.status_code == 409


def test_dense_photo_can_be_retried_manually_without_overwriting_a_draft(workspace):
    open_client, photo, _, _ = workspace
    existing = upload(open_client(), photo)
    records = [
        {"text": f"手写行 {line + 1}", "box": [32, 2 + 4 * line, 170, 5 + 4 * line]}
        for line in range(MAX_NODES + 1)
    ]
    client = open_client(lambda _: records)
    dense = client("POST", "/graphs/photo", content=photo)
    assert dense.status_code == 400
    assert f"{MAX_NODES + 1} 行" in dense.json()["detail"] and "直接补录" in dense.json()["detail"]
    assert [item["id"] for item in client("GET", "/graphs/drafts").json()] == [existing["id"]]
    manual = client("POST", "/graphs/photo?manual=true", content=photo).json()
    assert not manual["graph"]["nodes"] and manual["id"] != existing["id"]
    assert client("GET", f'/graphs/{existing["id"]}').json() == existing

    supported = MAX_NODES - 1
    records[:] = records[:supported]
    imported = upload(client, photo)
    assert [node["text"] for node in imported["graph"]["nodes"]] == [r["text"] for r in records]
    preview = client("GET", f'/graphs/{imported["id"]}/preview?revision=1')
    assert preview.status_code == 200 and len(preview.json()["boxes"]) == supported


def test_pdf_of_very_tall_graph_keeps_both_ends(monkeypatch):
    tall = Image.new("RGB", (8, 66_000), "white")
    draw = ImageDraw.Draw(tall)
    draw.rectangle((0, 0, 7, 20), fill="red")
    draw.rectangle((0, 65_979, 7, 65_999), fill="blue")
    monkeypatch.setattr(wiki_graph_render, "render", lambda *_: (tall, []))
    pdf = PdfReader(BytesIO(wiki_graph_render.render_pdf(None, Path("unused"))))
    embedded = pdf.pages[0].images[0].image.convert("RGB")
    assert len(pdf.pages) == 1 and embedded.height == 65_500
    red, green, _ = embedded.getpixel((4, 5))
    assert red > 240 and green < 15
    red, _, blue = embedded.getpixel((4, embedded.height - 5))
    assert blue > 240 and red < 15


def test_photo_accepts_single_jpeg_and_rejects_multiple_frames(workspace):
    open_client, _, calls, _ = workspace
    client = open_client()
    image = Image.new("RGB", (500, 600), "white")
    jpeg = BytesIO()
    exif = Image.Exif()
    exif[274] = 6  # EXIF stores the photo rotated relative to its display orientation.
    image.save(jpeg, "JPEG", exif=exif)
    result = upload(client, jpeg.getvalue())
    assert result["graph"]["source_sha256"] == hashlib.sha256(jpeg.getvalue()).hexdigest()
    assert len(calls) == 1
    with Image.open(BytesIO(calls[0])) as oriented:
        assert oriented.size == (600, 500)

    for image_format in ("PNG", "MPO"):
        multi_frame = BytesIO()
        image.save(multi_frame, image_format, save_all=True,
                   append_images=[Image.new("RGB", image.size, "black")])
        response = client("POST", "/graphs/photo", content=multi_frame.getvalue())
        assert response.status_code == 400
        assert "包含多张图像" in response.json()["detail"]
    assert len(calls) == 1


def test_no_recognized_text_stays_editable_and_manual_import_skips_ocr(workspace, monkeypatch):
    open_client, photo, calls, other = workspace
    client = open_client()
    manual = client("POST", "/graphs/photo?manual=true", content=photo)
    assert manual.status_code == 201 and manual.json()["graph"]["source_origin"] == "manual_photo"
    assert not calls
    assert client("POST", "/graphs/photo?manual=true", content=b"broken").status_code == 400
    monkeypatch.setattr(wiki_graph_photo, "recognize", lambda _: [])
    draft = upload(client, photo)
    assert draft["graph"]["nodes"] == [] and draft["graph"]["incomplete_ocr"]
    path = f'/graphs/{draft["id"]}'
    assert client("GET", path, headers=other).status_code == 404
    assert client("GET", path + "/preview?revision=1").json()["boxes"] == []
    assert client("POST", path + "/confirm", json={"revision": 1}).status_code == 409
    assert client("GET", path + "/pdf?revision=1").status_code == 409

    edit = {"revision": 1, "node_id": None, "text": "x² + y² = r²", "parent": None}
    region = {"left": 0.2, "top": 0.3, "right": 0.6, "bottom": 0.5}
    source = {"source_sha256": draft["graph"]["source_sha256"], "region": region}
    saved = client("POST", path + "/edit", json={**edit, "manual_source": source}).json()
    assert saved["revision"] == 2 and saved["graph"]["nodes"][0]["id"] == 1
    assert open_client()("GET", path).json() == saved
    assert client("POST", path + "/confirm", json={"revision": 2}).status_code == 409
    assert client("POST", path + "/edit", json={
        **edit, "revision": 2, "node_id": 1, "reviewed": True,
    }).json()["revision"] == 3
    assert client("POST", path + "/confirm", json={"revision": 3}).status_code == 200
    assert client("GET", path + "/pdf?revision=3").status_code == 200


def test_blank_notebook_template_does_not_create_content(workspace, monkeypatch):
    open_client, photo, _, _ = workspace
    template = [
        {"text": "NO.", "box": [390, 34, 405, 43]},
        {"text": "Date", "box": [391, 47, 414, 56]},
        {"text": "88", "box": [245, 477, 256, 486]},
    ]
    monkeypatch.setattr(wiki_graph_photo, "recognize", lambda _: template)
    client = open_client()
    draft = upload(client, photo)
    assert draft["graph"]["nodes"] == [] and draft["graph"]["incomplete_ocr"]
    assert client("POST", f"/graphs/{draft['id']}/confirm", json={"revision": 1}).status_code == 409

    filled = [template[0], {**template[1], "text": "Date: 2026-11-26"}]
    monkeypatch.setattr(wiki_graph_photo, "recognize", lambda _: filled)
    assert any(
        node["text"] == "Date: 2026-11-26"
        for node in upload(client, photo)["graph"]["nodes"]
    )


def test_reopen_confirm_and_export_same_edited_graph(workspace):
    open_client, photo, _, _ = workspace
    client = open_client()
    draft = upload(client, photo)
    path = f'/graphs/{draft["id"]}'
    new = client("POST", path + "/edit", json={
        "revision": 1, "node_id": 6, "text": "确认天气预报", "parent": 2,
    }).json()
    assert new["revision"] == 2
    assert client("POST", path + "/confirm", json={"revision": 1}).status_code == 409
    for _ in range(2):
        saved = client("POST", path + "/confirm", json={"revision": 2})
        assert saved.status_code == 200
        assert saved.json()["confirmed_revision"] == 2
    reopened = open_client()
    assert reopened("GET", "/graphs").json() == [
        {"id": draft["id"], "revision": 2, "name": "周末骑行计划"}
    ]
    assert reopened("GET", "/graphs/drafts").json() == []
    result = reopened("GET", path).json()["graph"]
    assert result["nodes"][-1]["text"] == "确认天气预报"
    assert result["nodes"][-1]["parent"] == 2
    assert result["nodes"][-1]["suggestion"] is None
    confirmed = reopened("GET", path + "/preview?revision=2&confirmed=true").json()
    assert confirmed["graph"] == result
    assert len(confirmed["boxes"]) == 6
    response = reopened("GET", path + "/pdf?revision=2")
    assert response.status_code == 200
    pdf = PdfReader(BytesIO(response.content))
    assert len(pdf.pages) == 1
    assert len(pdf.pages[0].images) == 1
    assert pdf.attachments == {}
    graph_image = Image.open(BytesIO(base64.b64decode(confirmed["image"])))
    pdf_image = pdf.pages[0].images[0].image
    assert graph_image.size == pdf_image.size
    assert max(ImageStat.Stat(ImageChops.difference(graph_image, pdf_image)).mean) < 2

    changed = reopened("POST", path + "/edit", json={
        "revision": 2, "node_id": 6, "text": "确认天气预报", "parent": None,
    }).json()
    assert changed["revision"] == 3
    assert reopened("GET", path + "/pdf?revision=3").status_code == 409
    assert reopened("POST", path + "/confirm", json={"revision": 2}).status_code == 409
    assert reopened("GET", path + "/preview?revision=2&confirmed=true").json() == confirmed
    assert reopened("GET", "/graphs").json()[0]["revision"] == 2
    assert reopened("GET", "/graphs/drafts").json()[0]["revision"] == 3
    assert reopened("POST", path + "/confirm", json={"revision": 3}).status_code == 200
    assert reopened("GET", path + "/preview?revision=3&confirmed=true").json()[
        "graph"]["nodes"][-1]["parent"] is None


def test_owner_and_host_protection(workspace):
    open_client, photo, calls, other = workspace
    client = open_client()
    assert client("POST", "/graphs/photo", content=photo, headers={
        "Authorization": "Bearer invalid"}).status_code == 401
    assert not calls
    assert client("GET", "/graphs", headers={"Host": "untrusted.local"}).status_code == 400
    state = upload(client, photo)
    path = f'/graphs/{state["id"]}'
    assert client("POST", path + "/confirm", json={"revision": 1}).status_code == 200
    assert client("GET", "/graphs", headers=other).json() == []
    assert client("GET", "/graphs/drafts", headers=other).json() == []
    for endpoint in ("", "/pdf?revision=1", "/preview?revision=1&confirmed=true"):
        assert client("GET", path + endpoint, headers=other).status_code == 404
    assert client("POST", path + "/confirm", json={"revision": 1}, headers=other).status_code == 404
    assert client("POST", path + "/edit", json={
        "revision": 1, "node_id": 2, "text": "overwritten", "parent": None,
    }, headers=other).status_code == 404


def test_delete_draft_preserves_confirmed_graph_and_rejects_stale_requests(workspace):
    open_client, photo, _, other = workspace
    client = open_client()
    state = upload(client, photo)
    endpoint = "/graphs/" + state["id"]
    delete = endpoint + "/delete"
    assert client("POST", endpoint + "/confirm", json={"revision": 1}).status_code == 200
    stable_pdf = client("GET", endpoint + "/pdf?revision=1")
    assert stable_pdf.status_code == 200
    assert client("POST", endpoint + "/edit", json={
        "revision": 1, "node_id": 1, "text": "草稿标题", "parent": None,
    }).status_code == 200
    target = {"scope": "draft", "revision": 2, "confirmed_revision": 1}
    assert client("POST", delete, json=target, headers=other).status_code == 404
    assert client("POST", delete, json={**target, "revision": 1}).status_code == 409
    assert client("GET", endpoint).json()["graph"]["nodes"][0]["text"] == "草稿标题"
    response = client("POST", delete, json=target)
    assert response.status_code == 200
    restored = response.json()
    assert restored["graph"] == state["graph"]
    assert restored["confirmed_revision"] == 1 and restored["revision"] == 3
    assert not restored["has_pending"]
    assert client("GET", "/graphs/drafts").json() == []
    assert client("GET", "/graphs").json()[0]["revision"] == 1
    after = client("GET", endpoint + "/pdf?revision=1")
    assert after.status_code == 200
    images = [list(PdfReader(BytesIO(result.content)).pages[0].images)[0].image.tobytes()
              for result in (stable_pdf, after)]
    assert images[0] == images[1]
    assert client("POST", delete, json=target).status_code == 409
    assert client("POST", delete, json={**target, "revision": 3}).status_code == 409
    assert client("POST", endpoint + "/edit", json={
        "revision": 3, "node_id": 1, "text": "再次编辑", "parent": None,
    }).json()["revision"] == 4
    assert client("POST", delete, json={
        "scope": "graph", "revision": 4, "confirmed_revision": 1,
    }).status_code == 200
    assert client("GET", endpoint + "/pdf?revision=1").status_code == 404
    assert client("GET", "/graphs").json() == client("GET", "/graphs/drafts").json() == []


def test_delete_never_confirmed_draft(workspace):
    open_client, photo, _, _ = workspace
    client = open_client()
    target, retained = upload(client, photo), upload(client, photo)
    path = "/graphs/" + target["id"]
    payload = {"scope": "draft", "revision": 1, "confirmed_revision": None}
    assert client("POST", path + "/delete", json={**payload, "scope": "graph"}).status_code == 409
    assert client("POST", path + "/delete", json=payload).status_code == 200
    assert client("GET", path).status_code == 404
    assert [entry["id"] for entry in client("GET", "/graphs/drafts").json()] == [retained["id"]]


def test_duplicate_confirmation_is_atomic_and_invalid_edit_preserves_draft(workspace):
    open_client, photo, _, _ = workspace
    client = open_client()
    state = upload(client, photo)
    path = f'/graphs/{state["id"]}'
    assert client("POST", path + "/edit", json={
        "revision": 1, "node_id": 2, "text": "形成循环", "parent": 3,
    }).status_code == 400
    assert client("GET", path).json() == state
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(
            lambda _: client("POST", path + "/confirm", json={"revision": 1}), range(2)))
    assert [response.status_code for response in responses] == [200, 200]
    assert responses[0].json() == responses[1].json()
    assert len(client("GET", "/graphs").json()) == 1


def test_unreadable_and_malformed_upload(workspace, monkeypatch):
    open_client, photo, calls, _ = workspace
    client = open_client()
    assert client("POST", "/graphs/photo", content=b"example.doc").status_code == 400
    assert client("POST", "/graphs/photo", content=b"x" * (
        wiki_graph_photo.PHOTO_LIMIT + 1)).status_code == 413
    assert not calls
    monkeypatch.setattr(wiki_graph_photo, "recognize", lambda _: [
        {"text": "取□", "box": [12, 55, 123, 80]}
    ])
    state = upload(client, photo)
    path = f'/graphs/{state["id"]}'
    assert state["graph"]["nodes"][0]["needs_review"]
    assert client("POST", path + "/confirm", json={"revision": 1}).status_code == 409
    corrected = client("POST", path + "/edit", json={
        "revision": 1, "node_id": 1, "text": "取水", "parent": None, "reviewed": True,
    })
    assert corrected.status_code == 200
    assert corrected.json()["graph"]["nodes"][0]["source"]["text"] == "取□"
    assert client("POST", path + "/confirm", json={"revision": 2}).status_code == 200


@pytest.mark.parametrize("paper", ["white", "#a09993"])
def test_omitted_visible_ink_and_math_symbols(workspace, monkeypatch, paper):
    open_client, _, _, _ = workspace
    image = Image.new("RGB", (500, 500), paper)
    draw = ImageDraw.Draw(image)
    for y in (50, 100, 150, 200, 250):
        draw.rectangle((20, y, 150, y + 8), fill="black")
    photo = BytesIO()
    image.save(photo, "PNG")
    monkeypatch.setattr(wiki_graph_photo, "recognize", lambda _: [
        {"text": "１ ． x² 和 X₁", "box": [20, 50, 150, 58]},
    ])
    state = upload(open_client(), photo.getvalue())
    assert state["graph"]["incomplete_ocr"] is True
    assert state["graph"]["nodes"][0]["text"] == "1. x² 和 X₁"
    if paper != "white":
        monkeypatch.setattr(wiki_graph_photo, "recognize", lambda _: [
            {"text": f"{number}. 一行文字", "box": [20, y, 150, y + 8]}
            for number, y in enumerate((50, 100, 150, 200, 250), 1)
        ])
        assert upload(open_client(), photo.getvalue())["graph"]["incomplete_ocr"] is False


def test_circled_numbering_preserves_indent_and_stops_at_dedent(workspace, monkeypatch):
    open_client, photo, _, _ = workspace
    monkeypatch.setattr(wiki_graph_photo, "recognize", lambda _: [
        {"text": "设备巡检", "box": [10, 10, 94, 25]},
        {"text": "① 进场准备", "box": [14, 44, 176, 75]},
        {"text": "① 检查工具", "box": [53, 98, 205, 120]},
        {"text": "② 核对清单", "box": [54, 130, 206, 152]},
        {"text": "现场处理", "box": [13, 162, 127, 184]},
        {"text": "① 检查异常", "box": [54, 194, 206, 217]},
        {"text": "② 完成登记", "box": [14, 227, 172, 251]},
    ])
    state = upload(open_client(), photo)
    nodes = state["graph"]["nodes"]
    assert nodes[0]["relation"] == "title"
    assert [node["parent"] for node in nodes] == [None, 1, 2, 2, None, None, 1]
    assert [node["relation"] for node in nodes] == [
        "title", "source", "source", "source", "unclassified", "unclassified", "source",
    ]


def test_nested_numbering_and_wrapped_line_keep_their_chapter(workspace, monkeypatch):
    open_client, photo, _, _ = workspace
    monkeypatch.setattr(wiki_graph_photo, "recognize", lambda _: [
        {"text": "设备巡检", "box": [50, 75, 145, 88]},
        {"text": "一、行前检查", "box": [52, 94, 150, 107]},
        {"text": "1. 冷却系统", "box": [60, 120, 156, 133]},
        {"text": "（1）压力检查", "box": [75, 142, 166, 155]},
        {"text": "① 在标明的测点检查读数并依据设备标牌确定规定范围的", "box": [92, 164, 450, 177]},
        {"text": "下限。", "box": [53, 179, 85, 192]},
        {"text": "② 核对读数", "box": [93, 203, 159, 216]},
        {"text": "(2) 流量检查", "box": [76, 227, 168, 240]},
        {"text": "（1）×2", "box": [92, 251, 147, 264]},
        {"text": "2. 供电系统", "box": [60, 280, 156, 293]},
        {"text": "二、路上检查", "box": [52, 310, 150, 323]},
        {"text": "1. 信号确认", "box": [60, 334, 161, 347]},
        {"text": "1.1 检查信号灯", "box": [76, 357, 177, 370]},
    ])
    nodes = upload(open_client(), photo)["graph"]["nodes"]
    assert nodes[0]["relation"] == "title"
    assert [node["parent"] for node in nodes] == [None, 1, 2, 3, 4, None, 4, 3, None, 2, 1, 11, 12]
    assert nodes[5]["suggestion"]["parent"] == 5
    assert nodes[3]["source"]["text"] == "（1）压力检查"


def test_mid_page_topic_keeps_prior_content_outside_new_chapter(workspace, monkeypatch):
    open_client, photo, _, _ = workspace
    monkeypatch.setattr(wiki_graph_photo, "recognize", lambda _: [
        {"text": "5. 收尾准备", "box": [45, 90, 300, 105]},
        {"text": "按说明登记和检查。", "box": [48, 111, 389, 126]},
        {"text": "设备运输与存放", "box": [145, 144, 318, 159]},
        {"text": "一、运输步骤", "box": [46, 161, 159, 176]},
        {"text": "二、存放步骤", "box": [46, 251, 159, 266]},
    ])
    nodes = upload(open_client(), photo)["graph"]["nodes"]
    assert nodes[2]["relation"] == "title"
    assert [node["parent"] for node in nodes] == [None, None, None, 3, 3]


def test_right_margin_annotation_is_not_the_page_title(workspace, monkeypatch):
    open_client, photo, _, _ = workspace
    monkeypatch.setattr(wiki_graph_photo, "recognize", lambda _: [
        {"text": "MOCK 续上页", "box": [439, 6, 493, 33]},
        {"text": "1. 核对材料", "box": [40, 65, 178, 81]},
        {"text": "记录条件与结果", "box": [42, 100, 187, 116]},
    ])
    graph = upload(open_client(), photo)["graph"]
    note, heading, _ = graph["nodes"]
    assert note["source"]["text"] == "MOCK 续上页"
    assert note["relation"] == "unclassified"
    assert heading["relation"] == "source" and heading["parent"] is None


def test_formula_transcription_requires_review_before_confirmation(workspace, monkeypatch):
    open_client, photo, _, _ = workspace
    monkeypatch.setattr(wiki_graph_photo, "recognize", lambda _: [
        {"text": "复习笔记", "box": [30, 14, 115, 35]},
        {"text": "月均值二日均值之和÷记录天数", "box": [30, 75, 330, 93]},
    ])
    client = open_client()
    draft = upload(client, photo)
    path = f"/graphs/{draft['id']}"
    formula = draft["graph"]["nodes"][1]
    assert formula["needs_review"]
    assert client("POST", path + "/confirm", json={"revision": 1}).status_code == 409
    assert client("GET", path + "/pdf?revision=1").status_code == 409
    edited = client("POST", path + "/edit", json={
        "revision": 1, "node_id": formula["id"], "text": "月均值=日均值之和÷记录天数",
        "parent": None, "reviewed": True,
    }).json()
    assert edited["graph"]["nodes"][1]["source"] == formula["source"]
    assert client("POST", path + "/confirm", json={"revision": 2}).status_code == 200


def test_page_number_and_geometry_ocr_fragments(workspace, monkeypatch):
    open_client, photo, _, _ = workspace
    monkeypatch.setattr(wiki_graph_photo, "recognize", lambda _: [
        {"text": "４８", "box": [224, 45, 260, 76]},
        {"text": "∴△ADE △ABC", "box": [120, 105, 350, 119]},
        {"text": r"AB\frac", "box": [120, 133, 220, 147]},
        {"text": "5. 如图，已知 DE∥BC", "box": [40, 240, 370, 255]},
        {"text": "求面积比。", "box": [40, 270, 230, 284]},
    ])
    nodes = upload(open_client(), photo)["graph"]["nodes"]
    assert nodes[0]["relation"] == "unclassified"
    assert nodes[3]["parent"] is None and nodes[3]["relation"] == "source"
    assert [node["needs_review"] for node in nodes] == [False, True, True, True, False]


def test_ignored_ocr_can_be_restored_without_changing_a_confirmed_version(workspace):
    open_client, photo, _, other = workspace
    client = open_client()
    original = upload(client, photo)
    path = f"/graphs/{original['id']}"
    endpoint = path + "/ignored-ocr"
    original_node = original["graph"]["nodes"][-1]
    assert client("POST", path + "/confirm", json={"revision": 1}).status_code == 200
    assert client("POST", endpoint, json={"revision": 1, "node_id": 4}).status_code == 409
    ignored = client("POST", endpoint, json={"revision": 1, "node_id": original_node["id"]})
    assert ignored.status_code == 200
    assert ignored.json()["confirmed_revision"] == 1
    assert original_node not in ignored.json()["graph"]["nodes"]
    assert client("POST", endpoint, json={"revision": 1, "node_id": 5}).status_code == 409
    assert client("GET", endpoint + "?revision=2", headers=other).status_code == 404
    assert client("GET", endpoint + "?revision=1").status_code == 409
    assert client("POST", endpoint, headers=other, json={"revision": 2, "node_id": 5}).status_code == 404
    assert client("GET", path + "/preview?revision=1&confirmed=true").json()["graph"] == original["graph"]
    assert client("GET", path + "/pdf?revision=1").status_code == 200
    assert client("GET", path + "/pdf?revision=2").status_code == 409

    client = open_client()
    assert client("GET", endpoint + "?revision=2").json() == [original_node]
    added = client("POST", path + "/edit", json={"revision": 2, "node_id": None,
                                                  "text": "补录", "parent": None}).json()
    assert added["graph"]["nodes"][-1]["id"] > original_node["id"]
    restored = client("POST", endpoint, json={"revision": 3, "node_id": original_node["id"],
                                                "restore": True})
    assert restored.status_code == 200
    assert original_node in restored.json()["graph"]["nodes"]
    assert client("GET", endpoint + "?revision=4").json() == []


def test_manual_region_provenance_and_review_gate(workspace, tmp_path):
    open_client, photo, _, other = workspace
    client = open_client()
    state = upload(client, photo)
    path = f'/graphs/{state["id"]}'
    capabilities = client("GET", "/graphs/capabilities").json()
    assert capabilities["manual_source_regions"] and capabilities["concept_links"]
    region = {"left": 0.2, "top": 0.3, "right": 0.6, "bottom": 0.5}
    source = {"source_sha256": state["graph"]["source_sha256"], "region": region}
    edit = {"revision": 1, "node_id": None, "text": "v = d / t", "parent": 2, "reviewed": True}
    for changed_source, status in [
        ({**source, "source_sha256": "0" * 64}, 409),
        ({**source, "region": {**region, "right": region["left"]}}, 422),
    ]:
        assert client("POST", path + "/edit", json={
            **edit, "manual_source": changed_source,
        }).status_code == status
    assert client("POST", path + "/edit", headers=other, json={
        **edit, "manual_source": source,
    }).status_code == 404
    assert client("POST", path + "/edit", json={
        **edit, "node_id": 3, "manual_source": source,
    }).status_code == 400
    result = client("POST", path + "/edit", json={**edit, "manual_source": source})
    assert result.status_code == 200
    saved = open_client()("GET", path).json()
    node = saved["graph"]["nodes"][-1]
    assert saved["revision"] == 2 and node["parent"] == 2 and node["needs_review"]
    assert node["source"] == {"text": "v = d / t", "region": region, "manual": True}
    assert client("POST", path + "/confirm", json={"revision": 2}).status_code == 409
    assert client("GET", path + "/pdf?revision=2").status_code == 409
    review = client("POST", path + "/edit", json={
        **edit, "revision": 2, "node_id": node["id"], "text": "v = Δd / Δt",
    })
    assert review.status_code == 200
    assert review.json()["graph"]["nodes"][-1]["source"] == node["source"]
    assert client("POST", path + "/confirm", json={"revision": 3}).status_code == 200
    assert client("GET", path + "/pdf?revision=3").status_code == 200
    moved = client("POST", path + "/edit", json={
        **edit, "revision": 3, "node_id": node["id"], "text": "v = Δd / Δt",
        "manual_source": {**source, "region": {**region, "left": 0.25}},
    })
    assert moved.status_code == 200
    assert moved.json()["graph"]["nodes"][-1]["needs_review"]
    assert client("POST", path + "/confirm", json={"revision": 4}).status_code == 409
    assert client("GET", path + "/pdf?revision=3").status_code == 200

    library = GraphLibrary(tmp_path / "library.sqlite3")
    with closing(library.connect()) as database:
        draft = library.row(database, "owner", state["id"])["draft"]
        confirmation = database.execute(
            "SELECT graph FROM confirmations WHERE graph_id = ? AND revision = 3",
            (state["id"],),
        ).fetchone()["graph"]
    for stored in (draft, confirmation):
        sources = [item["source"] for item in json.loads(stored)["nodes"]]
        assert all("manual" not in source for source in sources[:-1])
        assert sources[-1]["manual"] is True


def test_cross_branch_links_are_source_bound_and_versioned(workspace):
    open_client, photo, _, other = workspace
    client = open_client()
    draft = upload(client, photo)
    path = f'/graphs/{draft["id"]}'
    link = {"source": 3, "target": 4, "kind": "uses", "evidence": 2}
    for changed in ({"target": 3}, {"evidence": 99}):
        assert client("POST", path + "/links", json={
            "revision": 1, "link": {**link, **changed},
        }).status_code == 400
    assert client("POST", path + "/links", headers=other, json={
        "revision": 1, "link": link,
    }).status_code == 404
    assert client("POST", path + "/links", json={
        "revision": 1, "link": link,
    }).json()["revision"] == 2
    assert open_client()("GET", path).json()["graph"]["links"] == [link]
    assert client("POST", path + "/links", json={
        "revision": 1, "link": link, "remove": True,
    }).status_code == 409
    assert client("POST", path + "/confirm", json={"revision": 2}).status_code == 200
    preview = client("GET", path + "/preview?revision=2&confirmed=true").json()
    assert preview["graph"]["links"] == [link]
    assert client("POST", path + "/links", json={
        "revision": 2, "link": {**link, "evidence": 3},
    }).status_code == 400
    assert client("POST", path + "/links", json={
        "revision": 2, "link": link, "remove": True,
    }).json()["graph"]["links"] == []
    assert client("GET", path + "/preview?revision=2&confirmed=true").json() == preview
    assert client("GET", path + "/pdf?revision=2").status_code == 200
