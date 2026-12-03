"""Opt-in loopback workspace. Owners are supplied by the host, never by a request."""

import base64
import hmac
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from frontend.wiki_graph_pdf import PDF_LIMIT, PDF_PAGE_LIMIT
from frontend.wiki_graph_photo import PHOTO_LIMIT, import_photo
from frontend.wiki_graph_word import WORD_LIMIT
from jev_rag.wiki_graph import (
    CONCEPT_LABELS,
    Confirm,
    Edit,
    GraphConflict,
    GraphError,
    GraphLibrary,
    GraphMissing,
    LinkEdit,
    OCRVisibility,
    RemoveGraph,
)
from jev_rag.wiki_graph_render import render, render_pdf

ASSETS = Path(__file__).parent


def create_workspace(library: GraphLibrary, tokens: dict[str, str], font: Path, *,
                     local_recognizer=None, pdf_importer=None, word_importer=None, wiki_url=None,
                     private_entry=False, photo_ocr=True):
    if not tokens or any(not token or not owner for token, owner in tokens.items()):
        raise ValueError("Host-owned local credentials required")
    tokens = dict(tokens)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"])

    @app.middleware("http")
    async def private_response(request, call_next):
        response = await call_next(request)
        response.headers.update({
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; img-src blob:; base-uri 'none'; frame-ancestors 'none'; "
            "form-action 'none'",
        })
        return response

    def owner(authorization: Annotated[str | None, Header()] = None):
        for token, identity in tokens.items():
            if hmac.compare_digest((authorization or "").encode(), ("Bearer " + token).encode()):
                return identity
        raise HTTPException(401, "请通过本地图谱工作台的启动链接打开。")

    Owner = Annotated[str, Depends(owner)]
    Revision = Annotated[int, Query(ge=1)]

    @app.exception_handler(GraphError)
    async def graph_error(_, error):
        status = 404 if isinstance(error, GraphMissing) else (
            409 if isinstance(error, GraphConflict) else 400
        )
        return JSONResponse({"detail": str(error)}, status_code=status)

    @app.exception_handler(ValidationError)
    async def graph_validation(_, error):
        message = error.errors(include_input=False, include_context=False)[0]["msg"]
        return JSONResponse({"detail": message.removeprefix("Value error, ")}, status_code=400)

    def serve(filename):
        async def file():
            return FileResponse(ASSETS / filename)
        return file

    @app.get("/")
    def home(request: Request, view: str = "", focus: str = "", graph: str = "", draft: str = ""):
        page = (ASSETS / "wiki-graph.html").read_text(encoding="utf-8")
        wiki = f'<a href="{escape(wiki_url)}">知识 Wiki</a>' if wiki_url else ""
        integrated = request.scope.get("root_path", "").endswith("/personal-graph")
        library_view = integrated and (view == "library" or focus in {"library", "drafts"})
        drafts_view = library_view and focus == "drafts"
        entry = ("library" if library_view else "detail" if graph or draft else "editor") if integrated else "standalone"
        heading = "h1" if library_view else "h2"
        return HTMLResponse(page.replace("<!-- wiki-navigation -->", wiki)
                            .replace("<!-- graph-page-title -->", "个人图谱库" if library_view else "个人图谱")
                            .replace("<!-- graph-library-heading -->", f'<{heading} id="library-heading">个人图谱库</{heading}>')
                            .replace(" data-graph-start", " hidden" if entry == "detail" else "")
                            .replace(" data-graph-import", " hidden" if library_view else "")
                            .replace(" data-graph-manage", " hidden" if integrated and not library_view else "")
                            .replace(" data-workbench-current", ' aria-current="location"' if library_view else "")
                            .replace(" data-graph-current", "" if library_view else ' aria-current="page"')
                            .replace(" data-library-tabs", "" if library_view else " hidden")
                            .replace(" data-library-saved", ' aria-current="page"' if library_view and not drafts_view else "")
                            .replace(" data-library-drafts", ' aria-current="page"' if drafts_view else "")
                            .replace(" data-graph-saved", " hidden" if library_view else "")
                            .replace(" data-graph-drafts", " hidden" if library_view else "")
                            .replace(" data-graph-entry", f' data-graph-entry="{entry}"')
                            .replace("<body ", "<body data-private-entry " if private_entry else "<body ", 1))

    for route, name in [
        ("/wiki-graph.js", "wiki-graph.js"),
        ("/wiki-graph.css", "wiki-graph.css"), ("/design-system.css", "design-system.css"),
        ("/wiki-mindmap.js", "mindmap/map.bundle.js"),
        ("/wiki-formula.js", "mindmap/formula.bundle.js"),
        ("/mindmap/map.theme.css", "mindmap/map.theme.css"),
    ]:
        app.add_api_route(route, serve(name), methods=["GET"])

    async def upload_bytes(request, limit, overflow):
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > limit:
                raise HTTPException(413, overflow)
            data.extend(chunk)
        return bytes(data)

    @app.post("/graphs/photo", status_code=201)
    async def upload(request: Request, identity: Owner, manual: bool = False):
        if not manual and not photo_ocr:
            raise HTTPException(409, "在线内测暂支持照片手动整理。")
        image = await upload_bytes(request, PHOTO_LIMIT, "照片超过 12 MB。")
        graph = await run_in_threadpool(import_photo, image, manual=manual,
                                        local_recognizer=local_recognizer)
        return await run_in_threadpool(library.create, identity, graph)

    @app.post("/graphs/pdf", status_code=201)
    async def upload_pdf(request: Request, identity: Owner,
                         name: Annotated[str, Query(min_length=1, max_length=260)],
                         pages: Annotated[str, Query(max_length=24)] = "",
                         formulas: Annotated[str, Query(max_length=48)] = ""):
        if pdf_importer is None:
            raise HTTPException(503, "此本地服务尚未启用 PDF 导入。")
        data = await upload_bytes(request, PDF_LIMIT, "PDF 超过 20 MB。")
        graph, images = await run_in_threadpool(pdf_importer, data, name=name, pages=pages, formulas=formulas)
        return await run_in_threadpool(library.create, identity, graph, pdf_pages=images)

    @app.post("/graphs/word", status_code=201)
    async def upload_word(request: Request, identity: Owner,
                          name: Annotated[str, Query(min_length=1, max_length=260)]):
        if word_importer is None:
            raise HTTPException(503, "此本地服务尚未启用 Word 导入。")
        data = await upload_bytes(request, WORD_LIMIT, "Word 文件超过 20 MB。")
        graph, images = await run_in_threadpool(word_importer, data, name=name)
        return await run_in_threadpool(library.create, identity, graph, word_images=images)

    @app.get("/graphs")
    def saved(identity: Owner):
        return library.saved(identity)

    @app.get("/graphs/drafts")
    def drafts(identity: Owner):
        return [{"id": state.id, "revision": state.revision, "name": state.graph.name}
                for state in library.pending(identity)]

    @app.get("/graphs/capabilities")
    def capabilities(identity: Owner):
        return {"manual_source_regions": True, "manual_photo_import": True, "photo_ocr": photo_ocr, "delete_graphs": True,
                "concept_links": True, "link_labels": CONCEPT_LABELS, "ignore_ocr": True,
                "pdf_import": pdf_importer is not None, "pdf_page_limit": PDF_PAGE_LIMIT,
                "word_import": word_importer is not None}

    @app.get("/graphs/{identifier}")
    def read(identifier: UUID, identity: Owner):
        return library.read(identity, str(identifier))

    @app.post("/graphs/{identifier}/delete")
    def remove(identifier: UUID, payload: RemoveGraph, identity: Owner):
        return library.remove(identity, str(identifier), payload)

    @app.get("/graphs/{identifier}/pages/{page}")
    def pdf_page(identifier: UUID, page: int, identity: Owner):
        return Response(library.pdf_page(identity, str(identifier), page), media_type="image/png")

    @app.get("/graphs/{identifier}/word-images/{filename}")
    def word_image(identifier: UUID, filename: str, identity: Owner):
        data = library.word_image(identity, str(identifier), filename)
        return Response(data, media_type="image/png" if filename.endswith(".png") else "image/jpeg")

    @app.post("/graphs/{identifier}/edit")
    def edit(identifier: UUID, payload: Edit, identity: Owner):
        return library.edit(identity, str(identifier), payload)

    @app.get("/graphs/{identifier}/ignored-ocr")
    def ignored_ocr(identifier: UUID, revision: Revision, identity: Owner):
        return library.ignored_ocr(identity, str(identifier), revision)

    @app.post("/graphs/{identifier}/ignored-ocr")
    def set_ocr_visibility(identifier: UUID, payload: OCRVisibility, identity: Owner):
        return library.set_ocr_visibility(identity, str(identifier), payload)

    @app.post("/graphs/{identifier}/links")
    def edit_link(identifier: UUID, payload: LinkEdit, identity: Owner):
        return library.edit_link(identity, str(identifier), payload)

    @app.post("/graphs/{identifier}/confirm")
    def confirm(identifier: UUID, payload: Confirm, identity: Owner):
        return library.confirm(identity, str(identifier), payload.revision)

    @app.get("/graphs/{identifier}/preview")
    def preview(identifier: UUID, revision: Revision, identity: Owner, confirmed: bool = False):
        if confirmed:
            graph = library.confirmed(identity, str(identifier), revision)
        else:
            state = library.read(identity, str(identifier))
            if state.revision != revision:
                raise GraphConflict("草稿已变更，请重新打开。")
            graph = state.graph
        image, boxes = render(graph, font)
        output = BytesIO()
        image.save(output, "PNG")
        return {"graph": graph, "image": base64.b64encode(output.getvalue()).decode(),
                "boxes": boxes}

    @app.get("/graphs/{identifier}/pdf")
    def export(identifier: UUID, revision: Revision, identity: Owner):
        graph = library.confirmed(identity, str(identifier), revision)
        return Response(render_pdf(graph, font), media_type="application/pdf", headers={
            "Content-Disposition": f'attachment; filename="wiki-graph-v{revision}.pdf"',
        })

    return app
