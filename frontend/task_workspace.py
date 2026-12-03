"""Explicit loopback-only workspace for offline task development."""

from html import escape
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import Header, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from frontend.task_service import create_task_app
from frontend.ui_icons import icon

ASSETS = Path(__file__).parent
PUBLIC_DIAGRAM_ERRORS = {"no_public_paper_evidence_for_diagram", "public_diagram_preview_changed",
                         "workspace_benchmark_already_started", "public_workspace_authorization_required",
                         "public_workspace_run_in_progress", "public_workspace_run_unavailable",
                         "public_diagram_reprepare_source_unavailable",
                         "project_api_paused_explicit_resume_required"}


class PublicDiagramQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=600)
    kind: Literal["comparison", "flow"] = "comparison"


class ReviewedDiagramQuestion(PublicDiagramQuestion):
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reprepared_from: UUID | None = None


class ConfirmPublicPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class AgentPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=600)
    previous_question: str | None = Field(default=None, max_length=600)
    module: Literal["workbench", "wiki"]
    public_input: bool = False
    request_id: UUID | None = None


def diagram_conflict(error):
    code = str(error)
    return HTTPException(409, code if code in PUBLIC_DIAGRAM_ERRORS else "acceptance_record_unavailable")


def create_workspace(service, *, graph_app=None, acceptance=None, benchmark=None, diagram_history=None,
                     public_preview=None, public_prepare=None, public_runs=None, wiki_url=None, agent=None,
                     model_planner=None, public_model=None, desktop_entry=False, private_entry=False):
    if benchmark is not None:
        acceptance = benchmark.result
        diagram_history = None
    app = create_task_app(service, enabled=True)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"])
    headers = {
        "Cache-Control": "no-store",
        "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
        "connect-src 'self'; img-src blob:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
    }

    def serve(filename):
        async def response():
            return FileResponse(ASSETS / filename, headers=headers)
        return response

    def svg_artifact(run, artifact_id):
        content = run.files.get(str(artifact_id))
        if content is None:
            raise HTTPException(404, "artifact_not_found")
        return Response(content, media_type="image/svg+xml", headers=headers | {
            "Content-Disposition": f'attachment; filename="{artifact_id}.svg"',
            "Content-Security-Policy": "default-src 'none'; sandbox",
        })

    def goal_input(identifier, default=""):
        if not service.diagram_goals:
            return f'<textarea id="{identifier}" required maxlength="6000" rows="3">{default}</textarea>'
        options = "".join(f'<option value="{escape(goal)}">{escape(label)}</option>'
                          for label, goal in service.diagram_goals.items())
        return f'<select id="{identifier}" required>{options}</select>'

    workspace_sections = ""
    has_creation_choices = graph_app is not None and public_prepare is not None and benchmark is None
    if public_prepare is not None:
        create_label = "新建图解或图谱" if has_creation_choices else "新图解"
        saved_tasks = ('<button type="button" data-workspace-section="public-run">已保存任务</button>'
                       if public_runs is not None else '')
        gallery = '<a href="/personal-graph/">个人图谱</a>' if has_creation_choices else ""
        workspace_sections = (
            '<nav id="workspace-sections" aria-label="工作台导航" hidden>'
            '<div class="workspace-section-links">'
            f'<button type="button" data-workspace-section="public-diagram">{create_label}</button>'
            f'{saved_tasks}'
            '<button type="button" data-workspace-section="acceptance">图解记录</button>'
            f'{gallery}'
            '<button type="button" data-workspace-section="setup">离线演练</button>'
            '</div></nav>'
        )
    if graph_app is not None:
        app.mount("/personal-graph", graph_app, name="personal_graph")
    if agent is not None:
        @app.post("/agent/turn")
        def agent_turn(payload: AgentPrompt, authorization: str | None = Header(default=None)):
            owner = service.owner(authorization)
            try:
                turn = (public_model.run(agent, module=payload.module, prompt=payload.prompt,
                                         public_input=payload.public_input, request_id=payload.request_id, owner=owner)
                        if public_model is not None else
                        agent.model_turn(payload.prompt, module=payload.module, planner=model_planner))
            except (OSError, ValueError, KeyError):
                raise HTTPException(409, "agent_local_tool_unavailable") from None
            return JSONResponse(turn, headers=headers)

        if public_model is not None:
            @app.get("/agent/turn/{request_id}/progress")
            async def agent_turn_progress(request_id: UUID, authorization: str | None = Header(default=None)):
                owner = service.owner(authorization)
                return JSONResponse(public_model.progress_for(owner, request_id), headers=headers)

    if acceptance is not None:
        def read_acceptance(authorization, receipt_id):
            service.owner(authorization)
            if receipt_id is not None and diagram_history is None:
                raise HTTPException(404, "acceptance_record_unavailable")
            try:
                run = acceptance() if receipt_id is None else acceptance(receipt_id)
            except (OSError, ValueError, KeyError, TypeError, StopIteration):
                raise HTTPException(409, "acceptance_record_unavailable") from None
            if run.summary["status"] == "missing":
                raise HTTPException(404, "acceptance_record_unavailable")
            return run

        @app.get("/acceptance/diagram")
        def acceptance_result(receipt_id: UUID | None = None, authorization: str | None = Header(default=None)):
            return JSONResponse(read_acceptance(authorization, receipt_id).summary, headers=headers)

        @app.get("/acceptance/diagram/artifacts/{artifact_id}")
        def acceptance_artifact(artifact_id: UUID, receipt_id: UUID | None = None,
                                authorization: str | None = Header(default=None)):
            return svg_artifact(read_acceptance(authorization, receipt_id), artifact_id)

    if diagram_history is not None:
        @app.get("/acceptance/diagram/history")
        def acceptance_history(authorization: str | None = Header(default=None)):
            service.owner(authorization)
            return JSONResponse(diagram_history(), headers=headers)

    if public_preview is not None:
        @app.post("/public-diagram/preview")
        def preview_public_diagram(payload: PublicDiagramQuestion, authorization: str | None = Header(default=None)):
            service.owner(authorization)
            try:
                if payload.kind == "flow" and public_prepare is None:
                    raise ValueError("public_workspace_run_unavailable")
                options = {"kind": "flow"} if payload.kind == "flow" else {}
                return JSONResponse(public_preview(payload.question, **options), headers=headers)
            except (OSError, ValueError, KeyError) as error:
                raise diagram_conflict(error) from None

    if public_prepare is not None:
        @app.post("/public-diagram/prepare")
        def prepare_public_diagram(payload: ReviewedDiagramQuestion, authorization: str | None = Header(default=None)):
            service.owner(authorization)
            try:
                options = {"kind": "flow"} if payload.kind == "flow" else {}
                if payload.reprepared_from is not None:
                    if public_runs is None:
                        raise ValueError("public_diagram_reprepare_source_unavailable")
                    options["reprepared_from"] = public_runs.reprepare_source(payload.reprepared_from)
                return JSONResponse(public_prepare(payload.question, payload.evidence_sha256, **options), headers=headers)
            except (OSError, ValueError, KeyError) as error:
                raise diagram_conflict(error) from None

    if public_runs is not None:
        @app.get("/public-diagram/runs")
        def saved_public_runs(authorization: str | None = Header(default=None)):
            service.owner(authorization)
            return JSONResponse(public_runs.list_saved(), headers=headers)

        def read_public_run(bundle_id, authorization):
            service.owner(authorization)
            try:
                return public_runs.result(bundle_id)
            except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
                raise diagram_conflict(error) from None

        @app.get("/public-diagram/runs/{bundle_id}")
        def public_run_result(bundle_id: UUID, authorization: str | None = Header(default=None)):
            return JSONResponse(read_public_run(bundle_id, authorization).summary, headers=headers)

        @app.get("/public-diagram/runs/{bundle_id}/artifacts/{artifact_id}")
        def public_run_artifact(bundle_id: UUID, artifact_id: UUID, authorization: str | None = Header(default=None)):
            return svg_artifact(read_public_run(bundle_id, authorization), artifact_id)

        @app.post("/public-diagram/runs/{bundle_id}/start", status_code=202)
        def start_public_run(bundle_id: UUID, payload: ConfirmPublicPlan, authorization: str | None = Header(default=None)):
            service.owner(authorization)
            try:
                public_runs.start(bundle_id, payload.plan_sha256)
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise diagram_conflict(error) from None
            return JSONResponse({"status": "submitted"}, status_code=202, headers=headers)

        @app.post("/public-diagram/runs/{bundle_id}/stop")
        def stop_public_run(bundle_id: UUID, authorization: str | None = Header(default=None)):
            service.owner(authorization)
            public_runs.stop(bundle_id)
            return JSONResponse({"status": "stop_requested"}, headers=headers)

    if benchmark is not None:
        @app.post("/acceptance/diagram/start", status_code=202)
        def start_benchmark(payload: dict | None = None, authorization: str | None = Header(default=None)):
            service.owner(authorization)
            try:
                benchmark.start(reviewed_plan_sha256=(payload or {}).get("plan_sha256"))
            except (OSError, ValueError, KeyError) as error:
                raise diagram_conflict(error) from None
            return JSONResponse({"status": "submitted"}, status_code=202, headers=headers)

        @app.post("/acceptance/diagram/stop")
        def stop_benchmark(authorization: str | None = Header(default=None)):
            service.owner(authorization)
            benchmark.stop()
            return JSONResponse({"status": "stop_requested"}, headers=headers)

    @app.get("/")
    def home(view: str = "", task: str = "", section: str = ""):
        page = (ASSETS / "task-workspace.html").read_text(encoding="utf-8")
        tool_views = {"rehearsal": "离线演练"}
        if acceptance is not None:
            tool_views["records"] = "图解实测记录"
        if public_preview is not None:
            tool_views["source"] = "按公开原文准备对比图"
        focused_tool = view if agent is not None and benchmark is None and view in tool_views else ""
        agent_open = agent is not None and not focused_tool
        wiki_open = agent_open and view == "wiki"
        workbench_chat = agent_open and not wiki_open
        portal = agent_open and benchmark is None
        title = tool_views[focused_tool] if focused_tool else "知识 Wiki" if wiki_open else "任务工作台"
        navigation = ""
        sidebar = "" if focused_tool else workspace_sections
        search = ""
        overview = ""
        if agent is not None or wiki_url or graph_app is not None:
            workbench_current = ' aria-current="page"' if not wiki_open else ""
            wiki_current = ' aria-current="page"' if wiki_open else ""
            wiki_link = "/?view=wiki" if agent is not None else escape(wiki_url or "")
            wiki_nav = f'<a href="{wiki_link}"{wiki_current}>知识 Wiki</a>' if wiki_link else ""
            graph_nav = '<a href="/personal-graph/">个人图谱</a>' if graph_app is not None else ""
            navigation = ('<nav class="workspace-nav" aria-label="Jev Agentic Wiki 模块">'
                          f'<a href="/"{workbench_current}>任务工作台</a>'
                          f'{wiki_nav}{graph_nav}</nav>')
        if portal:
            saved_tasks = workbench_chat and public_runs is not None
            links = [f'<button type="button" class="workspace-current" data-workspace-section="workspace-agent">'
                     f'{icon("questions")}{"知识问答" if wiki_open else "工作台"}</button>']
            if saved_tasks:
                links.append(f'<button type="button" data-workspace-section="public-run" data-task-filter="">'
                             f'{icon("archive")}图解任务</button>')
                search = ('<form id="workspace-search" role="search" hidden>'
                          '<label class="agent-sr-only" for="workspace-search-input">搜索图解任务</label>'
                          '<input id="workspace-search-input" type="search" placeholder="搜索图解任务" maxlength="600">'
                          f'<button type="submit" aria-label="搜索图解任务">{icon("search")}</button></form>')
            if wiki_open and wiki_url:
                links.append(f'<a href="{escape(wiki_url)}">{icon("book")}浏览词条</a>')
            sidebar = ('<nav id="workspace-sections" aria-label="当前模块导航" hidden>'
                       f'<div class="workspace-section-links">{"".join(links)}</div></nav>')
            if saved_tasks or (workbench_chat and graph_app is not None):
                overview = (ASSETS / "workbench-overview.html").read_text(encoding="utf-8")
                overview = (overview.replace(" data-only-tasks", "" if saved_tasks else " hidden")
                            .replace(" data-only-graphs", "" if graph_app is not None else " hidden"))
                for name in ("archive", "graph", "book", "arrow"):
                    overview = overview.replace(f"<!-- icon-{name} -->", icon(name))
        mode = ("离线演练（MOCK）。选择题目后读取原文，生成、核验并导出图解。"
                if service.diagram_goals else "离线演练（MOCK）。使用预置的因果自注意力图解，验证任务流程。")
        acceptance_panel = ((ASSETS / "task-acceptance.html").read_text(encoding="utf-8")
                            if acceptance is not None and not agent_open and focused_tool in {"", "records"} else "")
        public = ""
        if public_preview is not None and not agent_open and focused_tool in {"", "source"}:
            public = (ASSETS / "task-public-diagram.html").read_text(encoding="utf-8")
            question = ""
            if benchmark is not None and benchmark.open_comparison:
                public = public.replace('id="public-question-input"', 'id="public-question-input" readonly')
                question = benchmark.plan["payload"]["public_question"]
            creation_choices = has_creation_choices and not focused_tool
            public_title = (title if focused_tool else "新建图解或图谱" if creation_choices else "从公开论文生成对比表")
            public = (public.replace("<!-- public-question-value -->", escape(question))
                      .replace("<!-- public-title -->", public_title)
                      .replace(" data-hide-creation-choices", "" if creation_choices else " hidden"))
        if diagram_history is not None:
            acceptance_panel = acceptance_panel.replace("<!-- diagram-history -->",
                '<div id="acceptance-history" hidden><label for="acceptance-selection">图解记录</label>'
                '<select id="acceptance-selection"><option value="">默认记录</option></select></div>')
        if benchmark is not None:
            acceptance_panel = acceptance_panel.replace("图解实测记录", "单题图解验收").replace(
                "查看已在本机登记的实测结果。打开记录和下载图解均不消耗 API 次数。",
                "启动前请核对固定题目与运行方式。打开结果和下载图解均不消耗 API 次数。"
            )
            start = '' if benchmark.open_comparison else '<button id="acceptance-start" type="button" hidden>开始验收</button>'
            acceptance_panel = acceptance_panel.replace("<!-- acceptance-actions -->", f'<div class="actions">{start}'
                '<button id="acceptance-stop" type="button" hidden>停止验收</button></div>')
        live_section = (ASSETS / "task-public-run.html").read_text(encoding="utf-8") if public_runs is not None else ""
        if workbench_chat and live_section:
            tool_links = "".join(f'<a href="/?view={name}">{tool_views[name]}</a>'
                                 for name in ("records", "source", "rehearsal") if name in tool_views)
            live_section = live_section.replace("<!-- task-tool-links -->",
                                                f'<nav class="task-tool-links" aria-label="图解任务相关工具">{tool_links}</nav>')
        chat = ""
        if agent_open:
            if wiki_open:
                intro = "描述你想了解的问题，Agent 会先理解目标，再决定是否查阅资料。"
                placeholder = "想了解哪个概念？"
                examples = ("什么是 KV Cache？", "Pre-LN 和 Post-LN 有什么区别？")
                links = ((wiki_url, "浏览 Wiki 词条"),) if wiki_url else ()
            else:
                intro = "告诉 Agent 想用图解弄懂哪个问题，或想整理哪份材料。"
                placeholder = "描述你想做的图解或想整理的材料…"
                examples = ("LayerNorm 和 RMSNorm 是否都减均值？",
                            "把一章课堂笔记做成复习用的思维导图。")
                links = ()
            welcome = ("查原文，弄懂技术问题" if wiki_open else "提问做图解，导入材料做图谱" if graph_app is not None
                       else "用图解弄懂技术问题")
            if public_model is not None:
                intro = "仅输入可公开的问题。提交时，问题和所需的公开原文可能发送至 Sub2API。"
            elif model_planner is None:
                intro = "当前未启动模型规划。页面下方可直接打开本机功能。"
            chat = ((ASSETS / "workspace-agent.html").read_text(encoding="utf-8")
                    .replace("<!-- agent-module -->", "wiki" if wiki_open else "workbench")
                    .replace("<!-- agent-wiki-url -->", escape(wiki_url or ""))
                    .replace("<!-- agent-title -->", title)
                    .replace("<!-- agent-public-mode -->", "public" if public_model is not None else "benchmark")
                    .replace("<!-- agent-submit -->", "发送公开问题" if public_model is not None else "发送")
                    .replace("<!-- agent-welcome -->", f'<p class="agent-welcome">{welcome}</p>' if portal else "")
                    .replace("<!-- agent-intro -->", intro)
                    .replace("<!-- agent-placeholder -->", placeholder)
                    .replace("<!-- agent-examples -->", "".join(
                        f'<button type="button">{escape(example)}</button>' for example in examples))
                    .replace("<!-- agent-links -->", "".join(
                        f'<a href="{escape(url)}">{label}</a>' for url, label in links if not portal))
                    .replace("<!-- agent-overview -->", overview)
                    .replace("<!-- agent-saved-tasks -->", live_section if workbench_chat else ""))
        classes = "agent-workspace" if public_prepare is not None or portal or focused_tool else ""
        if portal or focused_tool:
            classes += " workspace-portal"
        if focused_tool:
            classes += " workspace-focused-tool"
        back = '<a class="focused-back" href="/?section=public-run">返回图解任务</a>' if focused_tool else ""
        if focused_tool == "records":
            back += f'<h1>{title}</h1>'
        focus_attributes = f' data-focus-tool="{focused_tool}"' if focused_tool else ""
        if focused_tool == "source" and public_runs is not None:
            focus_attributes += ' data-saved-run-link'
        return HTMLResponse(page.replace("<!-- workspace-navigation -->", navigation)
            .replace("<!-- workspace-search -->", search)
            .replace(" data-desktop-entry", " data-desktop-entry" if desktop_entry else "")
            .replace("<body ", "<body data-private-entry " if private_entry else "<body ", 1)
            .replace("<!-- workspace-title -->", title)
            .replace("<!-- workspace-class -->", classes)
            .replace(" data-focus-tool", focus_attributes)
            .replace("<!-- workspace-sections -->", sidebar)
            .replace("<!-- agent-section -->", chat)
            .replace("<!-- focused-workspace-heading -->", back)
            .replace(" data-hide-workspace-tools", " hidden" if agent_open else "")
            .replace(" data-hide-rehearsal", " hidden" if focused_tool in {"source", "records"} else "")
            .replace("<!-- public-diagram-section -->", public)
            .replace("<!-- public-run-section -->", live_section if not agent_open and not focused_tool else "")
            .replace("<!-- acceptance-section -->", acceptance_panel)
            .replace("<!-- internal-graph-link -->", '<p><a href="/personal-graph/">个人图谱</a></p>'
                     if graph_app is not None and not agent_open and not focused_tool
                     and not has_creation_choices and benchmark is None else "")
            .replace("<!-- workspace-mode -->", mode)
            .replace("<!-- goal-input -->", goal_input("goal", "解释因果自注意力中每个位置能看到哪些 token。"))
            .replace("<!-- revised-goal-input -->", goal_input("new-goal")), headers=headers)

    for path, filename in [
        ("/design-system.css", "design-system.css"),
        ("/task-workspace.css", "task-workspace.css"), ("/task-workspace.js", "task-workspace.js"),
        ("/workspace-agent.js", "workspace-agent.js"),
    ]:
        app.add_api_route(path, serve(filename), methods=["GET"])
    return app
