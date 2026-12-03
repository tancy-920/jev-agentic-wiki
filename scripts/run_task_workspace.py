"""Start the opt-in MOCK workspace on 127.0.0.1. Ctrl+C closes the worker."""
# ruff: noqa: E402

import argparse
import json
import os
import re
import secrets
import socket
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import uvicorn

from frontend.task_service import MockTaskService
from frontend.task_workspace import create_workspace
from frontend.task_workspace_fixture import fixture_runtime
from frontend.workspace_agent import WorkspaceAgent
from jev_rag.agent.contracts import ProviderError
from jev_rag.config import load_config
from jev_rag.knowledge import KnowledgeStore
from jev_rag.llm_wiki import ArticleStore
from jev_rag.task_agent.artifacts import ArtifactStore
from jev_rag.task_agent.contracts import TaskLimits
from jev_rag.task_agent.repository import TaskRepository, fingerprint
from scripts.run_wiki_graph_workspace import (
    WorkspaceServer,
    add_graph_options,
    build_graph_workspace,
    graph_importers,
)
from scripts.task_diagram_preview import WORKSPACE_CASES, examples


def build_service(output, token):
    sources = KnowledgeStore(ROOT / "data/processed/transformer_wiki_v13")
    articles = ArticleStore(ROOT / "knowledge/llm_wiki", source_store=sources)
    source_version, article_version = sources.binding(), articles.binding()

    def binding():
        try:
            sources.verify_sources()
            if sources.binding() != source_version or articles.binding() != article_version:
                raise ValueError("catalog_changed")
        except (OSError, ValueError) as error:
            raise ProviderError("task_source_binding_changed") from error
        return fingerprint({"articles": article_version, "sources": source_version})

    repository = TaskRepository(output / "tasks.sqlite3")
    artifacts = ArtifactStore(output / "artifacts", repository)
    runtime = fixture_runtime(config=load_config(ROOT / "configs/transformer.yaml").llm,
                              sources=sources, artifacts=artifacts, spec=examples(sources)[2],
                              binding=binding, checkpoint_path=output / "checkpoints.sqlite3")
    return MockTaskService(repository=repository, runtime_factory=runtime, source_binding=binding,
                           tokens={token: "MOCK-workspace"}, limits=TaskLimits(model_calls=12),
                           artifacts=artifacts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open-browser", action="store_true", help="Open the startup link in the system browser.")
    parser.add_argument("--with-personal-graph", action="store_true", help="Add 个人图谱 to the Agent menu.")
    parser.add_argument("--diagram-pilot", action="store_true", help="Run the source-to-SVG workflow with offline model fixtures.")
    parser.add_argument("--desktop-entry", action="store_true", help="Reuse the local Windows launcher credential.")
    parser.add_argument("--private-entry", action="store_true", help="Use the owner-only HTTPS proxy.")
    registration = parser.add_mutually_exclusive_group()
    registration.add_argument("--attach-acceptance", nargs=2, metavar=("BUNDLE_ID", "RECEIPT_ID"),
                        help="Select a finished public benchmark receipt for read-only browser review, then exit.")
    registration.add_argument("--append-acceptance", nargs=2, metavar=("BUNDLE_ID", "RECEIPT_ID"),
                              help="Add a public benchmark receipt to the diagram history, then exit.")
    registration.add_argument("--authorize-public-plan", nargs=2, metavar=("BUNDLE_ID", "AUTHORIZATION_ID"),
                              help="Link one already authorized plan to the ordinary workbench, then exit.")
    parser.add_argument("--prepare-browser-benchmark", action="store_true")
    parser.add_argument("--browser-benchmark-case", choices=WORKSPACE_CASES)
    parser.add_argument("--benchmark-bundle")
    parser.add_argument("--agent-model-bundle", help="Run exact approved model-first dialogue cases.")
    parser.add_argument("--agent-model-case", nargs=2, action="append", metavar=("MODULE", "PUBLIC_PROMPT"),
                        help="Freeze an offline model-first plan. Repeat up to four times.")
    parser.add_argument("--agent-grounded-answer", action="store_true",
                        help="Include verified public originals and answer review in an offline model plan.")
    parser.add_argument("--benchmark-live", action="store_true")
    parser.add_argument("--confirm-live", action="store_true")
    parser.add_argument("--authorization-id")
    add_graph_options(parser)
    args = parser.parse_args()
    if args.agent_grounded_answer and not args.agent_model_case:
        parser.error("--agent-grounded-answer requires --agent-model-case")
    if args.agent_model_case:
        if (args.agent_model_bundle or args.benchmark_bundle or args.benchmark_live or args.confirm_live
                or args.authorization_id or args.private_entry or args.authorize_public_plan
                or args.prepare_browser_benchmark or args.browser_benchmark_case
                or args.attach_acceptance or args.append_acceptance):
            parser.error("--agent-model-case only prepares an offline plan")
        from scripts.workspace_model_benchmark import prepare

        print(json.dumps(prepare(ROOT, args.agent_model_case, graph_available=args.with_personal_graph,
                                 grounded=args.agent_grounded_answer),
                         ensure_ascii=False))
        return
    if args.authorize_public_plan:
        if not (args.benchmark_live and args.confirm_live) or (args.benchmark_bundle or args.authorization_id
                or args.prepare_browser_benchmark or args.browser_benchmark_case or args.agent_model_bundle):
            parser.error("--authorize-public-plan requires --benchmark-live and --confirm-live by itself")
        from scripts.task_workspace_public_runs import enable_public_workspace_run

        enable_public_workspace_run(ROOT, *args.authorize_public_plan)
        print("已将授权计划接入普通工作台。等待网页确认，模型调用 0 次。")
        return
    if args.agent_model_bundle:
        if (not (args.diagram_pilot and args.benchmark_live and args.confirm_live and args.authorization_id)
                or args.benchmark_bundle or args.private_entry or args.prepare_browser_benchmark
                or args.browser_benchmark_case or args.attach_acceptance or args.append_acceptance):
            parser.error("A model-first benchmark requires --diagram-pilot --benchmark-live --confirm-live --authorization-id")
    elif args.benchmark_live or args.confirm_live or args.authorization_id:
        if not (args.benchmark_bundle and args.benchmark_live and args.confirm_live and args.authorization_id):
            parser.error("A live browser bench requires --benchmark-bundle, --benchmark-live, --confirm-live and --authorization-id")
    registered = args.attach_acceptance or args.append_acceptance
    if args.prepare_browser_benchmark and (args.benchmark_bundle or registered):
        parser.error("Prepare a browser benchmark in a separate command")
    if args.browser_benchmark_case and not args.prepare_browser_benchmark:
        parser.error("--browser-benchmark-case requires --prepare-browser-benchmark")
    if args.prepare_browser_benchmark:
        from scripts.task_workspace_benchmark import prepare_workspace_trial

        print(json.dumps(prepare_workspace_trial(ROOT, args.browser_benchmark_case or "mask-matrix"), ensure_ascii=False))
        return
    if args.benchmark_bundle and (not args.diagram_pilot or registered):
        parser.error("A browser benchmark requires --diagram-pilot and uses its own receipt")
    if registered:
        from scripts.task_workspace_acceptance import select_run

        result = select_run(ROOT, *registered, append=args.append_acceptance is not None)
        print(f"已登记图解实测记录 {result['receipt_id']}（{result['status']}）。")
        return
    if not 1024 <= args.port <= 65535:
        parser.error("port must be between 1024 and 65535")
    if not args.with_personal_graph and (
        args.ocr_runtime or args.ocr_backend != "onnxruntime" or args.mineru_runtime or args.mineru_models
        or args.word_runtime
    ):
        parser.error("Graph import options require --with-personal-graph")
    from scripts.open_task_workspace import PORT, SHORTCUT, WIKI_BASE, startup_link

    if args.desktop_entry and (args.port != PORT or args.benchmark_bundle or not args.diagram_pilot):
        parser.error("--desktop-entry is reserved for the ordinary workbench launcher")
    proxy_token = os.environ.get("JEV_PROXY_TOKEN", "") if args.private_entry else ""
    if args.private_entry and (args.desktop_entry or args.benchmark_bundle or args.open_browser
            or not args.diagram_pilot or not args.with_personal_graph
            or not re.fullmatch(r"[a-zA-Z0-9_-]{43,128}", proxy_token)):
        parser.error("--private-entry requires the proxy token and the standard three-module workspace")
    importers = graph_importers(parser, args) if args.with_personal_graph else None
    desktop_link = startup_link(SHORTCUT) if args.desktop_entry else None
    token = proxy_token or (desktop_link.split("#", 1)[1] if desktop_link else secrets.token_urlsafe(32))
    acceptance = None
    history = None
    benchmark = None
    public_runs = None
    public_preview = public_prepare = None
    if args.benchmark_bundle:
        from scripts.task_workspace_benchmark import WorkspaceBenchmark

        benchmark = WorkspaceBenchmark(ROOT, args.benchmark_bundle, authorization_id=args.authorization_id)
    if args.diagram_pilot:
        from scripts.task_workspace_acceptance import (
            diagram_history,
            reviewed_comparison,
            selected_run,
        )
        from scripts.task_workspace_benchmark import (
            prepare_open_workspace_trial,
            public_diagram_preview,
        )
        from scripts.task_workspace_diagram_pilot import diagram_pilot_service

        output = ROOT / ".local/agent_p5" / ("workspace" if benchmark is None else "browser-benchmark-workspace")
        service = diagram_pilot_service(ROOT, output, token)
        acceptance = partial(selected_run, ROOT)
        history = partial(diagram_history, ROOT)
        if benchmark is None:
            from scripts.task_workspace_public_runs import PublicWorkspaceRuns

            public_preview = partial(public_diagram_preview, ROOT)
            public_prepare = partial(prepare_open_workspace_trial, ROOT)
            public_runs = PublicWorkspaceRuns(ROOT, direct=not args.private_entry)
        elif benchmark.open_comparison:
            public_preview = benchmark.preview
    else:
        service = build_service(ROOT / ".local/agent_p4/workspace", token)
    with ExitStack() as stack:
        stack.callback(service.close)
        if public_runs is not None:
            stack.callback(public_runs.close)
        if benchmark is not None:
            stack.callback(benchmark.close)
        model_planner = None
        public_model = None
        listener = None
        if args.agent_model_bundle:
            from scripts.workspace_model_benchmark import open_live

            listener = stack.enter_context(socket.socket())
            listener.bind(("127.0.0.1", args.port))
            model_planner = stack.enter_context(open_live(ROOT, args.agent_model_bundle, args.authorization_id,
                                                          graph_available=importers is not None))
        elif args.desktop_entry:
            from scripts.workspace_model_product import RELEASE, PublicWorkspaceModel

            if (ROOT / RELEASE).exists():
                try:
                    public_model = PublicWorkspaceModel(ROOT)
                except (OSError, ValueError):
                    print("公开问答待启用，仍可使用本机工具。", flush=True)
        wiki_url = ("/jev-wiki/?mode=wiki" if args.private_entry else f"{WIKI_BASE}/?mode=wiki"
                    ) if public_prepare is not None else None
        graph_app = (build_graph_workspace(token, wiki_url="/?view=wiki" if wiki_url else None,
                                          private_entry=args.private_entry,
                                          photo_ocr=not args.private_entry or importers["local_recognizer"] is not None,
                                          **importers) if importers is not None else None)
        agent = (WorkspaceAgent(ROOT, public_preview, history, graph_available=graph_app is not None,
                                reviewed_comparison=partial(reviewed_comparison, ROOT),
                                flow_preview=partial(public_preview, kind="flow"))
                 if public_prepare else None)
        config = uvicorn.Config(create_workspace(service, graph_app=graph_app, acceptance=acceptance,
                                                benchmark=benchmark, diagram_history=history,
                                                public_preview=public_preview, public_prepare=public_prepare,
                                                public_runs=public_runs,
                                                wiki_url=wiki_url, agent=agent, model_planner=model_planner,
                                                public_model=public_model,
                                                desktop_entry=args.desktop_entry,
                                                private_entry=args.private_entry),
                                host="127.0.0.1", port=args.port, access_log=False, proxy_headers=not args.private_entry)
        if args.private_entry:
            uvicorn.Server(config).run()
            return
        url = f"http://127.0.0.1:{args.port}/#{token}"
        label = "Jev 双入口模型规划验收" if model_planner is not None else "Jev 任务工作台（MOCK）" if benchmark is None else (
            "Jev 单题图解验收（MOCK）" if benchmark.mock else "Jev 单题图解验收（真实）")
        WorkspaceServer(config, url, args.open_browser, label=label).run(sockets=[listener] if listener else None)


if __name__ == "__main__":
    main()
