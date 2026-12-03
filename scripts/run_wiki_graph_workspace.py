"""Run the offline note graph on 127.0.0.1."""
# ruff: noqa: E402

import argparse
import asyncio
import os
import secrets
import sys
import webbrowser
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import uvicorn

from frontend.wiki_graph_pdf import import_pdf
from frontend.wiki_graph_photo import recognize_local
from frontend.wiki_graph_word import import_word
from frontend.wiki_graph_workspace import create_workspace
from jev_rag.wiki_graph import GraphLibrary


class WorkspaceServer(uvicorn.Server):
    def __init__(self, config, url, open_browser, *, label="Jev 笔记图谱"):
        super().__init__(config)
        self.url = url
        self.open_browser = open_browser
        self.label = label

    def run(self, sockets=None):
        if sys.platform == "win32":
            # The Windows proactor can close the listener after an accept error
            # (CPython #93821), leaving in-flight work alive but unreachable.
            with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
                return runner.run(self.serve(sockets=sockets))
        return super().run(sockets=sockets)

    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started:
            print(f"{self.label}已启动。请打开完整链接并保持服务运行。\n{self.url}",
                  flush=True)
            if self.open_browser:
                webbrowser.open(self.url)


def add_graph_options(parser):
    parser.add_argument("--ocr-runtime", type=Path, help="Use already installed local PP-OCR files.")
    parser.add_argument("--ocr-backend", choices=("onnxruntime", "openvino"), default="onnxruntime",
                        help="Select the installed CPU engine for --ocr-runtime.")
    parser.add_argument("--mineru-runtime", type=Path, help="Use a directory containing installed MinerU packages.")
    parser.add_argument("--mineru-models", type=Path, help="Use the already downloaded MinerU ONNX model directory.")
    parser.add_argument("--word-runtime", type=Path, help="Use a directory containing python-docx and lxml.")


def graph_importers(parser, args):
    if args.ocr_backend == "openvino" and args.ocr_runtime is None:
        parser.error("The OpenVINO backend requires --ocr-runtime")
    local_recognizer = None
    if args.ocr_runtime is not None:
        runtime = args.ocr_runtime.resolve()
        if not (runtime / "site-packages/rapidocr").is_dir() or any(
            not (runtime / "models" / f"ch_PP-OCRv5_{kind}_server.onnx").is_file() for kind in ("det", "rec")
        ):
            parser.error("--ocr-runtime needs the local RapidOCR packages and both PP-OCRv5 Server model files")
        if args.ocr_backend == "openvino" and not (runtime / "site-packages/openvino").is_dir():
            parser.error("The OpenVINO backend requires the installed openvino package in the OCR runtime")
        local_recognizer = partial(recognize_local, runtime=runtime, backend=args.ocr_backend)
    pdf_importer = None
    if args.mineru_runtime or args.mineru_models:
        if not args.mineru_runtime or not args.mineru_models:
            parser.error("--mineru-runtime and --mineru-models are used together")
        runtime = args.mineru_runtime.resolve()
        models = args.mineru_models.resolve()
        if not (runtime / "mineru").is_dir() or not (models / "MinerU-4_models_onnx").is_dir():
            parser.error("MinerU requires installed packages and the local MinerU-4_models_onnx directory")
        pdf_importer = partial(import_pdf, runtime=runtime, models=models, local_recognizer=local_recognizer)
    word_importer = None
    word_runtime = args.word_runtime or args.mineru_runtime
    if word_runtime is not None:
        word_runtime = word_runtime.resolve()
        if all((word_runtime / package).is_dir() for package in ("docx", "lxml")):
            word_importer = partial(import_word, runtime=word_runtime)
        elif args.word_runtime is not None:
            parser.error("--word-runtime requires python-docx and lxml")
    return {"local_recognizer": local_recognizer, "pdf_importer": pdf_importer,
            "word_importer": word_importer}


def build_graph_workspace(token, **importers):
    library = GraphLibrary(ROOT / ".local/wiki_graph/library.sqlite3")
    font = Path(os.environ["JEV_GRAPH_FONT"]) if "JEV_GRAPH_FONT" in os.environ else (
        Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Fonts/msyh.ttc")
    return create_workspace(library, {token: "local-personal"}, font, **importers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--open-browser", action="store_true", help="Open the system browser.")
    add_graph_options(parser)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("port must be between 1024 and 65535")
    importers = graph_importers(parser, args)
    token = secrets.token_urlsafe(32)
    app = build_graph_workspace(token, **importers)
    config = uvicorn.Config(app, host="127.0.0.1", port=args.port, access_log=False)
    url = f"http://127.0.0.1:{args.port}/#{token}"
    WorkspaceServer(config, url, args.open_browser).run()


if __name__ == "__main__":
    main()
