"""Open an Agent conversation in the local workbench or Wiki."""

import argparse
import os
import re
import socket
import subprocess
import sys
import webbrowser
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import httpx
import portalocker

ROOT = Path(__file__).resolve().parents[1]
PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
WIKI_PORT = 8502
WIKI_PATH = "jev-wiki"
WIKI_BASE = f"http://127.0.0.1:{WIKI_PORT}/{WIKI_PATH}"
WIKI_NAVIGATION = "JEV_LOCAL_WORKSPACE_NAVIGATION"
LAUNCH = ROOT / ".local/agent_p5/workspace-launch"
SHORTCUT = LAUNCH / "Jev-Task-Workspace.url"
LINK = re.compile(rf"(?:^|=)({re.escape(BASE)}/#[a-zA-Z0-9_-]{{32,64}})\s*$", re.MULTILINE)


def startup_link(path):
    try:
        match = LINK.search(path.read_text(encoding="utf-8"))
        return match[1] if match else None
    except (OSError, UnicodeError):
        return None


def valid_link(path, client):
    try:
        if url := startup_link(path):
            reply = client.get(BASE + "/tasks/access", headers={"Authorization": "Bearer " + url.split("#")[1]})
            if reply.status_code == 200 and reply.json() == {"mode": "MOCK"}:
                return url
    except (ValueError, httpx.RequestError):
        pass
    return None


def service_command():
    args = [sys.executable, "-B", "-X", "utf8", str(ROOT / "scripts/run_task_workspace.py"),
            "--port", str(PORT), "--diagram-pilot", "--with-personal-graph", "--desktop-entry"]
    tools = ROOT / ".local/wiki-graph-structure"
    ocr = tools / "ppocr-runtime"
    if all((ocr / p).exists() for p in (
            "site-packages/rapidocr", "site-packages/openvino", "models/ch_PP-OCRv5_det_server.onnx",
            "models/ch_PP-OCRv5_rec_server.onnx")):
        args.extend(["--ocr-runtime", str(ocr), "--ocr-backend", "openvino"])
    runtime, models = tools / "mineru-review/runtime", tools / "mineru-review/models"
    if (runtime / "mineru").is_dir() and (models / "MinerU-4_models_onnx").is_dir():
        args.extend(["--mineru-runtime", str(runtime), "--mineru-models", str(models)])
    elif all((runtime / package).is_dir() for package in ("docx", "lxml")):
        args.extend(["--word-runtime", str(runtime)])
    return args


def ensure_workspace(client):
    url = valid_link(SHORTCUT, client)
    if url:
        return url
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(("127.0.0.1", PORT)) == 0:
            raise RuntimeError(f"端口 {PORT} 已在使用。请使用正在运行的工作台原启动链接。")

    log = LAUNCH / f"{uuid4().hex[:12]}.log"
    with log.open("wb") as output:
        process = subprocess.Popen(service_command(), cwd=ROOT, stdin=subprocess.DEVNULL,
            stdout=output, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    deadline = monotonic() + 45
    while monotonic() < deadline and process.poll() is None:
        url = valid_link(log, client)
        if url:
            temp = SHORTCUT.with_suffix(".tmp")
            temp.write_text(f"[InternetShortcut]\nURL={url}\n", encoding="ascii")
            temp.replace(SHORTCUT)
            return url
        sleep(.25)
    raise RuntimeError(f"工作台启动失败或超时。运行日志：{log}")


def wiki_ready(client):
    try:
        response = client.get(WIKI_BASE + "/_stcore/health")
        return response.status_code == 200 and response.text.strip() == "ok"
    except httpx.RequestError:
        return False


def ensure_wiki(client):
    url = WIKI_BASE + "/?mode=wiki"
    if wiki_ready(client):
        return url
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(("127.0.0.1", WIKI_PORT)) == 0:
            raise RuntimeError(f"Wiki 端口 {WIKI_PORT} 已在使用。")
    interpreter = ROOT / ".venv/Scripts/python.exe"
    if not interpreter.is_file():
        raise RuntimeError("未找到 Wiki 的本机 Python 环境。")
    log = LAUNCH / f"wiki-{uuid4().hex[:12]}.log"
    with log.open("wb") as output:
        process = subprocess.Popen([
            str(interpreter), "-B", "-X", "utf8", "-m", "streamlit", "run", str(ROOT / "frontend/app.py"),
            "--server.address", "127.0.0.1", "--server.port", str(WIKI_PORT), "--server.baseUrlPath", WIKI_PATH,
            "--server.headless", "true", "--browser.gatherUsageStats", "false",
        ], cwd=ROOT, env=os.environ | {WIKI_NAVIGATION: "1"}, stdin=subprocess.DEVNULL,
            stdout=output, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    deadline = monotonic() + 45
    while monotonic() < deadline and process.poll() is None:
        if wiki_ready(client):
            return url
        sleep(.25)
    if process.poll() is None:
        process.terminate()
    raise RuntimeError(f"Wiki 启动失败或超时。运行日志：{log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true", help="Start or verify the local service only.")
    entry = parser.add_mutually_exclusive_group()
    entry.add_argument("--workbench", action="store_true", help="Open the workbench conversation (default).")
    entry.add_argument("--wiki", action="store_true", help="Open the knowledge Wiki conversation.")
    args = parser.parse_args()
    LAUNCH.mkdir(parents=True, exist_ok=True)
    try:
        with portalocker.Lock(LAUNCH / "launcher.lock", timeout=55), \
                httpx.Client(trust_env=False, follow_redirects=False, timeout=2) as client:
            url = ensure_workspace(client)
            try:
                ensure_wiki(client)
            except (RuntimeError, OSError) as error:
                print(f"{error} 可从 Agent 对话继续。", file=sys.stderr)
            if args.wiki:
                base, code = url.split("#", 1)
                url = f"{base}?view=wiki#{code}"
        if not args.no_browser and not webbrowser.open_new_tab(url):
            raise RuntimeError(f"浏览器没有打开。请双击本机快捷方式：{SHORTCUT}")
    except (RuntimeError, OSError, portalocker.LockException) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
