"""Turn Word paragraphs and tables into source-linked note nodes."""

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path, PureWindowsPath
from threading import Lock

from frontend.wiki_graph_pdf import concise
from jev_rag.wiki_graph import (
    MAX_DEPTH,
    MAX_DOCUMENT_CONTENT,
    MAX_NODES,
    Graph,
    GraphError,
    Node,
    WordLine,
)

WORD_LIMIT = 20 * 1024 * 1024
WORD_READER = Path(__file__).resolve().parents[1] / "scripts/read_wiki_graph_word.py"
WORD_LOCK = Lock()
INLINE_FORMULA = re.compile(r"\\\([^\n]*?\\\)")


def build_word_graph(result, source_sha256, name):
    blocks = result["blocks"]
    title = next((block for block in blocks if block["kind"] == "title"), None)
    fallback = concise(PureWindowsPath(name).stem) or "Word 笔记"
    root = Node(id=1, text=fallback, relation="title")
    nodes = [root]
    headings = [(0, root.id)]
    for block in blocks:
        kind = "heading" if block["kind"] == "title" else block["kind"]
        source = WordLine(kind=kind, text=block["text"], block=block["block"], ordinal=block["ordinal"],
                          images=block.get("images", ()))
        label = concise(INLINE_FORMULA.sub("〔公式〕", source.text))
        if kind == "table":
            label = f"表格 {source.ordinal}"
        elif kind == "equation":
            label = f"公式（第 {source.ordinal} 段）"
        elif kind == "image":
            alt = source.images[0].alt if source.images else ""
            label = alt or f"图片（第 {source.ordinal} 段）"
        needs_review = block["omitted"] or block.get("math", False) or kind in {"heading", "table"}
        if block is title:
            nodes[0] = Node(id=1, text=label, relation="title", source=source,
                            needs_review=block["omitted"] or block.get("math", False))
            continue
        identifier = len(nodes) + 1
        if kind == "heading":
            level = min(block["level"], MAX_DEPTH - 2)
            while headings[-1][0] >= level:
                headings.pop()
        parent = headings[-1][1]
        if kind == "heading":
            headings.append((level, identifier))
        nodes.append(Node(id=identifier, text=label, source=source, parent=parent, relation="source",
                          needs_review=needs_review))
    if len(nodes) > MAX_NODES:
        raise GraphError(f"加上标题后超过 {MAX_NODES} 个节点。请按章节拆分后再导入。")
    return Graph(source_sha256=source_sha256, source_origin="word", word_partial=result["partial"], nodes=tuple(nodes))


def import_word(data, *, name, runtime):
    if len(data) > WORD_LIMIT or not name.casefold().endswith(".docx"):
        raise GraphError("请选择不超过 20 MB 的 Word .docx 文件。")
    if not WORD_LOCK.acquire(blocking=False):
        raise GraphError("本机正在读取另一份 Word 文档，请稍后再试。")
    try:
        output = subprocess.run(
            [sys.executable, str(WORD_READER), f"--limit={MAX_NODES}", f"--content-limit={MAX_DOCUMENT_CONTENT}"],
            input=data, env={**os.environ, "PYTHONPATH": str(runtime), "PYTHONUTF8": "1"},
            capture_output=True, check=True, timeout=25,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        result = json.loads(output.stdout)
        if result.get("error"):
            raise GraphError(result["error"])
        images = {filename: base64.b64decode(content, validate=True)
                  for filename, content in result.get("assets", {}).items()}
        if any(hashlib.sha256(blob).hexdigest() != filename.partition(".")[0]
               for filename, blob in images.items()):
            raise GraphError("Word 图片校验失败，请重新导入。")
        return build_word_graph(result, hashlib.sha256(data).hexdigest(), name), images
    except subprocess.TimeoutExpired as error:
        raise GraphError("Word 读取超时，请按章节拆分后再试。") from error
    except GraphError:
        raise
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as error:
        raise GraphError("无法读取 Word 文档，请检查文件是否损坏或已加密。") from error
    finally:
        WORD_LOCK.release()
