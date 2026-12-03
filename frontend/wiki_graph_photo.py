"""Bounded, local image decoding and Windows OCR for a single note photo."""

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from threading import Lock

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps, UnidentifiedImageError

from jev_rag.wiki_graph import MAX_NODES, Graph, GraphError, NoteLine, Region, draft_graph

PHOTO_LIMIT = 12 * 1024 * 1024
PIXEL_LIMIT = 32_000_000
OCR_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/recognize_wiki_graph_photo.ps1"
LOCAL_OCR_SCRIPT = OCR_SCRIPT.with_name("recognize_wiki_graph_local.py")
LOCAL_OCR_LOCK = Lock()
PAGE_NUMBER = re.compile(r"[0-9０-９零〇一二三四五六七八九十]{1,4}")
OCR_REVIEW_SCORE = .90


def import_photo(data, *, manual=False, local_recognizer=None):
    if not data or len(data) > PHOTO_LIMIT:
        raise GraphError("请上传不超过 12 MB 的 PNG 或 JPEG 照片。")
    try:
        with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as original:
            if getattr(original, "n_frames", 1) != 1:
                raise GraphError("这份文件包含多张图像。请把要导入的一页另存为普通 JPG 或 PNG 后上传。")
            if original.width * original.height > PIXEL_LIMIT:
                raise GraphError("照片超过 3200 万像素，请缩小后再上传。")
            image = ImageOps.exif_transpose(original).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise GraphError("无法读取照片，请选用有效的 PNG 或 JPEG。") from error
    source_sha256 = hashlib.sha256(data).hexdigest()
    if manual:
        return Graph(source_sha256=source_sha256, source_origin="manual_photo",
                     incomplete_ocr=True, nodes=())
    image.thumbnail((2500, 2500))
    output = BytesIO()
    image.save(output, "PNG")
    records = (local_recognizer or recognize)(output.getvalue())
    origin = "local_ocr" if local_recognizer is not None else "windows_ocr"
    lines = []
    low_score = set()
    for record in records:
        left, top, right, bottom = record["box"]
        region = Region(left=max(left, 0) / image.width, top=max(top, 0) / image.height,
                        right=min(right, image.width) / image.width,
                        bottom=min(bottom, image.height) / image.height)
        text = record["text"].strip()
        if text:
            line = NoteLine(text=text, region=region)
            lines.append(line)
            score = record.get("score")
            if type(score) in (float, int) and score < OCR_REVIEW_SCORE:
                low_score.add(line)
    lines = _without_blank_notebook_fields(lines)
    if not lines:
        return Graph(source_sha256=source_sha256, source_origin=origin, incomplete_ocr=True, nodes=())
    if len(lines) > MAX_NODES:
        raise GraphError(f"这张照片识别到 {len(lines)} 行，超过 {MAX_NODES} 行。"
                         "请分成几张上传，或选择直接补录。")
    draft = draft_graph(lines, source_sha256, source_origin=origin,
                        incomplete_ocr=not _ink_coverage_ok(image, lines))
    if low_score:
        draft = draft.model_copy(update={"nodes": tuple(
            node.model_copy(update={"needs_review": True}) if node.source in low_score else node
            for node in draft.nodes
        )})
    return draft


def _without_blank_notebook_fields(lines):
    # Require both aligned blank labels before treating page furniture as such.
    fields = {
        line.text.casefold().removesuffix("."): line
        for line in lines
        if line.region.left >= .70 and line.region.top <= .15
        and line.region.right - line.region.left <= .15 and line.region.height <= .035
    }
    number, date = fields.get("no"), fields.get("date")
    if (
        number is None or date is None
        or not 0 < date.region.top - number.region.top <= .06
        or abs(date.region.left - number.region.left) > .035
    ):
        return lines
    body = [line for line in lines if line not in (number, date)]
    if not body:
        return body
    last = max(body, key=lambda line: line.region.top)
    if (
        PAGE_NUMBER.fullmatch(last.text)
        and last.region.top >= .93 and .40 <= last.region.left < last.region.right <= .60
        and last.region.top - max(
            (line.region.bottom for line in body if line is not last), default=0
        ) >= .025
    ):
        body.remove(last)
    return body


def _ink_coverage_ok(image, lines):
    # A coarse warning for visible marks outside OCR regions.
    # It cannot validate the recognized text, handwriting, or formulas.
    gray = ImageOps.grayscale(image)
    gray.thumbnail((800, 800))
    background_fraction = sum(gray.histogram()[235:]) / (gray.width * gray.height)
    if background_fraction < 0.65:
        # Compare to nearby paper brightness when the photo has uneven lighting.
        contrast = ImageChops.subtract(gray.filter(ImageFilter.GaussianBlur(8)), gray)
        ink = contrast.point(lambda value: 255 if value >= 18 else 0)
    else:
        ink = gray.point(lambda value: 255 if value < 205 else 0)
    covered = Image.new("L", gray.size)
    draw = ImageDraw.Draw(covered)
    for line in lines:
        box = line.region
        draw.rectangle((round(box.left * gray.width), round(box.top * gray.height),
                        round(box.right * gray.width), round(box.bottom * gray.height)), fill=255)
    total = ink.histogram()[255]
    located = ImageChops.multiply(ink, covered).histogram()[255]
    return total < 150 or located / total >= .5


def recognize(png):
    if os.name != "nt":
        raise GraphError("此试点需要支持简体中文 OCR 的 Windows。")
    system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    powershell = system_root / "System32/WindowsPowerShell/v1.0/powershell.exe"
    try:
        run = subprocess.run(
            [str(powershell), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "RemoteSigned",
             "-File", str(OCR_SCRIPT)],
            input=base64.b64encode(png), capture_output=True, check=True, timeout=35,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return json.loads(run.stdout)["lines"]
    except subprocess.TimeoutExpired as error:
        raise GraphError("本地文字识别超时，请裁切到笔记区域后重试。") from error
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as error:
        raise GraphError("无法启动本地识别，请检查 Windows 简体中文 OCR 和脚本权限。") from error


def recognize_local(png, *, runtime: Path, backend: str = "onnxruntime"):
    if not LOCAL_OCR_LOCK.acquire(blocking=False):
        raise GraphError("本机正在识别另一张照片。请等它完成后再试。")
    try:
        run = subprocess.run(
            [sys.executable, str(LOCAL_OCR_SCRIPT), str(runtime), backend], input=png,
            capture_output=True, check=True, timeout=100,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return json.loads(run.stdout)["lines"]
    except subprocess.TimeoutExpired as error:
        raise GraphError("本机识别超时。请裁切后重试，或选择直接补录。") from error
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as error:
        raise GraphError("无法运行本机识别。请检查识别工具，或选择直接补录。") from error
    finally:
        LOCAL_OCR_LOCK.release()
