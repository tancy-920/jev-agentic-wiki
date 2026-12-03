"""Draw a note graph once for both visual review and PDF export."""

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from itertools import groupby
from pathlib import Path

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from jev_rag.wiki_graph import CONCEPT_LABELS, Graph, GraphError, Node

WIDTH = 660
SCALE = 2
MARGIN = 22
INDENT = 30
FONT_SIZE = 16
LINE_HEIGHT = 25


@dataclass(frozen=True)
class GraphBox:
    node: Node
    left: int
    top: int
    right: int
    bottom: int
    lines: tuple[str, ...]


@lru_cache(maxsize=8)
def _coverage(path):
    with TTFont(path, fontNumber=0, lazy=True) as face:
        return frozenset(face.getBestCmap())


def _wrap(label, font_index, fonts, width):
    lines, line = [], ""
    measured = 0
    for character in " ".join(label.split()):
        advance = fonts[font_index(character)].getlength(character)
        if line and measured + advance > width:
            lines.append(line)
            line, measured = "", 0
        line += character
        measured += advance
    return (*lines, line)


def render(graph: Graph, font_path: Path):
    try:
        paths = [font_path]
        for filename in ("arial.ttf", "seguisym.ttf"):
            fallback = font_path.with_name(filename)
            if fallback.is_file() and fallback != font_path:
                paths.append(fallback)
        fonts = [ImageFont.truetype(str(path), FONT_SIZE * SCALE) for path in paths]
        coverage = [_coverage(path) for path in paths]
    except OSError as error:
        raise GraphError("缺少用于绘制中文图谱的本地字体。") from error

    def font_index(character):
        return next((index for index, supported in enumerate(coverage)
                     if ord(character) in supported), 0)

    children = {}
    for node in graph.nodes:
        children.setdefault(node.parent, []).append(node)
    boxes = []
    y = MARGIN

    def place(parent, depth):
        nonlocal y
        for node in children.get(parent, ()):
            left = MARGIN + INDENT * depth
            right = WIDTH - MARGIN
            lines = _wrap(node.text, font_index, fonts, (right - left - 28) * SCALE)
            height = len(lines) * LINE_HEIGHT + 15
            boxes.append(GraphBox(node, left, y, right, y + height, lines))
            y += height + 12
            place(node.id, depth + 1)

    place(None, 0)
    notes = []
    if graph.links:
        texts = {node.id: node.text for node in graph.nodes}
        heading = "概念关系"
        for link in graph.links:
            relation = f"{texts[link.source]}  → {CONCEPT_LABELS[link.kind]} →  {texts[link.target]}"
            evidence = f"原图依据 · {texts[link.evidence]}"
            lines = _wrap(relation, font_index, fonts, (WIDTH - 2 * MARGIN - 28) * SCALE)
            lines += _wrap(evidence, font_index, fonts, (WIDTH - 2 * MARGIN - 28) * SCALE)
            notes.append((y, heading, lines))
            y += (len(lines) + bool(heading)) * LINE_HEIGHT + 12
            heading = ""
    height = y + MARGIN - 12
    image = Image.new("RGB", (WIDTH * SCALE, height * SCALE), "#ffffff")
    draw = ImageDraw.Draw(image)

    def draw_line(text, x, baseline, fill):
        for face, characters in groupby(text, key=font_index):
            run = "".join(characters)
            font = fonts[face]
            draw.text((x, baseline), run, font=font, anchor="ls", fill=fill)
            x += font.getlength(run)

    by_id = {box.node.id: box for box in boxes}
    for box in boxes:
        if box.node.parent is not None:
            parent = by_id[box.node.parent]
            x = (parent.left + 13) * SCALE
            y = ((box.top + box.bottom) // 2) * SCALE
            draw.line([(x, parent.bottom * SCALE), (x, y), (box.left * SCALE, y)],
                      fill="#539084", width=2 * SCALE)
    for box in boxes:
        title = box.node.relation == "title"
        stroke = "#195f57" if title else "#b9d2cb"
        fill = "#195f57" if title else "#f2f8f6"
        draw.rounded_rectangle(tuple(v * SCALE for v in (box.left, box.top, box.right, box.bottom)),
                               radius=8 * SCALE, fill=fill, outline=stroke, width=SCALE)
        for index, line in enumerate(box.lines):
            x = (box.left + 14) * SCALE
            baseline = (box.top + 8 + index * LINE_HEIGHT) * SCALE + fonts[0].getmetrics()[0]
            draw_line(line, x, baseline, "#ffffff" if title else "#17413b")
    for top, heading, lines in notes:
        baseline = top * SCALE + fonts[0].getmetrics()[0]
        if heading:
            draw.line((MARGIN * SCALE, top * SCALE, (WIDTH - MARGIN) * SCALE, top * SCALE),
                      fill="#b9d2cb", width=SCALE)
        for line in ((heading,) if heading else ()) + lines:
            draw_line(line, (MARGIN + 14) * SCALE, baseline, "#17413b")
            baseline += LINE_HEIGHT * SCALE
    hit_targets = [
        {"node": box.node.id, "x": box.left / WIDTH, "y": box.top / height,
         "width": (box.right - box.left) / WIDTH, "height": (box.bottom - box.top) / height}
        for box in boxes
    ]
    return image, hit_targets


def render_pdf(graph: Graph, font_path: Path) -> bytes:
    image, _ = render(graph, font_path)
    # Pillow embeds an RGB image as JPEG, which limits either side to 65,500 pixels.
    image.thumbnail((65_500, 65_500), Image.Resampling.LANCZOS)
    output = BytesIO()
    resolution = max(144, image.height * 72 / 7200)
    image.save(output, format="PDF", resolution=resolution, quality=95, title="Jev note graph")
    return output.getvalue()
