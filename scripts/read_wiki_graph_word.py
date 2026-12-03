"""Read the body of a Word document locally, in document order."""

import argparse
import base64
import hashlib
import json
import re
import socket
import sys
from io import BytesIO
from zipfile import BadZipFile, ZipFile

MAX_EXPANDED_BYTES = 64 * 1024 * 1024
MAX_ZIP_ENTRIES = 2048
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_IMAGES = 32


class WordInputError(ValueError):
    pass


def deny_network(*_args, **_kwargs):
    raise RuntimeError("Word import does not allow network access.")


def validate_package(data):
    try:
        with ZipFile(BytesIO(data)) as package:
            entries = package.infolist()
            names = {entry.filename for entry in entries}
            if not {"[Content_Types].xml", "word/document.xml"} <= names:
                raise WordInputError("请选择有效的 Word .docx 文件。")
            if len(entries) > MAX_ZIP_ENTRIES or sum(entry.file_size for entry in entries) > MAX_EXPANDED_BYTES:
                raise WordInputError("这份 Word 文档解压后过大。请按章节拆分后再试。")
            if len(entries) != len(names) or any(entry.flag_bits & 1 for entry in entries):
                raise WordInputError("这份 Word 文档已加密或包含重复内容，无法读取。")
    except BadZipFile as error:
        raise WordInputError("无法打开 Word 文件。请选择有效的 .docx 文件。") from error


def outline_level(element, qn):
    outline = element.find(qn("w:outlineLvl"))
    if outline is None:
        return None
    value = outline.get(qn("w:val"), "")
    return int(value) + 1 if value in "012345678" and len(value) == 1 else 0


def paragraph_kind(paragraph, qn):
    properties = paragraph._p.pPr
    if properties is not None and (level := outline_level(properties, qn)) is not None:
        return ("heading", level) if level else ("text", 0)
    style = paragraph.style
    seen = set()
    while style is not None and style.style_id not in seen:
        seen.add(style.style_id)
        if style.style_id == "Title" or style.name in {"Title", "标题"}:
            return "title", 1
        if match := re.fullmatch(r"Heading([1-9])", style.style_id):
            return "heading", int(match[1])
        properties = style.element.find(qn("w:pPr"))
        if properties is not None and (level := outline_level(properties, qn)) is not None:
            return ("heading", level) if level else ("text", 0)
        style = style.base_style
    return "text", 0


class WordObjects:
    def __init__(self, document, qn):
        self.relationships = document.part.rels
        self.tags = {name: qn(name) for name in (
            "m:oMath", "w:drawing", "w:pict", "w:p", "w:r", "w:hyperlink", "m:oMathPara",
            "w:t", "w:tab", "w:br", "w:cr", "w:noBreakHyphen", "a:blip", "r:embed", "r:id", "wp:docPr",
        )}
        self.blobs = {}
        self.image_bytes = 0

    def image(self, element, images):
        from docx.opc.constants import RELATIONSHIP_TYPE as RT
        from PIL import Image

        old_blip = "{urn:schemas-microsoft-com:vml}imagedata"
        attached = next(element.iter(self.tags["a:blip"], old_blip), None)
        if attached is None:
            return None
        link = attached.get(self.tags["r:embed"]) or attached.get(self.tags["r:id"])
        relationship = self.relationships.get(link)
        if relationship is None or relationship.is_external or relationship.reltype != RT.IMAGE:
            return None
        data = relationship.target_part.blob
        signature = hashlib.sha256(data).hexdigest()
        filename = next((signature + suffix for suffix in (".png", ".jpg")
                         if signature + suffix in self.blobs), None)
        if filename is None:
            if len(self.blobs) >= MAX_IMAGES or self.image_bytes + len(data) > MAX_IMAGE_BYTES:
                return None
            try:
                with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as picture:
                    if picture.width * picture.height > MAX_IMAGE_PIXELS or getattr(picture, "n_frames", 1) != 1:
                        return None
                    extension = ".png" if picture.format == "PNG" else ".jpg"
                    picture.verify()
            except (OSError, ValueError, Image.DecompressionBombError):
                return None
            filename = signature + extension
            self.blobs[filename] = data
            self.image_bytes += len(data)
        properties = next(element.iter(self.tags["wp:docPr"]), None)
        alt = (properties.get("descr") or properties.get("title") or "") if properties is not None else ""
        images.append({"filename": filename, "alt": " ".join(alt.split())[:300]})
        return f"〔图片 {len(images)}〕"

    @staticmethod
    def latex(element):
        try:
            from docvortex.analyzers.native.office.equation.omml import oMath2Latex

            return str(oMath2Latex(element)).strip()
        except (ImportError, AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError):
            return ""

    def paragraph(self, paragraph, images):
        tags = self.tags
        object_tags = (tags["m:oMath"], tags["w:drawing"], tags["w:pict"])
        if next(paragraph._p.iter(*object_tags), None) is None:
            return paragraph.text, "text", False, False
        pieces = []
        lost = False
        containers = {tags[name] for name in ("w:p", "w:r", "w:hyperlink", "m:oMathPara")}
        whitespace = {tags["w:tab"]: "\t", tags["w:br"]: "\n", tags["w:cr"]: "\n",
                      tags["w:noBreakHyphen"]: "-"}

        def walk(node):
            nonlocal lost
            tag = node.tag
            if tag in containers:
                for child in node:
                    walk(child)
            elif tag == tags["w:t"]:
                pieces.append(("text", node.text or ""))
            elif tag in whitespace:
                pieces.append(("text", whitespace[tag]))
            elif tag == tags["m:oMath"]:
                value = self.latex(node)
                lost |= not value
                pieces.append(("equation", value) if value else ("text", "〔公式请对照原文〕"))
            elif tag in {tags["w:drawing"], tags["w:pict"]}:
                value = self.image(node, images) if len(images) < MAX_IMAGES else None
                lost |= value is None
                pieces.append(("image", value) if value else ("text", "〔图片请对照原文〕"))
            elif next(node.iter(*object_tags), None) is not None:
                lost = True

        walk(paragraph._p)
        significant = [(kind, value) for kind, value in pieces if value.strip()]
        math = any(kind == "equation" for kind, _ in pieces)
        if len(significant) == 1 and significant[0][0] in {"equation", "image"}:
            kind, text = significant[0]
            return text, kind, lost, math
        text = "".join(f"\\({value}\\)" if kind == "equation" else value for kind, value in pieces)
        return text, "text", lost, math


def read_table(table, objects, images):
    rows = []
    seen = set()
    omitted = math = False
    for row in table.rows:
        values = [""] * row.grid_cols_before
        for cell in row.cells:
            if cell._tc in seen:
                values.append("")
                continue
            seen.add(cell._tc)
            omitted |= bool(cell.tables)
            paragraphs = []
            for paragraph in cell.paragraphs:
                text, kind, lost, formula = objects.paragraph(paragraph, images)
                if kind == "equation":
                    text = f"\\({text}\\)"
                paragraphs.append(text)
                omitted |= lost
                math |= formula
            values.append(" ".join(" ".join(paragraphs).split()))
        values.extend([""] * row.grid_cols_after)
        rows.append("\t".join(values))
    return "\n".join(rows), omitted, math


def read_word(data, limit, content_limit):
    from docx import Document
    from docx.opc.exceptions import PackageNotFoundError
    from docx.oxml.ns import qn
    from docx.text.paragraph import Paragraph
    from lxml.etree import XMLSyntaxError

    validate_package(data)
    try:
        document = Document(BytesIO(data))
    except (KeyError, PackageNotFoundError, XMLSyntaxError, ValueError) as error:
        raise WordInputError("无法读取正文。请选择未加密的 .docx 文件。") from error
    objects = WordObjects(document, qn)
    unsupported = tuple(map(qn, ("w:object", "w:sym", "w:sdt",
                                 "w:ins", "w:del", "w:moveTo", "w:moveFrom", "w:altChunk")))
    partial = next(document.element.body.iter(*unsupported), None) is not None
    blocks = []
    paragraph_count = table_count = 0
    for block, item in enumerate(document.iter_inner_content(), 1):
        images = []
        omitted = next(item._element.iter(*unsupported), None) is not None
        if isinstance(item, Paragraph):
            paragraph_count += 1
            kind, level = paragraph_kind(item, qn)
            ordinal = paragraph_count
            text, object_kind, lost, math = objects.paragraph(item, images)
            if kind == "text":
                kind = object_kind
            omitted |= lost
            if not text.strip():
                if not omitted:
                    continue
                text = "此段有内容需要对照原 Word 文件。"
        else:
            table_count += 1
            kind, level, ordinal = "table", 0, table_count
            text, lost, math = read_table(item, objects, images)
            omitted |= lost
        partial |= omitted
        if len(text) > content_limit:
            raise WordInputError("有段落或表格过长。请拆分该段落或表格再导入。")
        blocks.append({"block": block, "ordinal": ordinal, "kind": kind, "level": level,
                       "text": text, "omitted": omitted, "math": math, "images": images})
        if len(blocks) > limit:
            raise WordInputError(f"正文超过 {limit} 个段落或表格。请按章节拆分后再导入。")
    if not blocks:
        raise WordInputError("这份文档没有可导入的正文段落或表格。")
    return {"blocks": blocks, "partial": partial,
            "assets": {name: base64.b64encode(data).decode("ascii") for name, data in objects.blobs.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--content-limit", type=int, required=True)
    args = parser.parse_args()
    socket.socket.connect = socket.socket.connect_ex = socket.getaddrinfo = deny_network
    try:
        result = read_word(sys.stdin.buffer.read(), args.limit, args.content_limit)
    except WordInputError as error:
        result = {"error": str(error)}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
