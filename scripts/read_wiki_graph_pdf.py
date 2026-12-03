"""Read selected PDF pages with preinstalled local MinerU models."""

import argparse
import json
import logging
import os
import re
import socket
from contextlib import closing
from html import unescape
from pathlib import Path

HEADINGS = {"doc_title", "paragraph_title"}
PROSE = {"text", "list", "code", "quote"}
DATE_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


class PdfInputError(ValueError):
    pass


def deny_network(*_args, **_kwargs):
    raise RuntimeError("PDF parsing does not allow network access.")


def selected_pages(raw, count, limit):
    match = re.fullmatch(r"([1-9][0-9]{0,3})(?:\s*-\s*([1-9][0-9]{0,3}))?", raw) if raw else None
    if raw and match is None:
        raise PdfInputError("请输入页码或连续范围，例如 4 或 3-6。")
    first, last = (int(match[1]), int(match[2] or match[1])) if match else (1, count)
    if not 1 <= first <= last <= count:
        raise PdfInputError(f"页码须在 1 到 {count} 之间。")
    if last - first + 1 > limit:
        raise PdfInputError(f"这份 PDF 共 {count} 页。请填写页码范围，每次最多导入 {limit} 页。")
    return list(range(first, last + 1))


def formula_pages(raw, pages):
    values = [part.strip() for part in raw.replace("，", ",").split(",")] if raw else []
    if any(not re.fullmatch(r"[1-9][0-9]{0,3}", value) for value in values):
        raise PdfInputError("公式页请输入页码，多个页码用逗号隔开，例如 4,6。")
    requested = {int(value) for value in values}
    if not requested.issubset(pages):
        raise PdfInputError("公式页须在本次导入的范围内。")
    return requested


def render_pages(path, output, page_range, formula_range, limit):
    from pypdfium2 import PdfDocument, PdfiumError

    try:
        document = PdfDocument(path)
    except PdfiumError as error:
        raise PdfInputError("无法打开此 PDF。请检查文件是否损坏或已加密。") from error
    with closing(document):
        pages = selected_pages(page_range, len(document), limit)
        formulas = formula_pages(formula_range, pages)
        scans = set()
        for page in pages:
            with closing(document.get_page(page - 1)) as source, closing(source.get_textpage()) as text:
                # A footer or page number alone should not bypass photo recognition.
                if sum(char.isalnum() for char in text.get_text_bounded()) < 24:
                    scans.add(page)
        if len(scans) > 2:
            raise PdfInputError("本次包含超过两页扫描内容。请缩小导入范围后重试。")
        for page in pages:
            with closing(document.get_page(page - 1)) as source:
                width, height = source.get_size()
                if not 1 <= min(width, height) <= max(width, height) <= 14_400:
                    raise PdfInputError("这份 PDF 的页面尺寸超出支持范围。")
                with closing(source.render(scale=min(3, 2050 / max(width, height)))) as bitmap:
                    bitmap.to_pil().convert("RGB").save(output / f"page-{page}.png")
    return pages, formulas, scans


def read_page_blocks(parse, path, tier, pages):
    if not pages:
        return {}
    page_range = ",".join(map(str, sorted(pages)))
    middle = parse(path, tier=tier, ocr_mode="txt", page_range=page_range).to_dict()
    if (middle.get("schema") != "docvortex.middle" or middle.get("schema_version") != "2.0"
            or {page["page_idx"] + 1 for page in middle["pages"]} != pages):
        raise RuntimeError("Unexpected MinerU PDF result or page mapping")
    return {page["page_idx"] + 1: page["blocks"] for page in middle["pages"]}


def plain_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(plain_text(child.get("content")) for child in content)
    return ""


def collapsed_table(blocks):
    # A full-page, uncaptioned table with no other body is sometimes a page
    # layout mistaken for a data table. A continued or captioned table has
    # independent evidence for keeping the table interpretation.
    body = [block for block in blocks if block.get("type") in PROSE | {"table", "paragraph_title"}
            and (block.get("type") == "table" or plain_text(block.get("content")).strip())]
    if len(body) != 1 or body[0].get("type") != "table":
        return None
    table = body[0]
    box = table.get("bbox")
    if not box or table.get("continues_prev") or table.get("continues_next"):
        return None
    left, top, right, bottom = box
    if right - left < .60 or (right - left) * (bottom - top) < .55:
        return None
    if any(child.get("type") == "table_caption" for child in table.get("content") or ()):
        return None
    return table


def restored_sections(blocks, table):
    sections = set()
    heading = None
    letters = 0
    for block in blocks:
        kind = block.get("type")
        if kind not in HEADINGS | PROSE:
            continue
        text = plain_text(block.get("content")).strip()
        size = sum(char.isalnum() for char in text)
        letters += size
        if kind in HEADINGS:
            heading = " ".join(text.split()) if size >= 2 else None
        elif heading and size >= 8:
            sections.add(heading)
    original = plain_text(table.get("content"))
    original = unescape(re.sub(r"<[^>]*>", "", original))
    original_letters = sum(char.isalnum() for char in original)
    return len(sections) >= 3 and letters >= max(120, .8 * original_letters)


def nest_dated_entries(blocks):
    # A short title aligned with the section and a separate date range on
    # the same row are stronger evidence of an entry than the parser's type.
    organized = []
    section = None
    for i, block in enumerate(blocks):
        kind, box = block.get("type"), block.get("bbox")
        following = blocks[i + 1] if i + 1 < len(blocks) else {}
        date_box = following.get("bbox")
        if section and box and date_box and kind in {"paragraph_title", "text"} and following.get("type") == "text":
            date = plain_text(following.get("content")).strip()
            label = plain_text(block.get("content")).strip()
            starts_under_section = abs(box[0] - section["bbox"][0]) <= .035 and box[1] > section["bbox"][1]
            shares_row = date_box[0] - box[2] >= .015 and abs(date_box[1] + date_box[3] - box[1] - box[3]) <= .018
            has_date_range = len(DATE_YEAR.findall(date)) == 2 or (
                DATE_YEAR.search(date) and re.search(r"至今|Present|Current", date, re.IGNORECASE)
            )
            if starts_under_section and shares_row and 5 <= len(label) <= 70 and len(date) <= 40 and has_date_range:
                organized.append({**block, "type": "paragraph_title", "level": (section.get("level") or 2) + 1})
                continue
        if kind == "paragraph_title" and box:
            section = block
        organized.append(block)
    return organized


def read_text_pages(parse, path, pages, formulas):
    results = read_page_blocks(parse, path, "flash", pages - formulas)
    candidates = {page: table for page, blocks in results.items() if (table := collapsed_table(blocks))}
    results.update(read_page_blocks(parse, path, "basic", formulas))
    if candidates:
        try:
            retried = read_page_blocks(parse, path, "basic", set(candidates))
        except Exception as error:
            # The second parse is optional. Keep the first result if it fails,
            # and avoid logging any exception text from a private document.
            logging.warning("Could not recheck collapsed PDF layout (%s)", type(error).__name__)
        else:
            for page, blocks in retried.items():
                if restored_sections(blocks, candidates[page]):
                    results[page] = nest_dated_entries(blocks)
    return results


def read_pdf(args):
    from mineru.parser import parse

    pages, formulas, scans = render_pages(args.pdf, args.output, args.pages, args.formulas, args.limit)
    results = read_text_pages(parse, args.pdf, set(pages) - scans, formulas - scans)
    return {"pages": pages, "scans": sorted(scans), "blocks": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pages", default="")
    parser.add_argument("--formulas", default="")
    parser.add_argument("--limit", type=int, required=True)
    args = parser.parse_args()
    socket.socket.connect = socket.socket.connect_ex = socket.getaddrinfo = deny_network
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        result = read_pdf(args)
    except PdfInputError as error:
        result = {"error": str(error)}
    (args.output / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
