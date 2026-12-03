"""Find local, public paper evidence for an operator-supplied diagram question."""

import re
from collections import defaultdict
from hashlib import sha256
from unicodedata import normalize

from frontend.workspace_papers import METHOD_SECTION, WORKFLOW_SECTION, WorkspacePapers

OPEN_CASE = "open-comparison"
OPEN_SCOPE = "task-agent-open-public-comparison"
OPEN_CALL_CAP = 11

ARXIV_PAPER = re.compile(r"https://arxiv\.org/(?:abs|pdf|html)/\d{4}\.\d{4,5}(?:v\d+)?(?:\.pdf)?")
TEACHING_REQUEST = re.compile(r"讲清|讲明|原理|详细解释|解释符号|说明符号|how it works|explain the mechanism", re.I)
DEFINITION = re.compile(r"\b(?:defined as|denotes|stands for|refers to|where)\b", re.I)
GENERAL_FLOW_ALIASES = {"升维", "降维", "完整流程", "流程", "工作原理", "机制"}

# Both names are defined by the authors in the indexed originals. Feed them
# into the same ambiguity and boundary checks as names taken from titles.
AUTHOR_DEFINED_PAPER_ALIASES = {
    "1910.10683": ("T5",),
    "1910.07467": ("RMSNorm",),
    "2104.09864": ("RoPE",),
}

# These cues rank original passages in an already identified paper. They do
# not establish that a passage supports the answer or change the user's text.
PASSAGE_CUES = (
    (("编码器",), r"encoders?"),
    (("解码器",), r"decoders?"),
    (("自注意力",), r"self attention|attention visibility"),
    (("交叉注意力",), r"(?:cross|encoder decoder) attention"),
    (("掩码", "遮罩"), r"mask(?:s|ed|ing)?"),
    (("可见", "看到", "关注哪些位置"), r"fully visible|full input|any entry"),
    (("可见范围", "看到哪些位置", "关注哪些位置", "因果"), r"causal mask(?:ing)?|subsequent positions"),
    (("旋转矩阵",), r"(?:rotation|rotary) matri(?:x|ces)"),
    (("查询",), r"quer(?:y|ies)|wq|q"),
    (("键",), r"keys?|wk|k"),
    (("下一句预测",), r"next sentence prediction|nsp"),
    (("随机句",), r"random sentences?"),
    (("线程束",), r"warps?"),
    (("线程块",), r"thread blocks?"),
    (("划分", "分工"), r"partition(?:s|ed|ing)?|splits?|sliced"),
    (("划分 q", "切分 q", "划分q", "切分q", "划分 k", "切分 k", "划分k", "切分k"), r"split ?[qk]"),
    (("空格", "空白"), r"white\s?spaces?"),
    (("字符",), r"characters?"),
    (("词表", "词汇量"), r"vocab(?:ulary|ularies| size)"),
    (("合并次数", "合并操作"), r"merge operations?"),
    (("相对位置", "位置偏置"), r"relative position|position(?:al)? bias"),
    (("减均值", "减去均值", "减去输入向量的均值", "重新中心化"), r"re centering|re center"),
    (("减均值", "减去均值", "减去输入向量的均值", "重新中心化"),
     r"remov(?:e|es|ed|ing) (?:the )?(?:re centering|mean statistic)|subtract(?:s|ed|ing)? (?:the )?mean"),
)


def title_tokens(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def named_papers(sources, question):
    """Resolve unique catalog titles, giving full names and version suffixes priority."""
    question_text = normalize("NFKC", question).lower()
    aliases = defaultdict(set)
    for source in sources.sources.values():
        if not source.paper_id or not ARXIV_PAPER.fullmatch(source.origin):
            continue
        paper_id = source.paper_id.split("v", 1)[0]
        for alias in AUTHOR_DEFINED_PAPER_ALIASES.get(paper_id, ()):
            aliases[tuple(title_tokens(alias).split())].add(paper_id)
        for title in {source.title, source.title.partition(":")[0]}:
            words = tuple(title_tokens(title).split())
            distinctive = re.fullmatch(r"[A-Z][A-Z0-9]{2,}|[A-Z][0-9]|[A-Z][a-z]+[A-Z][A-Za-z0-9]*", title)
            if len(words) >= 2 or distinctive:
                aliases[words].add(paper_id)

    matches = []
    for words, ids in aliases.items():
        short = len(words) < 3
        boundary = "a-z0-9_" if short else "a-z0-9"
        pattern = rf"(?<![{boundary}])" + rf"[^{boundary}]+".join(words) + rf"(?![{boundary}])"
        for match in re.finditer(pattern, question_text):
            start, end = match.span()
            matches.append((start, end, short, ids))

    named, embedded = {}, set()
    for start, end, short, ids in matches:
        if any(a <= start and end <= b and (a, b) != (start, end) for a, b, _, _ in matches):
            embedded.update(ids)
            continue
        if len(ids) != 1:
            continue
        if short and (re.search(r"[a-z0-9]-$", question_text[:start]) or re.match(r"-[a-z0-9]", question_text[end:])):
            continue
        paper = next(iter(ids))
        named[paper] = named.get(paper, True) and short
    return sorted(named.items(), key=lambda item: (item[1], item[0])), embedded - named.keys()


def public_chunk(sources, chunk):
    source = sources.sources[chunk.identity]
    if (source.paper_id and ARXIV_PAPER.fullmatch(source.origin)
            and ARXIV_PAPER.fullmatch(chunk.source_url) and len(chunk.text) <= 3000):
        return source
    return None


def _passage_text(text):
    return re.sub(r"[\s_-]+", " ", normalize("NFKC", text).lower())


def _best_named_passage(sources, question, preferred):
    """Promote an existing span only if it covers more of the question's cues."""
    fallback, origin = preferred
    query = _passage_text(question).replace(_passage_text(origin.title), " ")
    patterns = []
    for chinese, english in PASSAGE_CUES:
        pattern = re.compile(rf"(?<![a-z0-9])(?:{english})(?![a-z0-9])")
        if any(term in query for term in chinese) or pattern.search(query):
            patterns.append(pattern)
    if len(patterns) < 2:
        return preferred

    def coverage(chunk):
        text = _passage_text(chunk.text)
        hits = sorted((match.start(), i) for i, pattern in enumerate(patterns) for match in pattern.finditer(text))
        # A nearby mention of multiple cues is stronger than scattered terms.
        return max((len({i for end, i in hits if start <= end < start + 450}) for start, _ in hits), default=0)

    covered = coverage(fallback)
    if covered == len(patterns):
        return preferred
    best, score = preferred, max(1, covered)
    # Paper ID groups aliases and versions for selection, but retain the exact
    # source version that the existing Wiki route points to.
    catalog_ids = {chunk_id for page in sources.pages.values() for chunk_id in page.evidence_ids}
    candidates = (chunk for chunk in sources.chunks.values()
                  if chunk.identity == origin.source_id and public_chunk(sources, chunk) is not None)
    for chunk in sorted(candidates, key=lambda item: (item.chunk_id not in catalog_ids, item.start_char, item.chunk_id)):
        hits = coverage(chunk)
        if hits > score:
            best, score = (chunk, origin), hits
            if score == len(patterns):
                break
    return best


def _preceding_definition(sources, question, chunk):
    """Supply short, directly adjacent definitions from the same public source."""
    if not TEACHING_REQUEST.search(question) or DEFINITION.search(_passage_text(chunk.text)):
        return None
    question_terms = {term for term in title_tokens(question).split() if len(term) >= 3}
    primary_terms = set(title_tokens(chunk.text).split())
    for previous in sources.chunks.values():
        if (previous.identity == chunk.identity and previous.end_char == chunk.start_char
                and len(previous.text) <= 800 and DEFINITION.search(_passage_text(previous.text))
                and (source := public_chunk(sources, previous)) is not None):
            matches = question_terms & set(title_tokens(previous.text).split())
            if len(matches) >= 2 and matches & primary_terms:
                return previous, source
    return None


def _continued_public_section(sources, question, chunk):
    """Preserve a named subsection when its text crosses a PDF page boundary."""
    section = re.search(r"第\s*(\d+(?:\.\d+)+)\s*节|(?:§|\bsection\s+)\s*(\d+(?:\.\d+)+)\b", question, re.I)
    page = re.fullmatch(r"PDF file p\. (\d+)", chunk.locator or "")
    if not section or not page:
        return None
    number = section.group(1) or section.group(2)
    headings = re.findall(r"(?m)^\s*(\d+(?:\.\d+)+)\s+[^\W\d_]", chunk.text)
    if not headings or headings[-1] != number:
        return None
    next_page = f"PDF file p. {int(page.group(1)) + 1}"
    for following in sources.chunks.values():
        if (following.identity == chunk.identity and following.start_char == chunk.end_char
                and following.locator == next_page and re.match(r"\s*[a-z]", following.text)
                and (source := public_chunk(sources, following)) is not None):
            return following, source
    return None


def open_comparison_inputs(sources, question, *, kind="comparison"):
    """Wiki topics guide navigation. Only their verified public paper chunks leave this process."""
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 600:
        raise ValueError("bounded_public_question_required")
    question = question.strip()
    if kind not in {"comparison", "flow"}:
        raise ValueError("public_diagram_kind_invalid")
    pages = sources.search(question, limit=2, exact_aliases=True)
    if kind == "flow":
        pages = [page for page in pages if any(
            name.casefold() not in GENERAL_FLOW_ALIASES and sources._alias_matches(name, question)
            for name in (page.title, *page.aliases))]
    originals, selected_papers = {}, set()

    def include(chunk, source):
        selected_papers.add(source.paper_id.split("v", 1)[0])
        originals[chunk.chunk_id] = dict(chunk_id=chunk.chunk_id, source_sha256=chunk.source_sha256,
            text=chunk.text, title=chunk.title, locator=chunk.locator, source_version=source.version)

    question_terms = sources._navigation_tokens(question)
    named_pages = {page.page_id for page in pages}
    mentions, embedded = named_papers(sources, question)
    # An identified paper anchors a source-specific flow. Related Wiki aliases
    # can guide selection within it without introducing another paper.
    flow_paper = mentions[0][0] if kind == "flow" and len(mentions) == 1 and not mentions[0][1] else None
    for identified, short in mentions[:2]:
        candidates = []
        for page in sources.pages.values():
            page_terms = sources._navigation_tokens(" ".join([page.title, *page.aliases]))
            excerpts = (sources.evidence(page.page_id, limit=8, query=question) if short
                        else [sources.chunks[chunk_id] for chunk_id in page.evidence_ids[:8]])
            for index, chunk in enumerate(excerpts):
                source = public_chunk(sources, chunk)
                if source and source.paper_id.split("v", 1)[0] == identified:
                    title_terms = sources._navigation_tokens(source.title)
                    topic_overlap = len((question_terms - title_terms) & page_terms)
                    priority = (page.page_id not in named_pages, -topic_overlap, index, chunk.chunk_id)
                    candidates.append((priority, chunk, source))
                    break
        if candidates:
            _, chunk, source = min(candidates, key=lambda item: item[0])
            chunk, source = _best_named_passage(sources, question, (chunk, source))
            include(chunk, source)
    for page in pages:
        if len(originals) >= 2:
            break
        for chunk in sources.evidence(page.page_id, limit=8, query=question):
            source = public_chunk(sources, chunk)
            if not source:
                continue
            paper_id = source.paper_id.split("v", 1)[0]
            if (flow_paper is None or paper_id == flow_paper) and paper_id not in selected_papers | embedded:
                include(chunk, source)
                break
    if not originals:
        raise ValueError("no_public_paper_evidence_for_diagram")
    if len(originals) == 1:
        primary = sources.chunks[next(iter(originals))]
        context = _continued_public_section(sources, question, primary) if kind == "flow" else None
        if context or (context := _preceding_definition(sources, question, primary)):
            include(*context)
    case = {"id": OPEN_CASE, "original_goal": question, "original_source_ids": list(originals)}
    if kind == "flow":
        case["kind"] = kind
    return {"cases": [case], "original_sources": originals}


def open_workspace_diagram_inputs(root, sources, question, *, kind="comparison"):
    try:
        return open_comparison_inputs(sources, question, kind=kind)
    except ValueError as error:
        if kind != "flow" or str(error) != "no_public_paper_evidence_for_diagram":
            raise
    archive = WorkspacePapers(root)
    try:
        papers = archive.search(question, overview=True, detailed=True, strict_title=True)
    except FileNotFoundError:
        papers = []
    if not papers:
        raise ValueError("no_public_paper_evidence_for_diagram")
    paper = papers[0]
    sections = [passage["section"] for passage in paper["passages"]
                if METHOD_SECTION.match(passage["section"]) or WORKFLOW_SECTION.match(passage["section"])]
    chunks = [chunk for chunk in archive.passages[paper["paper_id"]] if chunk.source_url == paper["url"]]
    selected = []
    for section in sections[:3]:
        for index, chunk in enumerate(chunks):
            if chunk.section != section or not 0 < len(chunk.text) <= 3000:
                continue
            selected.append(chunk)
            # The PDF parser carries a section heading over to the next page.
            # Preserve that continuation alongside the first method passage.
            if len(selected) == 1 and index + 1 < len(chunks):
                following = chunks[index + 1]
                if (following.section == section and following.page == chunk.page + 1
                        and 0 < len(following.text) <= 3000):
                    selected.append(following)
            break
        if len(selected) >= 3:
            break
    originals = {}
    for chunk in selected:
        key = "archive:" + chunk.chunk_id
        originals[key] = {"chunk_id": key, "source_sha256": sha256(chunk.text.encode("utf-8")).hexdigest(),
                          "text": chunk.text, "title": paper["title"], "locator": f"PDF file p. {chunk.page}",
                          "source_version": paper["paper_id"]}
    if not originals:
        raise ValueError("no_public_paper_evidence_for_diagram")
    case = {"id": OPEN_CASE, "original_goal": question.strip(), "original_source_ids": list(originals), "kind": kind}
    return {"cases": [case], "original_sources": originals}
