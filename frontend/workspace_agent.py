"""Local conversation turns over the existing Wiki and workbench tools."""

import re

from frontend.workspace_planning import WorkspaceDecision, allowed_actions
from frontend.workspace_flows import (
    PAPER_FLOWS,
    render_paper_flow,
    render_rag_overview,
    wants_rag_overview,
)
from frontend.workspace_lessons import teaching_flow_for
from frontend.workspace_papers import OVERVIEW, WorkspacePapers
from jev_rag.active_wiki import active_wiki_root
from jev_rag.agent.contracts import ProviderError
from jev_rag.llm_wiki import ArticleStore, alias_match, article_content, tokens

FILE = re.compile(r"上传|导入|手写笔记|我的笔记|课堂笔记|我的文件|个人图谱|笔记照片|"
                  r"把.{0,16}(?:PDF|Word|照片|笔记).{0,16}(?:整理|做成|转成)", re.I)
CREATE = re.compile(r"画|绘制|制作|做(?:成|个|一)|生成|整理成|转成|排成|给我一|用.{0,12}(?:图|表)")
DIAGRAM = re.compile(r"图解|图表|流程图|数据流图|结构图|示意图|思维导图|可见性矩阵|对比表|对照表|表格|"
                     r"画.{0,5}图|用图(?:说明|解释)|comparison table|diagram", re.I)
FOLLOWUP = re.compile(r"刚才|上面|这[个题]|那[个题]|它|前面|上一(?:题|条)")
READ_HISTORY = re.compile(r"已有|以前|历史|已完成|已交付|图解记录|下载|打开|查看|找.{0,20}图解")
COMPARISON = re.compile(r"是否都|两者|区别|比较|对比|分别")
OTHER_DIAGRAM = re.compile(r"流程图|数据流图|结构图|示意图|思维导图|可见性矩阵")
FLOW = re.compile(r"流程图|数据流图")
TEXT_ONLY = re.compile(r"只(?:用文字|要文字|讲文字|看原文|查资料)|不用(?:图|画)|不要(?:图|画)")
CUSTOM_FLOW = re.compile(r"只(?:讲|说|画|保留|解释|包含)|对比|比较|我们的|我的|不要|不用画")
TABLE = re.compile(r"对比表|对照表|表格|comparison table", re.I)
FOLLOW_DETAIL = re.compile(r"^(?:(?:请|能不能|能|再|继续)\s*)*(?:分步骤|详细|展开|举个例|具体|然后呢)")
DEPTH = re.compile(r"详细|深入|讲透|工作机制|的机制|全流程|端到端|从.{1,32}到|end[- ]to[- ]end|in detail", re.I)
OPEN_EXPLANATION = re.compile(r"^(?:(?:请|能不能|能|帮我)\s*)*(?:讲解|介绍|解释|梳理|概述)"
                              r"(?!.*(?:为什么|为何|是否|能否|区别|比较|哪里|哪一步))")
NARROW = re.compile(r"只看原文|只查资料|(?:只|仅)(?:讲|说|解释|保留|画|列|回答|比较|讨论|问|说明)|仅看|"
                    r"简要|简单|简短|一句话|不展开|重点|着重|原(?:始)?论文")
PAPER_FLOW = re.compile(r"原(?:始)?论文|原版|Lewis|arxiv\.org/|2005\.11401|RAG[- ](?:Sequence|Token)", re.I)
FOCUSED_QUESTION = re.compile(r"是否|能否|等价|区别|为什么|为何|怎么算|多少|哪里|哪一步")
SOURCE_SCOPE = re.compile(r"根据|依照|依据|论文|arxiv\.org/", re.I)
FOCUS_CLAUSE = re.compile(r"(?:(?:只|仅)(?:讲|说|解释|回答|讨论|问|说明)|"
                          r"(?:重点|着重)(?:讲|说|解释|讨论|说明)?)\s*([^，。！？；,.!?;\n]+)")
HEADING = re.compile(r"^## (.+)$", re.M)
SENTENCE_END = re.compile(r"[。！？!?]|\.(?=\s|$)")
ARTICLE_LIMIT = 4800


def article_sections(markdown):
    """Keep the article's original topic boundaries and never present a cut sentence."""
    body = article_content(markdown)
    headings = list(HEADING.finditer(body))
    sections, remaining = [], ARTICLE_LIMIT
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(body)
        text = body[heading.end():end].strip()
        if not text:
            continue
        limit = min(1600, remaining // (len(headings) - index))
        excerpt = len(text) > limit
        if excerpt:
            boundary = list(SENTENCE_END.finditer(text[:limit]))
            if not boundary:
                continue
            text = text[:boundary[-1].end()]
        sections.append({"title": heading[1], "text": text, "excerpt": excerpt})
        remaining -= len(text)
    return sections


class WorkspaceAgent:
    def __init__(self, root, diagram_preview, diagram_history, *, graph_available,
                 reviewed_comparison=None, flow_preview=None):
        self.root = root
        self.diagram_preview = diagram_preview
        self.diagram_history = diagram_history
        self.reviewed_comparison = reviewed_comparison
        self.flow_preview = flow_preview
        self.graph_available = graph_available
        self.papers = WorkspacePapers(root)

    def model_turn(self, prompt, *, module, planner=None, report_progress=lambda *_: None):
        if planner is None:
            return {"kind": "message", "model_state": "unavailable",
                    "text": "当前未启动模型规划。仍可浏览 Wiki 词条和已保存的任务。"}
        allowed = allowed_actions(module, graph_available=self.graph_available,
                                  brief_available=bool(getattr(planner, "briefs", None)))
        try:
            decision = WorkspaceDecision.model_validate(planner.plan(module=module, prompt=prompt,
                                                                      actions=allowed))
            if decision.action not in allowed:
                raise ValueError("workspace_action_not_available")
        except (OSError, ProviderError, ValueError):
            return {"kind": "message", "model_state": "blocked",
                    "text": "本轮没有取得可执行的模型计划。请检查当前试测范围、调用状态或剩余额度。"}
        action = decision.action
        if action == "brief":
            try:
                result = planner.read_brief(module=module, prompt=prompt, decision=decision)
            except (OSError, ValueError):
                result = {"kind": "message", "text": "本轮无法核对这篇本机讲解的原文版本。"}
        elif action in {"wiki", "papers"} and getattr(planner, "evidence", None) is not None:
            try:
                result = planner.answer(module=module, prompt=prompt, decision=decision)
            except (OSError, ProviderError, ValueError):
                result = {"kind": "message", "text": "本轮未能完成公开资料综合或原文核验。"}
        else:
            if action in {"wiki", "papers", "flow", "comparison", "history"}:
                report_progress({"wiki": "retrieve", "papers": "retrieve", "flow": "diagram",
                                 "comparison": "diagram_sources", "history": "history"}[action])
            result = self.execute_decision(decision, prompt)
        return {**result, "question": prompt, "model_state": planner.mode, "selected_action": action,
                "actions": ["按模型规划选择操作", *result.get("actions", [])]}

    def execute_decision(self, decision, prompt):
        action = decision.action
        if action in {"reply", "clarify"}:
            return {"kind": "message", "text": decision.message}
        if action in {"wiki", "papers"}:
            lookup = self.read_wiki if action == "wiki" else self.papers.search
            key = "id" if action == "wiki" else "paper_id"
            rows = {}
            for query in decision.queries:
                for row in lookup(query, detailed=True):
                    rows.setdefault(row[key], row)
            label = "知识 Wiki" if action == "wiki" else "本机论文库"
            steps = [f"检索{label}：{' / '.join(decision.queries)}"]
            if action == "wiki" and not rows:
                # The existing article index can rank partial title matches.
                # Preserve the original question as a signal on the local pass.
                query = " ".join((prompt, *decision.queries))
                rows = {row["id"]: row for row in self.read_wiki(query, detailed=True, exact=False)}
                steps.append("词条名称未直接命中，合并原问题和检索词查询相关词条")
            if not rows:
                return {"kind": "message", "text": f"用本轮选出的检索词在{label}里没有找到足够资料。",
                        "actions": steps}
            return {"kind": action, "articles" if action == "wiki" else "papers": list(rows.values())[:4],
                    "text": f"从{label}找到以下资料。", "actions": steps}
        if action == "flow":
            return self.explain(prompt, None, diagram_requested=True, flow_requested=True)
        if action == "comparison":
            try:
                review = self.diagram_preview(prompt)
            except ValueError as error:
                if str(error) != "no_public_paper_evidence_for_diagram":
                    raise
                return {"kind": "message", "text": "暂时没有足够的公开原文制作这张对比图。",
                        "actions": ["查找对比图的公开原文"]}
            return {"kind": "diagram", "text": "找到了制作对比图的公开原文。", "review": review,
                    "actions": ["查找对比图的公开原文"]}
        if action == "history":
            records = self.find_diagrams(decision.queries[0], None)
            if records:
                return {"kind": "history", "text": "找到了可查看的图解。", "records": records,
                        "actions": ["查找已交付图解"]}
            return {"kind": "message", "text": "没有找到对应的已交付图解。", "actions": ["查找已交付图解"]}
        if action == "graph":
            return {"kind": "graph", "text": "可以在个人图谱中本地导入材料。",
                    "actions": ["提供个人图谱导入入口"]}
        raise ValueError("workspace_action_not_available")

    def turn(self, prompt, previous_question=None, *, module):
        diagram = DIAGRAM.search(prompt)
        files = FILE.search(prompt)
        history = diagram and READ_HISTORY.search(prompt) and not CREATE.search(prompt)
        if module == "wiki":
            if files or history or diagram and CREATE.search(prompt):
                return {"kind": "message", "text": "可以到「任务工作台」，让 Agent 制作图解、查看成图或整理文件。"}
            return self.explain(prompt, previous_question)
        if files:
            return {"kind": "graph" if self.graph_available else "message",
                    "text": ("可以用个人图谱整理这份材料。导入后先校对图上的文字和关系。"
                             if self.graph_available else "当前工作区未启用文件导入。")}
        if history:
            records = self.find_diagrams(prompt, previous_question)
            if records:
                return {"kind": "history", "text": "找到了已登记的图解。可以在这里预览和下载。",
                        "records": records}
            return {"kind": "message", "text": "没有找到对应的已交付图解。可以换个主题，或提出具体的制图问题。"}
        followup = FOLLOWUP.search(prompt) or FOLLOW_DETAIL.search(prompt)
        topic = previous_question if previous_question and followup else prompt
        if TEXT_ONLY.search(prompt):
            return self.explain(prompt, previous_question)
        if self.reviewed_comparison and (record := self.reviewed_comparison(prompt)):
            return {"kind": "history", "question": prompt, "records": [record], "show_first": True,
                    "text": "图中以原始 Transformer 的 Post-LN 为参照，对比 LayerNorm 在残差子层中的位置。"
                            "复用已有核验图解，可直接预览和下载。"}
        wants_flow = FLOW.search(prompt) or (OVERVIEW.search(topic) and not OTHER_DIAGRAM.search(prompt))
        if wants_flow and not TABLE.search(prompt):
            return self.explain(prompt, previous_question, diagram_requested=True,
                                flow_requested=not CUSTOM_FLOW.search(prompt))
        if diagram and OTHER_DIAGRAM.search(prompt) and not TABLE.search(prompt):
            return self.explain(prompt, previous_question, diagram_requested=True)
        if (diagram and not TABLE.search(prompt) and not COMPARISON.search(topic)
                and not (NARROW.search(prompt) or SOURCE_SCOPE.search(prompt) or FOCUSED_QUESTION.search(prompt))
                and (not followup or previous_question)):
            return self.explain(prompt, previous_question, diagram_requested=True, flow_requested=True)
        if diagram or COMPARISON.search(prompt):
            question = prompt
            if FOLLOWUP.search(prompt):
                if not previous_question:
                    return {"kind": "message", "text": "想把哪个问题做成图？可以直接告诉我主题和想比较的内容。"}
                question = f"{prompt}\n上一个问题：{previous_question}"
            if len(question) > 600:
                return {"kind": "message", "text": "题目和上下文太长，缩短到 600 字以内就可以查找原文。"}
            try:
                review = self.diagram_preview(question)
            except ValueError as error:
                if str(error) != "no_public_paper_evidence_for_diagram":
                    raise
                return self.explain(prompt, previous_question, preview_searched=True)
            return {"kind": "diagram", "text": "找到了可供制图的公开论文摘录。可以直接生成图解。",
                    "review": review}
        return self.explain(prompt, previous_question, diagram_requested=True,
                            flow_requested=not CUSTOM_FLOW.search(prompt))

    def find_diagrams(self, prompt, previous_question):
        subject = previous_question if previous_question and FOLLOWUP.search(prompt) else prompt
        identifiers = {term.casefold() for term in re.findall(r"[a-zA-Z][a-zA-Z0-9-]+", subject)}
        return [row for row in self.diagram_history() if any(
            term.casefold() in identifiers for term in re.findall(r"[a-zA-Z][a-zA-Z0-9-]+", row["label"]))][:3]

    def explain(self, prompt, previous_question, *, diagram_requested=False, preview_searched=False,
                flow_requested=False):
        followup = FOLLOWUP.search(prompt) or FOLLOW_DETAIL.search(prompt)
        query = f"{previous_question} {prompt}" if previous_question and followup else prompt
        question = previous_question if previous_question and followup else prompt
        detailed = bool((OVERVIEW.search(query) or DEPTH.search(query) or OPEN_EXPLANATION.search(prompt)
                         or flow_requested and FLOW.search(prompt))
                        and not NARROW.search(prompt))
        if detailed and flow_requested and wants_rag_overview(query):
            return {
                "kind": "flow", "question": question, "papers": [], "flow": render_rag_overview(),
                "text": "先看资料如何入库，再看一次提问怎样变成带出处的答案。图中标出了每段会怎样出错。",
                "actions": ["选取 RAG 工程流程的教学资料", "绘制索引、查询与失败点"],
            }
        actions = ["查找可制图的公开原文"] if preview_searched else []
        actions.append("检索现行知识 Wiki")
        focus = FOCUS_CLAUSE.search(prompt)
        articles = self.read_wiki(query, detailed=detailed, focus=focus[1] if focus else "")
        if (flow_requested and len(articles) == 1 and not NARROW.search(prompt)
                and not SOURCE_SCOPE.search(query) and not FOCUSED_QUESTION.search(prompt)
                and (lesson := teaching_flow_for(articles[0]["id"], query))):
            return {"kind": "flow", "question": question, "papers": [],
                    "flow": lesson.render(),
                    "text": "沿箭头看数据怎样变化。红底标出了容易误解的地方，图下可以逐步核对一个例子。",
                    "actions": [*actions, "匹配已按原始资料复核的概念图解", "检查讲解要点并出图"]}
        scope = ("这题暂时没有可直接制作的图解。下面是找到的相关资料。"
                 if diagram_requested or preview_searched else "")
        wiki_result = {"kind": "wiki", "text": scope or "我在知识 Wiki 里找到了相关内容。",
                       "question": question, "articles": articles, "actions": actions}
        if detailed and articles:
            actions.append("按词条的原有章节组织机制和限制")
            wiki_result["text"] = (
                "先按知识 Wiki 展开工作机制和适用条件。当前资料还没有可直接交付的完整流程图。"
                if diagram_requested or preview_searched else
                "下面按知识 Wiki 的原有章节展开，保留机制、适用条件和原词条入口。"
            )
        if articles and not flow_requested:
            return wiki_result

        original_flow = PAPER_FLOW.search(query)
        if not original_flow and (prospect := self.prepare_flow(query, question, actions, requested=flow_requested)):
            return prospect
        actions.append("在本机论文库检索原文")
        try:
            papers = self.papers.search(query, overview=diagram_requested or bool(OVERVIEW.search(query)),
                                        detailed=detailed)
        except FileNotFoundError:
            if articles:
                return wiki_result
            return {"kind": "message", "text": "未找到对应的 Wiki 词条。本机论文档案暂不可读。",
                    "actions": actions}
        if papers:
            actions.append("读取论文段落和页码")
            paper_id = papers[0]["paper_id"]
            if flow_requested and original_flow and paper_id in PAPER_FLOWS:
                try:
                    flow = render_paper_flow(paper_id, self.papers.passages[paper_id], query)
                except ValueError:
                    scope = "原文版本校验未通过，暂时无法制作流程图。下面提供相关资料。"
                else:
                    return {"kind": "flow", "text": "已按原论文制作流程图。可以预览和下载 SVG。",
                            "question": question, "papers": papers, "flow": flow,
                            "actions": [*actions, "校对原文版本并绘制流程图"]}
            if original_flow and (prospect := self.prepare_flow(query, question, actions, requested=flow_requested)):
                return prospect
            if detailed and articles:
                return {**wiki_result, "papers": papers}
            return {"kind": "papers", "text": scope or "找到了本机保存的相关论文。下面按原文段落提供出处。",
                    "question": question, "papers": papers, "actions": actions}
        if original_flow and (prospect := self.prepare_flow(query, question, actions, requested=flow_requested)):
            return prospect
        if articles:
            return wiki_result
        return {"kind": "message",
                "text": "我在知识 Wiki 和本机论文库都没找到足够的资料。可以补充技术名称、论文标题或 arXiv 编号。",
                "actions": actions}

    def prepare_flow(self, query, question, actions, *, requested):
        if (not requested or self.flow_preview is None or len(query) > 600
                or COMPARISON.search(query) or not (FLOW.search(query) or OVERVIEW.search(query)
                                                    or DEPTH.search(query) or DIAGRAM.search(query))):
            return None
        try:
            review = self.flow_preview(query)
        except ValueError as error:
            if str(error) != "no_public_paper_evidence_for_diagram":
                raise
            return None
        return {"kind": "diagram", "question": question, "review": review,
                "text": "已找到相关公开原文，可以保存流程图任务。"
                        f"实测将核对下列摘录能否回答本题，再制图和核验，最多 {review['max_calls']} 次请求。",
                "actions": [*actions, "准备公开原文供流程图核验"]}

    def read_wiki(self, query, *, detailed=False, focus="", exact=True):
        store = ArticleStore(active_wiki_root(self.root))
        matches = [item for item in store.search(query, limit=8)
                   if not exact or any(not OVERVIEW.fullmatch(name) and alias_match(name, query)
                          for name in (item.title, *item.aliases))][:2]
        terms = tokens(query)
        focus_terms = tokens(focus)

        def relevance(paragraph):
            paragraph_terms = tokens(paragraph)
            return len(focus_terms & paragraph_terms), len(terms & paragraph_terms)

        results = []
        for item in matches:
            markdown = store.texts[item.article_id]
            if detailed and (sections := article_sections(markdown)):
                results.append({"id": item.article_id, "title": item.title, "sections": sections})
                continue
            paragraphs = [p.strip() for p in article_content(markdown).split("\n\n")
                          if p.strip() and not p.lstrip().startswith(("#", "---", "```"))]
            if paragraphs:
                text = max(paragraphs, key=relevance)
                results.append({"id": item.article_id, "title": item.title,
                                "text": text if len(text) <= 650 else text[:650] + "…"})
        return results
