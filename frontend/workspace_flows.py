"""Reviewed paper structures rendered locally in workbench conversations."""

import re
from hashlib import sha256

from frontend.workspace_papers import OVERVIEW
from frontend.workspace_pipeline import Handoff, Stage, Step, TeachingFlow
from jev_rag.task_agent.mechanisms import MechanismSpec, check_integrity
from jev_rag.task_agent.rendering import render
from scripts.task_diagram_preview import cite_excerpt

RAG_PAPER = "2005.11401v4"
RAG_EXCERPTS = {
    "methods": ("p2:s1:t0", "47a4c6a1d2e2ab1c4546762becce31327e0a708efde446952ce0ce96eb1dccb2"),
    "retriever": ("p3:s2:t0", "ced6a6af4b03e8a8e257cb9997c648d86b012ba61233f787eb189996184c3798"),
    "generator": ("p3:s3:t0", "edc5936c0edec64b8772c1555fa2d290f1e4c945768c302a234b3ed8dea5cf5a"),
    "marginalization": ("p3:s1:t0", "6a94cd018b9b205dd28e253cac6e1ea4ddbee70b16242b02d26ca3b45d0ace16"),
}
RAG_SUBJECT = re.compile(r"(?<![a-z0-9-])RAG(?![a-z0-9-])|检索增强生成|retrieval[- ]augmented generation", re.I)
RAG_SPECIFIC = re.compile(r"原论文|原始论文|原版|论文|arxiv|2005\.11401|Lewis|DPR|BART|"
                          r"Agentic|Graph\s*RAG|Self[- ]RAG|Naive|CRAG|RAG[- ](?:Sequence|Token)|"
                          r"只看|限定|省略|不要|只有|不含|去掉|重点|着重|仅(?:画|讲|看|展示)|"
                          r"(?:的|中)(?:索引|检索|增强|生成)阶段", re.I)

RAG_OVERVIEW_SOURCES = (
    ("微软架构中心 · RAG 数据管道与查询流程",
     "https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-solution-design-and-evaluation-guide#rag-architecture"),
    ("微软架构中心 · 查询改写、混合检索与重排",
     "https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-information-retrieval"),
    ("微软架构中心 · 上下文管理与提示词",
     "https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-prompt-engineering"),
    ("Barnett 等 · RAG 的七类失败点", "https://arxiv.org/html/2401.05856v1#S5"),
)

RAG_INDEX = Stage("离线索引 · 把资料做成可检索的证据", (
    Step("导入与解析", "从文档提取正文、标题和页码。", "资料缺失或解析漏字"),
    Step("切分与标注", "按段落或滑窗切块，保留出处，方便引用。", "切块把关键信息拆开"),
    Step("生成向量", "用嵌入模型把每个文本块编码为向量。"),
    Step("写入索引", "存文本、向量及出处。也可建关键词索引。"),
), "#276052", "#e6f1eb")

RAG_QUERY = (
    Stage("检索 Retrieval", (
        Step("理解用户问题", "接收原始问题。可根据对话改写查询或拆成多个子问。", "改写偏离原意"),
        Step("召回候选片段", "把查询编码成向量，向索引查找前 K 条。也可结合关键词。", "关键证据没有被召回"),
        Step("重排候选（可选）", "用更精细的相关性判断重新排序，留下更相关的片段。", "证据排得太低被丢弃"),
    ), "#245b86", "#e7f1f9"),
    Stage("增强 Augmentation", (
        Step("整理证据", "筛选、去重，保留来源与片段编号，并控制上下文长度。", "找到了证据，却没放进上下文"),
        Step("组装提示词", "把原始问题、选出的证据和回答约束一起交给模型。"),
    ), "#77570e", "#f7efd9"),
    Stage("生成 Generation", (
        Step("生成答稿", "大语言模型读取提示词，基于证据回答并标注引用。", "有证据却读错或漏答"),
        Step("检查答稿（可选）", "查主张与出处是否吻合，核对回答范围和格式。", "引用不支持结论或格式错误"),
        Step("交付回答", "给出结论和可追溯出处。证据不足时说明缺口。"),
    ), "#64466b", "#f2ebf4"),
)


def wants_rag_overview(question):
    return (RAG_SUBJECT.search(question) and not RAG_SPECIFIC.search(question)
            and (OVERVIEW.search(question) or re.search(r"流程|数据流", question)))


def render_rag_overview():
    flow = TeachingFlow(
        title="RAG 全链路",
        explanation="通用工程示意 · 先建索引，再用检索到的证据回答问题。",
        lead=RAG_INDEX, heading="在线查询", stages=RAG_QUERY,
        handoff=Handoff("读取已建索引", target_step=1, dependency=True),
        example=(
            "假设用户问「试用期可以请年假吗？」。索引已把员工手册按条款切块，并保存章节和页码。",
            "检索找到「年假资格」「试用期规定」等候选条款，可重排出最相关的片段。",
            "把原问题和命中的条款一起交给模型。模型给出结论并引用原文。若条款没有明确说明，回答应指出证据缺口。",
        ),
        references=RAG_OVERVIEW_SOURCES,
    )
    return flow.render()


def rag_flow(chunks):
    sources = {}
    references = {}
    for name, (suffix, digest) in RAG_EXCERPTS.items():
        identifier = f"{RAG_PAPER}:{suffix}"
        chunk = next((c for c in chunks if c.chunk_id == identifier), None)
        if (chunk is None or chunk.source_url != f"https://arxiv.org/abs/{RAG_PAPER}"
                or sha256(chunk.text.encode("utf-8")).hexdigest() != digest):
            raise ValueError("flow_source_changed")
        chunk = chunk.model_copy(update={"source_sha256": digest})
        sources[identifier] = chunk
        references[name] = chunk

    def cite(source, label):
        chunk = references[source]
        quote = chunk.text.split("Finally,", 1)[0] if source == "marginalization" else chunk.text
        return cite_excerpt(chunk, quote, label)

    steps = [
        ("question", "输入问题 x", None, "原始问题 x", "methods"),
        ("encode", "DPR 编码问题", "原始问题 x", "查询向量 q(x)", "retriever"),
        ("retrieve", "从文档向量索引检索 Top-K", "查询向量 q(x)", "候选段落 z", "retriever"),
        ("generate", "BART 根据问题与每个段落生成", "候选段落 z", "各段落下的生成概率", "generator"),
        ("output", "按检索权重汇总生成概率，输出答案 y", "各段落下的生成概率", None, "marginalization"),
    ]
    variant = cite("methods", "Lewis 等人原论文的推理流程")
    nodes = []
    for key, label, incoming, outgoing, source in steps:
        inputs = [dict(port_id="in", label=cite(source, incoming))] if incoming else []
        outputs = [dict(port_id="out", label=cite(source, outgoing))] if outgoing else []
        if key == "generate":
            inputs.append(dict(port_id="question_in", label=cite("generator", "原始问题 x")))
        if key == "retrieve":
            outputs.append(dict(port_id="weights", label=cite("retriever", "检索权重 p(z|x)")))
        if key == "output":
            inputs.append(dict(port_id="weights", label=cite("marginalization", "检索权重 p(z|x)")))
        nodes.append(dict(
            node_id=key, stage_id="inference", label=cite(source, label), inputs=inputs, outputs=outputs,
        ))
    edges = [
        dict(edge_id=f"step-{i}", source_node=a[0], source_port="out", target_node=b[0], target_port="in",
             kind="data", label=cite(b[4], b[2]))
        for i, (a, b) in enumerate(zip(steps, steps[1:], strict=False), start=1)
    ]
    edges.append(dict(
        edge_id="original-question", source_node="question", source_port="out", target_node="generate",
        target_port="question_in", kind="data", label=cite("generator", "原始问题同时传给生成器"),
    ))
    edges.append(dict(
        edge_id="retrieval-weights", source_node="retrieve", source_port="weights", target_node="output",
        target_port="weights", kind="data", label=cite("marginalization", "用检索权重对生成概率加权"),
    ))
    spec = MechanismSpec.model_validate(dict(
        kind="flow", mechanism_id="rag-inference", revision=1,
        topic=cite("methods", "RAG 推理全链路"), variant=variant,
        conditions=[cite("retriever", "文档向量索引由 DPR 的文档编码器预先建立。")],
        summary=[cite("methods", "用问题检索候选段落，再把段落作为生成答案的额外上下文。")],
        reading_notes=[cite("marginalization", "RAG-Sequence 按整条输出汇总，RAG-Token 按每个 token 汇总。")],
        stages=[dict(stage_id="inference", label=variant)], nodes=nodes, edges=edges,
    ))
    return spec, sources


PAPER_FLOWS = {RAG_PAPER: rag_flow}


def render_paper_flow(paper_id, chunks, goal):
    builder = PAPER_FLOWS.get(paper_id)
    if builder is None:
        return None
    spec, sources = builder(chunks)
    binding = sha256("".join(chunk.source_sha256 for chunk in sources.values()).encode("ascii")).hexdigest()
    integrity = check_integrity(spec, chunks=sources, source_binding=binding)
    views = [render(spec, integrity=integrity, original_goal=goal, width=width) for width in (860, 320)]
    return {"title": spec.topic.text, "description": views[0].description,
            "views": [view.svg for view in views]}
