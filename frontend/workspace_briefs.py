"""Source-checked core explanations selectable as a bounded Wiki tool."""

from dataclasses import dataclass

from jev_rag.task_agent.repository import fingerprint


@dataclass(frozen=True)
class TopicBrief:
    scope: str
    claims: tuple[tuple[str, str], ...]


BRIEFS = {
    "pre-ln": TopicBrief("比较 Pre-LN 和 Post-LN 的归一化位置、公式和训练区别", (
        ("令 x 为子层输入，F 为注意力或前馈子层。Post-LN 先做子层计算，再把结果加回 x，最后归一化，写成 y = LN(x + F(x))。",
         "depth-2002.04745:8e1c3e3564f6:c14586-15771"),
        ("Pre-LN 先归一化子层的输入，再把子层结果加回原始 x，写成 y = x + F(LN(x))。残差支路上的 x 可以直接传到下一层，论文中的 Pre-LN 架构还在层堆叠末端加了一次归一化。",
         "depth-2002.04745:8e1c3e3564f6:c14586-15771"),
        ("训练上的区别主要来自初始化时的梯度。在这篇论文分析的设置中，Post-LN 靠近输出层的梯度较大，学习率直接设得过高会使训练不稳定。Pre-LN 的初始梯度更平稳，作者在实验中可省去学习率预热，这个结论取决于具体训练设置。",
         "depth-2002.04745:8e1c3e3564f6:c0-2433"),
    )),
    "mlp": TopicBrief("解释 Transformer 逐位置 FFN 的投影、激活、宽度和参数共享", (
        ("FFN 分别处理每个位置的向量。同一层中，各位置使用同一套 FFN 参数。不同层各自拥有参数。",
         "paper-1706.03762:eee8b5a0bcc2:c13665-14608"),
        ("原始 Transformer 先把向量从 512 维线性投影到 2048 维，再逐元素应用 ReLU，最后投影回 512 维。两次投影中间的非线性使整个子层能表达更丰富的变换。",
         "paper-1706.03762:eee8b5a0bcc2:c13665-14608"),
    )),
    "paged-kv": TopicBrief("解释 PagedAttention 如何按块管理和读取 KV 缓存、逻辑与物理块的映射", (
        ("vLLM 把序列的 KV 缓存切成固定大小的块。块表把序列中的逻辑块映射到 GPU 显存中的物理块，因此相邻逻辑块可以放在不连续的显存位置。",
         "depth-2309.06180:4e592d02d9a3:c21000-23565"),
        ("计算注意力时，PagedAttention 内核沿块表找到并读取对应的键和值，再把来自各块的贡献合入当前查询的注意力结果。",
         "paper-2309.06180:7ba2ff703be1:c14989-17264"),
    )),
}


def available_briefs(evidence):
    return {topic: brief for topic, brief in BRIEFS.items()
            if topic in evidence.topics and all(chunk in evidence.public for _, chunk in brief.claims)}


def brief_binding(briefs):
    return fingerprint({topic: {"scope": brief.scope, "claims": brief.claims} for topic, brief in briefs.items()})


def render_brief(brief, evidence):
    sources, claims = {}, []
    for text, chunk_id in brief.claims:
        chunk = evidence.public[chunk_id]
        if chunk_id not in sources:
            sources[chunk_id] = {"id": f"S{len(sources) + 1}", "title": chunk.title,
                                 "url": chunk.source_url, "locator": chunk.locator}
        claims.append({"text": text, "sources": [sources[chunk_id]["id"]]})
    return {"kind": "grounded_answer", "text": "从知识 Wiki 的原文讲解整理如下。", "claims": claims,
            "sources": list(sources.values()), "actions": ["读取已有的原文讲解"]}
