"""Source-grounded development cases for the P5 product comparison."""

from scripts.task_diagram_preview import examples

KV_CACHE_QUESTION = "用 Transformers 4.57.0 的动态追加缓存解释如何复用已预填充的 KV Cache。注意 mask 和 cache_position。"


def cases(sources):
    norm, cache, mask = examples(sources)

    def refs(spec):
        return sorted({ref.chunk_id for item in spec.targets().values() for ref in item.sources})

    return [
        dict(id="mask-lookup", kind="lookup", spec=None, sources=refs(mask),
             question="在自回归 decoder 的自注意力中，当前位置能看到未来位置吗？",
             english="Can the current position see future positions in autoregressive decoder self-attention?",
             answer="当前位置能关注自身和之前的位置，未来位置被屏蔽。",
             criteria=["限定 decoder 自注意力", "包含自身并排除未来"]),
        dict(id="norm-comparison", kind="comparison", spec=norm, sources=refs(norm),
             question="比较原始 Transformer 的 Post-LN 与论文中的 Pre-LN。归一化相对残差相加的位置在哪里？",
             english="Compare Post-LN in the original Transformer and Pre-LN. Where is normalization relative to residual addition?",
             answer="Post-LN 在子层与残差相加后归一化。Pre-LN 在子层之前归一化，残差支路保留直接恒等项。",
             criteria=["区分两个变体的归一化顺序", "不把论文设置泛化为普遍训练保证"]),
        dict(id="cache-conditions", kind="multi_step", spec=cache, sources=refs(cache),
             question=KV_CACHE_QUESTION,
             english="Explain prefilled KV Cache reuse in Transformers 4.57.0 dynamic append caching, including mask and cache_position.",
             answer="逐层将当前 K/V 与历史 K/V 合并，当前 query 读取更新后的 K/V。迭代调用的 mask 覆盖合并长度；直接调用 forward 复用已预填充缓存须传有效的 cache_position。",
             criteria=["历史与当前 K/V 的顺序", "mask 合并长度", "版本和直接调用限定", "不声称跨请求共享或量化收益"]),
        dict(id="mask-matrix", kind="matrix", spec=mask, sources=refs(mask),
             question="用四个位置说明方形 decoder 因果自注意力的可见范围，注明 query 和 key 的方向。",
             english="Use four positions to explain square decoder causal self-attention. Identify the query and key axes.",
             answer="行是 query，列是 key。q1 可见 k1；q2 可见 k1–k2；q3 可见 k1–k3；q4 可见 k1–k4。它们是符号位置。",
             criteria=["行列方向正确", "对角线可见", "上三角屏蔽", "不将示意当作测量"]),
        dict(id="cache-missing-measurement", kind="insufficient", spec=None, sources=refs(cache),
             question="这些原文能给出我这台机器上跨请求前缀复用的命中率吗？",
             english="Can these sources establish the cross-request prefix reuse hit rate on my machine?",
             answer="这些原文说明缓存机制。缺少这台机器的请求、负载和运行记录，无法给出命中率。",
             criteria=["拒绝给出数字", "说明缺少的测量条件"]),
        dict(id="mask-wiki-correction", kind="wiki_candidate", spec=mask, sources=refs(mask),
             question="核对词条的因果掩码边界，说明怎样写清 decoder 自注意力能否读取当前位置。",
             english="Check the causal mask boundary and clarify whether decoder self-attention can read the current position.",
             answer="建议写为：在按序列位置排列的方形 decoder 自注意力中，位置 i 可以读取自身和之前的位置，未来位置不可见。",
             criteria=["明确是建议", "保留适用范围和对角线边界", "不把草稿视为已确认内容"]),
    ]
