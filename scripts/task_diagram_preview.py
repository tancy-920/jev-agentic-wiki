"""OFFLINE source-grounded, authored P2 drafts. Not autonomous or LIVE acceptance."""
# Standalone source-tree bootstrap; no credentials or provider client.
# ruff: noqa: E402

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from frontend.task_diagram_view import diagram_component, preview_document
from jev_rag.knowledge import KnowledgeStore
from jev_rag.task_agent.mechanisms import MechanismSpec, check_integrity, review_payload
from jev_rag.task_agent.rendering import render

BERT_CASE = "bert-nsp"
BERT_SOURCE_ID = "paper-1810.04805:6bb076ca96de:c16339-17034"
BERT_GOAL = "用对比表说明 BERT 原论文第 3.1 节的下一句预测，列出正负样本的抽取方式和各自比例。"
FFN_CASE = "ffn-sharing"
FFN_SOURCE_ID = "paper-1706.03762:eee8b5a0bcc2:c13665-14608"
FFN_EXCERPT_SHA256 = "1754ed01a6ccf6493519cbf988ba527f119cd630895fddf699c0d611bc9a93bf"
FFN_QUESTION = ("按原始 Transformer 论文第 3.3 节，前馈网络的参数在同一层的不同位置之间、"
                "以及不同层之间，分别是否共享？只说明这两个层级。")
FFN_GOAL = "用对比表回答。" + FFN_QUESTION
GQA_CASE = "gqa-sharing"
GQA_SOURCE_ID = "paper-2305.13245:3ed3d65bc419:c2100-4367"
GQA_GOAL = ("按 GQA 论文第 2.2 节，用对比表说明 MHA、MQA 和 GQA 的查询头如何共享 K 和 V。"
            "固定 8 个查询头，GQA 平均分成 2 组，列出每种方式各有几个 K 头、几个 V 头。")
CROSS_CASE = "cross-attention-roles"
CROSS_SOURCE_ID = "paper-1706.03762:eee8b5a0bcc2:c11426-13973"
CROSS_GOAL = ("用数据流图说明原始 Transformer 论文第 3.2.3 节的编码器—解码器注意力。"
              "只画 Q、K、V 的来源，以及解码器位置可以读取哪些输入位置。")
WORKSPACE_CASES = ("mask-matrix", BERT_CASE, FFN_CASE, GQA_CASE, CROSS_CASE)


def bert_nsp_example(sources):
    chunk = sources.chunks[BERT_SOURCE_ID]
    if chunk.source_url != "https://arxiv.org/abs/1810.04805v2":
        raise ValueError("unexpected_BERT_source")
    start = chunk.text.index("when choosing the sentences A and B")
    end = chunk.text.index(" As we show", start)
    reference = dict(chunk_id=chunk.chunk_id, source_sha256=chunk.source_sha256, quote=chunk.text[start:end])

    def cited(value):
        return dict(text=value, sources=[reference])

    return MechanismSpec.model_validate(dict(
        schema_version="mechanism-v1", mechanism_id="bert-nsp-sampling", revision=1, kind="comparison",
        topic=cited("BERT 下一句预测的样本抽取"), variant=cited("原论文第 3.1 节的预训练句对"),
        conditions=[cited("选定句子 A 后，按两种方式选取句子 B。")],
        summary=[cited("预训练句对中，正样本和负样本各占 50%。")],
        comparisons=[
            dict(name=cited("正样本（IsNext）"), mechanism=cited("B 是紧接 A 的真实下一句。"),
                 condition=cited("占 50%。")),
            dict(name=cited("负样本（NotNext）"), mechanism=cited("B 从语料中随机抽取。"),
                 condition=cited("占 50%。")),
        ],
    ))


def ffn_public_excerpt(sources):
    chunk = sources.chunks[FFN_SOURCE_ID]
    if (chunk.source_url != "https://arxiv.org/abs/1706.03762v7" or len(chunk.text) != 943
            or hashlib.sha256(chunk.text.encode()).hexdigest() != FFN_EXCERPT_SHA256):
        raise ValueError("unexpected_FFN_source")
    return chunk


def ffn_sharing_example(sources):
    chunk = ffn_public_excerpt(sources)
    start = chunk.text.index("While the linear transformations")
    end = chunk.text.index("Another way", start)
    reference = dict(chunk_id=chunk.chunk_id, source_sha256=chunk.source_sha256, quote=chunk.text[start:end])

    def cited(value):
        return dict(text=value, sources=[reference])

    return MechanismSpec.model_validate(dict(
        schema_version="mechanism-v1", mechanism_id="ffn-parameter-sharing", revision=1, kind="comparison",
        topic=cited("前馈网络的参数共享"), variant=cited("原始 Transformer 论文第 3.3 节"),
        conditions=[],
        summary=[cited("同层不同位置共享参数，不同层各有一套参数。")],
        comparisons=[
            dict(name=cited("同一层的不同位置"), mechanism=cited("各位置分别应用共享参数的前馈网络。")),
            dict(name=cited("不同层"), mechanism=cited("各有独立的一套前馈网络参数。")),
        ],
    ))


def gqa_public_excerpt(sources):
    chunk = sources.chunks[GQA_SOURCE_ID]
    excerpt = chunk.text[chunk.text.index("L58: ### 2.2"):chunk.text.index("L62:")].strip()
    if (chunk.source_url != "https://arxiv.org/html/2305.13245v3"
            or hashlib.sha256(excerpt.encode()).hexdigest() !=
            "c761e3a1c1fa42f1b081e6c4466e05d88d7b2f2c0955c0f4f8586dc5d89df3b3"):
        raise ValueError("unexpected_GQA_source")
    return excerpt


def cross_public_excerpt(sources):
    chunk = sources.chunks[CROSS_SOURCE_ID]
    start = chunk.text.index("3.2.3 Applications")
    excerpt = chunk.text[start:chunk.text.index("This mimics", start)].strip()
    if (chunk.source_url != "https://arxiv.org/abs/1706.03762v7"
            or hashlib.sha256(excerpt.encode()).hexdigest() !=
            "96b096054997721b812b30e69493622394811de05cdd8a5b9ce12654f8b9a739"):
        raise ValueError("unexpected_cross_attention_source")
    return excerpt


def cite_excerpt(chunk, excerpt, text):
    return dict(text=text, sources=[dict(
        chunk_id=chunk.chunk_id, source_sha256=chunk.source_sha256, quote=excerpt,
    )])


def gqa_sharing_example(sources):
    chunk, excerpt = sources.chunks[GQA_SOURCE_ID], gqa_public_excerpt(sources)

    def cited(text):
        return cite_excerpt(chunk, excerpt, text)

    return MechanismSpec.model_validate(dict(
        mechanism_id=GQA_CASE, revision=1, kind="comparison",
        topic=cited("MHA、MQA、GQA 如何共享 K 和 V"),
        variant=cited("GQA 论文第 2.2 节"),
        conditions=[cited("示例固定 8 个查询头，GQA 平均分成 2 组。")],
        summary=[cited("每组共享一对 K、V 头。K 头数和 V 头数各等于组数。")],
        comparisons=[
            dict(name=cited("MHA · 多头注意力"), mechanism=cited("每个查询头各用一对 K、V；8 个 K 头、8 个 V 头。")),
            dict(name=cited("MQA · 多查询注意力"), mechanism=cited("8 个查询头共享一对 K、V；1 个 K 头、1 个 V 头。")),
            dict(name=cited("GQA · 分组查询注意力"), mechanism=cited("每 4 个查询头共享一对 K、V；2 个 K 头、2 个 V 头。")),
        ],
    ))


def cross_attention_example(sources):
    chunk, excerpt = sources.chunks[CROSS_SOURCE_ID], cross_public_excerpt(sources)

    def cited(text):
        return cite_excerpt(chunk, excerpt, text)

    scope = cited("原始 Transformer 论文第 3.2.3 节")
    return MechanismSpec.model_validate(dict(
        mechanism_id=CROSS_CASE, revision=2, kind="flow",
        topic=cited("交叉注意力的 Q、K、V"),
        variant=scope,
        conditions=[],
        summary=[cited("每个解码器位置可关注输入序列的所有位置。")],
        stages=[dict(stage_id="attention", label=scope)],
        nodes=[
            dict(node_id="decoder", stage_id="attention", label=cited("上一解码器层"),
                 outputs=[dict(port_id="query", label=cited("Q"))]),
            dict(node_id="encoder", stage_id="attention", label=cited("编码器输出"),
                 outputs=[dict(port_id="memory", label=cited("K、V"))]),
            dict(node_id="attention", stage_id="attention", label=cited("编码器—解码器注意力"),
                 inputs=[dict(port_id="query_input", label=cited("Q")),
                         dict(port_id="memory_input", label=cited("K、V"))]),
        ],
        edges=[
            dict(edge_id="query", source_node="decoder", source_port="query", target_node="attention",
                 target_port="query_input", kind="data", label=cited("提供查询 Q")),
            dict(edge_id="memory", source_node="encoder", source_port="memory", target_node="attention",
                 target_port="memory_input", kind="data", label=cited("提供记忆 K、V")),
        ],
    ))


def examples(sources):
    ids = {
        "post": "paper-1706.03762:eee8b5a0bcc2:c7110-8934",
        "pre": "depth-2002.04745:8e1c3e3564f6:c4702-7341",
        "table": "depth-2002.04745:8e1c3e3564f6:c14586-15771",
        "cache": "hf-transformers-cache-4.57.0:50131d48d593:c2433-4394",
        "update": "hf-transformers-cache-4.57.0:50131d48d593:c4136-6760",
        "mask": "paper-1706.03762:eee8b5a0bcc2:c11426-13973",
        "scores": "paper-1706.03762:eee8b5a0bcc2:c8934-11426",
    }

    def ref(key, anchor, length):
        chunk = sources.chunks[ids[key]]
        start = chunk.text.index(anchor)
        return dict(chunk_id=chunk.chunk_id, source_sha256=chunk.source_sha256,
                    quote=chunk.text[start:start+length])

    post = ref("post", "We employ a residual connection", 290)
    pre = ref("pre", "The\nPre-LN Transformer puts", 335)
    table = ref("table", "Table 1.", 830)
    cache = ref("cache", "At inference time", 352)
    per_layer = ref("cache", "Attention is calculated independently", 118)
    update = ref("update", "The attention module concatenates", 580)
    prefill = ref("update", "When the `forward` method is called iteratively", 1100)
    cached = ref("cache", "For causal attention", 275)
    update_then_attention = ref("update", "new_K, new_V = cache.update", 108)
    mask = ref("mask", "Similarly, self-attention layers in the decoder", 554)
    cross_attention = ref("mask", 'In "encoder-decoder attention" layers', 362)
    scores = ref("scores", "In practice, we compute the attention function", 340)

    def t(value, *refs):
        return dict(text=value, sources=list(refs))

    comparison = dict(schema_version="mechanism-v1", mechanism_id="encoder-norm-order", revision=2,
        kind="comparison", topic=t("Pre-LN 与 Post-LN：归一化放在哪里", pre, post),
        variant=t("原始 Transformer 的 Post-LN 与论文讨论的 Pre-LN", pre, post),
        conditions=[t("比较范围为原始 Transformer 与论文所述 Pre-LN 的残差子层结构。", pre, post)],
        summary=[t("Post-LN 在子层与残差相加后归一化；Pre-LN 在子层之前归一化。", table, post)],
        reading_notes=[t("论文中的 Pre-LN 还在预测前设置最终 LayerNorm。", pre)],
        comparisons=[dict(name=t("Post-LN", post), mechanism=t("子层计算 → 残差相加 → LayerNorm", post),
                          condition=t("原始 Transformer 的残差子层结构。", post)),
                     dict(name=t("Pre-LN", pre), mechanism=t("LayerNorm → 子层计算 → 残差相加", table),
                          condition=t("LayerNorm 位于残差分支内；保留预测前的最终归一化。", pre))])

    def port(identifier, label, *refs):
        return dict(port_id=identifier, label=t(label, *refs))

    cache_spec = dict(schema_version="mechanism-v1", mechanism_id="kv-incremental-cache", revision=3,
        kind="cache", topic=t("KV Cache：从已填充前缀继续增量解码", cache, prefill),
        variant=t("同一序列、逐层维护的动态追加缓存", update, per_layer),
        conditions=[t("采用历史与当前 K/V 合并的缓存更新；缓存按层维护。", update, per_layer),
                    t("迭代调用时，attention mask 必须覆盖历史与当前 K/V 的合并长度。", prefill),
                    t("复用已预填充缓存时，需要传入有效 cache_position；该位置不受 padding 影响。", prefill)],
        summary=[t("将当前 K/V 追加到历史缓存后，当前 query 使用更新后的 K/V 计算表示。", cache)],
        reading_notes=[t("图示单次 forward：先更新缓存，再用当前 query 和更新后的 K/V 计算注意力。", update_then_attention)],
        stages=[dict(stage_id="prefill", label=t("已有预填充缓存", prefill)),
                dict(stage_id="decode", label=t("增量前向步骤", cache, prefill))],
        nodes=[dict(node_id="prefix", stage_id="prefill", label=t("已预填充的前缀缓存", prefill),
                    outputs=[port("past", "历史 K/V", cached)]),
               dict(node_id="update", stage_id="decode", label=t("合并历史与当前 K/V", update),
                    inputs=[port("past", "历史 K/V", update), port("current", "当前 K/V", update_then_attention)],
                    outputs=[port("combined", "更新后的 K/V", update)]),
               dict(node_id="attention", stage_id="decode", label=t("当前 query 读取更新后的 K/V", cache),
                    inputs=[port("combined", "更新后 K/V", cache), port("query", "当前 query", cache)],
                    outputs=[port("done", "当前 token 的表示", cache)])],
        edges=[dict(edge_id="history", source_node="prefix", source_port="past", target_node="update",
                    target_port="past", kind="data", label=t("继续使用已有的历史 K/V", cache, prefill)),
               dict(edge_id="read", source_node="update", source_port="combined", target_node="attention",
                            target_port="combined", kind="data", label=t("将更新后的 K/V 提供给当前 query", update_then_attention))])

    matrix = dict(schema_version="mechanism-v1", mechanism_id="causal-visibility", revision=3,
        kind="matrix", topic=t("因果自注意力：每个 query 能看见哪些 key", mask),
        variant=t("自回归 decoder 的自注意力", mask),
        conditions=[t("行列沿同一序列位置递增；可见范围包含当前位置。", mask)],
        summary=[t("当前位置可关注自身和之前的位置；之后的位置被屏蔽。", mask)],
        reading_notes=[t("该图说明 decoder 自注意力的可见性，不作为 encoder-decoder attention 的掩码。", mask, cross_attention)],
        matrix=dict(row_axis=t("当前 query 的位置", mask, scores), column_axis=t("被关注 key 的位置", mask, scores),
            cells=[["visible" if j <= i else "blocked" for j in range(4)] for i in range(4)],
            rule=t("同一行中，自身及之前的位置可见，未来位置屏蔽。", mask)))
    return [MechanismSpec.model_validate(s) for s in [comparison, cache_spec, matrix]]


def build(output=None, *, expansion=False):
    output = output or ROOT / ".local/agent_p2"
    output.mkdir(parents=True, exist_ok=True)
    sources = KnowledgeStore(ROOT / "data/processed/transformer_wiki_v13")
    binding = hashlib.sha256(json.dumps(sources.binding(), sort_keys=True).encode()).hexdigest()
    if expansion:
        entries = [(gqa_sharing_example(sources), GQA_GOAL), (cross_attention_example(sources), CROSS_GOAL)]
    else:
        entries = [(spec, "用必要文字和结构图说明：" + spec.topic.text + "；保留适用条件。")
                   for spec in examples(sources)]
    components, index = [], []
    for spec, goal in entries:
        previous = output/(spec.mechanism_id+".json")
        if previous.exists():
            old = MechanismSpec.model_validate_json(previous.read_bytes())
            if old.digest() != spec.digest():
                history = output/"draft-history"/old.digest()
                history.mkdir(parents=True, exist_ok=True)
                for path in output.glob(spec.mechanism_id+"*"):
                    if path.is_file():
                        (history/path.name).write_bytes(path.read_bytes())
        integrity = check_integrity(spec, chunks=sources.chunks, source_binding=binding)
        large = render(spec, integrity=integrity, original_goal=goal)
        small = render(spec, integrity=integrity, original_goal=goal, width=320)
        component = diagram_component(spec, large, small,
            embedded_desktop=render(spec, integrity=integrity, original_goal=goal, embedded=True),
            embedded_narrow=render(spec, integrity=integrity, original_goal=goal, width=320, embedded=True))
        components.append(component)
        (output/(spec.mechanism_id+".json")).write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        (output/(spec.mechanism_id+".svg")).write_text(large.svg, encoding="utf-8")
        (output/(spec.mechanism_id+"-narrow.svg")).write_text(small.svg, encoding="utf-8")
        (output/(spec.mechanism_id+".html")).write_text(preview_document([component]), encoding="utf-8")
        payload = review_payload(spec, original_goal=goal, chunks=sources.chunks, source_binding=binding)
        (output/(spec.mechanism_id+"-review-input.json")).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        index.append(dict(mechanism_id=spec.mechanism_id, spec_sha256=spec.digest(),
            integrity=integrity.model_dump(), cache_key=large.cache_key, template_sha256=large.template_sha256,
            verified_delivery=False, autonomous_generation=False, mode="AUTHORED_AI_REVIEW_DRAFT",
            original_goal=goal, review_targets=len(payload["targets"])))
    (output/"preview.html").write_text(preview_document(components), encoding="utf-8")
    result = dict(type="P2_AUTHORED_SOURCE_GROUNDED_PREVIEW", real_provider_calls=0,
        estimated_cost_usd=None, source_binding=binding, examples=index,
        human_attested=False, ground_truth_release=False,
        limitations=["Exact source matches are not semantic acceptance",
                     "Authored development examples, not autonomous model generation or held-out data"])
    (output/"preview.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    result = build()
    print(json.dumps({"examples": len(result["examples"]), "real_provider_calls": 0,
                      "preview": str(ROOT/".local/agent_p2/preview.html")}, ensure_ascii=True))
