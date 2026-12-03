"""Source-reviewed teaching flows keyed by the Wiki's topic IDs."""

import re

from frontend.workspace_pipeline import Handoff, Stage, Step, TeachingFlow
from jev_rag.technical_aliases import alias_match

KV_CACHE = TeachingFlow(
    title="KV Cache 如何让解码少做重复计算",
    explanation="历史位置看不到未来词元。只要模型、前缀、位置和可见性保持一致，历史 K/V 就能复用。",
    lead=Stage("预填充 Prefill · 先处理整段提示", (
        Step("输入提示词元", "把文本切成词元，带上各自的位置送入模型。"),
        Step("保存各层历史 K/V", "每层为提示中的词元计算键和值。自回归模型按因果遮罩处理前缀。"),
        Step("选出第一个新词元", "从提示末尾的预测分布选出下一个词元。此时缓存仍只有提示的 K/V。"),
    ), "#276052", "#e6f1eb"),
    heading="逐词元解码 Decode",
    stages=(
        Stage("更新缓存", (
            Step("输入刚选出的词元", "本轮只为新词元计算各层 Q/K/V，历史 K/V 从缓存读取。",
                 "位置索引错位会用错缓存"),
            Step("追加新 K/V", "每层把新 K 和 V 加入各自的历史缓存，给当前注意力读取。"),
        ), "#245b86", "#e7f1f9"),
        Stage("读取历史，预测下一词元", (
            Step("当前 Q 读取合并后的 K/V", "用当前 Q 与可见 K 算权重，再加权读取 V。每一步仍做本轮注意力。",
                 "遮罩长度要覆盖历史和当前"),
            Step("选出下一词元并重复", "输出新预测，然后把刚选出的词元送入下一轮。上下文越长，逻辑缓存占用越大。"),
        ), "#64466b", "#f2ebf4"),
    ),
    handoff=Handoff("把缓存和首个新词元交给解码"),
    example=(
        "提示是 A、B、C。预填充结束后缓存保存 A、B、C 的各层 K/V，模型选出 D。",
        "第一轮解码输入 D，缓存扩为 A、B、C、D。D 的 Q 读这四个位置的 K/V，模型据此选出 E。",
        "下一轮才计算 E 的 K/V。省下的是重复计算 A、B、C 等历史位置的 K/V，当前查询仍要读取可见历史。",
    ),
    references=(
        ("Hugging Face Transformers 4.57.0 · 缓存机制",
         "https://huggingface.co/docs/transformers/v4.57.0/en/cache_explanation"),
        ("Transformers 4.57.0 源文档 · 遮罩与缓存位置",
         "https://github.com/huggingface/transformers/blob/v4.57.0/docs/source/en/cache_explanation.md"),
    ),
)

ROPE = TeachingFlow(
    title="RoPE 如何把相对位置放进注意力",
    explanation="RoPE 让查询和键按各自的位置旋转。做点积时，两次旋转之间的角度差就把相对位置带进分数。",
    lead=Stage("准备 · 位置和内容来自哪里", (
        Step("从词元内容得到 Q、K", "用两组投影分别得到查询 q 和键 k。m、n 是它们各自的位置。"),
        Step("为每对通道指定频率", "把向量通道分成二维对。每一对用固定频率 θ 算位置 m、n 对应的旋转角。"),
    ), "#276052", "#e6f1eb"),
    heading="从两个绝对位置得到相对位置因子",
    stages=(
        Stage("各自旋转", (
            Step("查询和键分别转动", "把 q 旋转 mθ，把 k 旋转 nθ。不同通道对使用各自的频率。",
                 "把 V 也旋转会改变注意力计算"),
            Step("计算旋转后的点积", "每个通道对的贡献是旋转后 q 与旋转后 k 的点积，再合计各对的贡献。"),
        ), "#245b86", "#e7f1f9"),
        Stage("读懂结果", (
            Step("旋转因子只看位置差", "查询侧转置相当于转回 mθ，与键侧 nθ 合成 (n−m)θ。"),
            Step("完整分数仍取决于内容", "位置差决定相对旋转，原始 q、k 共同决定完整点积。",
                 "同样距离可以得到不同分数"),
        ), "#77570e", "#f7efd9"),
    ),
    handoff=Handoff("把内容向量、位置和频率送入旋转"),
    example=(
        "只取一个二维通道对，假设原始 q、k 都是 (1, 0)。位置分别为 1 和 3，两者的角度差是 2θ，未缩放点积为 cos(2θ)。",
        "若 q、k 保持不变，把两者一起移到位置 4 和 6，角度差仍是 2θ。若 q、k 内容也变了，即使位置差相同，完整分数也可以变化。",
    ),
    references=(
        ("RoFormer 原论文 · 第 3.2 节和图 1", "https://arxiv.org/pdf/2104.09864#page=4"),
        ("Transformers 的 Llama 实现 · Q/K 旋转",
         "https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/models/llama/modeling_llama.py"),
    ),
)

FFN = TeachingFlow(
    title="Transformer 的 FFN 如何变换特征",
    explanation="FFN 是前馈网络。它独立处理每个位置的向量，先展开并激活特征，再组合成可交给下一步的输出。",
    lead=Stage("输入 · 一次只看一个词元位置", (
        Step("取出一个位置的向量", "每个位置都有一个输入向量 x。原始 Transformer 中，每个向量宽度为 512。"),
        Step("对每个位置重复同一计算", "同一层的各位置独立使用相同的 FFN 参数。不同层有各自的参数。",
             "跨位置的信息由注意力汇集"),
    ), "#276052", "#e6f1eb"),
    heading="一个位置的向量如何变换",
    stages=(
        Stage("展开特征并加入非线性", (
            Step("第一次投影 512 → 2048", "用权重 W₁ 和偏置 b₁ 把输入 x 变成更宽的中间向量 xW₁ + b₁。"),
            Step("逐元素应用 ReLU", "每个负值变成 0，非负值保留。这个步骤使两次投影之间有非线性。"),
        ), "#245b86", "#e7f1f9"),
        Stage("重新组合并送回子层", (
            Step("第二次投影 2048 → 512", "用另一组权重 W₂ 和偏置 b₂ 重组激活后的特征，输出回到原有宽度。"),
            Step("交给外层残差结构", "输出仍属于原来的词元位置。图中计算的是 FFN 子层本身。",
                 "残差相加和层归一化属于外层"),
        ), "#64466b", "#f2ebf4"),
    ),
    handoff=Handoff("对选定位置的向量应用 FFN"),
    example=(
        "用小向量演示。假设第一次投影得到 [−2, 3, 1]，ReLU 把它变成 [0, 3, 1]。",
        "假设第二次投影把前两项相加、后两项相加，且偏置为 0，输出就是 [3, 4]。权重决定了如何重组这些中间特征。",
        "原论文的 512 → 2048 → 512 是该版本的宽度设置。其他 Transformer 可以选择不同的宽度或激活函数。",
    ),
    references=(
        ("Attention Is All You Need · 第 3.3 节", "https://arxiv.org/pdf/1706.03762v7#page=5"),
        ("PyTorch Transformer · 前馈子层实现",
         "https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/transformer.py"),
    ),
)

PAGED_ATTENTION = TeachingFlow(
    title="PagedAttention 如何读写分页 KV 缓存",
    explanation="词元顺序由逻辑块决定。块表记录每一段 K/V 放在哪个显存块，注意力据此读取历史。",
    lead=Stage("分配 · 请求的缓存如何放进显存", (
        Step("按词元顺序划分逻辑块", "每块容纳固定数量词元的键 K 和值 V。缓存随提示和生成内容增长。"),
        Step("从显存池按需取物理块", "当前块填满后，可以取任意空闲块。块表记录逻辑块号到物理块号的对应关系。",
             "没有用满的末块仍可能留空"),
    ), "#276052", "#e6f1eb"),
    heading="新词元如何读取历史并继续生成",
    stages=(
        Stage("按块表找到可见 K/V", (
            Step("写入当前词元的 K 和 V", "按词元位置找到对应逻辑块和块内位置，再通过块表落到实际显存。"),
            Step("用当前查询 Q 读取各块", "内核沿块表取回本轮可见的历史 K/V。物理块可以相隔很远。",
                 "空槽和未来位置不参与注意力"),
        ), "#245b86", "#e7f1f9"),
        Stage("计算注意力并管理共享", (
            Step("在所有可见位置上统一归一化", "用 Q 与各位置的 K 算分，统一做 softmax，再按权重汇总 V。",
                 "按块读写仍使用同一个 softmax"),
            Step("前缀可共享同一物理块", "满足复用条件时，各请求的块表可以指向同一个缓存块。原论文的并行采样在即将改写共享块时先复制。"),
        ), "#64466b", "#f2ebf4"),
    ),
    handoff=Handoff("把新词元和块表交给解码"),
    example=(
        "假设每块放 4 个词元。A–D 在物理块 7，E–H 在物理块 2。请求的块表是 [7, 2]。",
        "处理第 9 个词元 I 时，申请物理块 11，把 I 的 K/V 写入第一个槽。块表变成 [7, 2, 11]。",
        "I 的 Q 读取三块中的 A–I，对这 9 个位置一起做 softmax。块 11 的另 3 个槽还空着。另一请求可复用符合条件的 A–D 块。",
    ),
    references=(
        ("PagedAttention 原论文 · 第 4.1–4.4 节和图 5", "https://arxiv.org/html/2309.06180v1#S4"),
        ("vLLM · 自动前缀缓存设计", "https://github.com/vllm-project/vllm/blob/main/docs/design/prefix_caching.md"),
    ),
)

TEACHING_FLOWS = {"kv-cache": KV_CACHE, "rope": ROPE, "mlp": FFN, "paged-kv": PAGED_ATTENTION}
FFN_TOPIC = re.compile(r"(?<![a-z0-9])(?:ffn|mlp|feed[- ]forward)(?![a-z0-9])|前馈网络|前馈层", re.I)
OTHER_FFN = re.compile(r"swiglu|reglu|geglu|bilinear|门控前馈|mygpt|卷积网络|cnn", re.I)


def teaching_flow_for(article_id, question):
    if article_id == "mlp" and (not FFN_TOPIC.search(question) or OTHER_FFN.search(question)):
        return None
    if article_id == "paged-kv" and not any(alias_match(name, question) for name in (
            "PagedAttention", "paged kv", "分页缓存", "分页KV")):
        return None
    return TEACHING_FLOWS.get(article_id)
