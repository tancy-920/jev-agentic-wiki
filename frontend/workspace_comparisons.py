"""Identify requests whose scope matches a verified comparison."""

import re
from unicodedata import normalize

PRE = r"(?:pre[-‐‑–—]?ln|前置归一化)"
POST = r"(?:post[-‐‑–—]?ln|后置归一化|(?:常规|传统|原始)ln)"
PAIR = rf"(?:{PRE}(?:和|与|跟|、|vs\.?){POST}|{POST}(?:和|与|跟|、|vs\.?){PRE})"
POSITION_COMPARISON = re.compile(
    rf"(?:我想|请|帮我|能否|能不能)?(?:了解|比较|对比|讲解|解释|用图解释|图解|看一下)?"
    rf"{PAIR}(?:的区别|的差别|有什么区别|有什么不同|如何区分|区别在哪里)?[？?。！!]?"
)


def reviewed_comparison_case(question):
    normalized = re.sub(r"\s+", "", normalize("NFKC", question).casefold())
    return "norm-comparison" if POSITION_COMPARISON.fullmatch(normalized) else None
