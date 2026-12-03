"""Match technical names with word boundaries and known spelling variants."""

import re
from functools import lru_cache
from unicodedata import normalize

TRANSLATIONS = {"pagedattention": ("分页注意力",)}
CASE_BOUNDARY = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


@lru_cache(maxsize=1024)
def alias_pattern(alias):
    alias = normalize("NFKC", alias)
    left = r"(?<![a-z0-9_])" if re.match(r"[a-zA-Z0-9_]", alias) else ""
    right = r"(?![a-z0-9_])" if re.search(r"[a-zA-Z0-9_]$", alias) else ""
    variants = [left + re.escape(alias.lower()) + right]
    if re.fullmatch(r"[A-Za-z]+", alias):
        parts = CASE_BOUNDARY.split(alias)
        if len(parts) > 1 and all(len(part) > 1 for part in parts):
            variants.append(left + r"[ \t-]+".join(part.lower() for part in parts) + right)
    variants.extend(re.escape(word) for word in TRANSLATIONS.get(alias.lower(), ()))
    return re.compile("|".join(variants))


def alias_match(alias, query):
    return bool(alias) and alias_pattern(alias).search(normalize("NFKC", query).lower()) is not None
