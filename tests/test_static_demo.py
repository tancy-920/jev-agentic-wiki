"""Static/local presentation parity and public export boundary. No network."""

import json
import re

from frontend.demo_catalog import featured_recordings
from frontend.math_display import answer_markdown
from frontend.offline_replay import load_recordings
from scripts.build_static_demo import SITE, build, make_catalog


def test_every_record_uses_same_clean_prose_as_local_ui():
    raw = featured_recordings(load_recordings())
    catalog = make_catalog()
    assert len(catalog["recordings"]) == 16
    assert len({r["question"] for r in catalog["recordings"]}) == 10
    assert len(catalog["articles"]) == 36
    for original, exported in zip(raw, catalog["recordings"], strict=True):
        assert exported["answer"] == answer_markdown(original["result"]["answer"])
        assert exported["evidence"]
        assert "captured public-source excerpt" not in exported["answer"]
        assert "snapshot L" not in exported["answer"]
        assert "PDF file p." not in exported["answer"]
        assert "AI整理词条" not in exported["answer"]
        assert not re.search(r"\[[^\]\n]*\.md\]", exported["answer"])
    bert = next(r for r in catalog["recordings"] if r["id"].startswith("H02"))
    assert "[MASK]" in bert["answer"]


def test_catalog_contains_only_allowlisted_presentation_fields():
    data = json.dumps(make_catalog(), ensure_ascii=False)
    for forbidden in ('"token"', '"api_key"', '"Authorization"', '"raw_output"',
                      '"request_body"', '"source_path"', ".env.local", "C:\\\\Users"):
        assert forbidden not in data
    assert "generation_failure" in data


def test_static_export_is_current_and_vendors_are_local():
    build(check=True)
    html = (SITE / "dist/index.html").read_text(encoding="utf-8")
    assert 'src="https://' not in html and 'href="https://' not in html
    assert 'id="query"' not in html
    assert 'id="composer"' not in html
    assert 'id="knowledge-query"' in html
    assert 'id="wiki-graph"' in html
    assert (SITE / "dist/vendor/katex.js").is_file()
    assert (SITE / "dist/vendor/marked.js").is_file()
    assert (SITE / "dist/vendor/purify.js").is_file()
    js = (SITE / "assets/app.js").read_text(encoding="utf-8")
    assert js.count("fetch(") == 1
    assert 'fetch("./catalog.json"' in js
    assert "api.deepseek.com" not in js


def test_source_change_fails_freshness_check(monkeypatch, tmp_path):
    import pytest

    import scripts.build_static_demo as builder

    monkeypatch.setattr(builder, "source_hashes", lambda: {"changed-ui": "new"})
    with pytest.raises(SystemExit, match="stale"):
        build(check=True)


def test_real_manifest_graph_and_reading_entries_are_exported():
    from frontend.demo_catalog import CASE_TOPICS, search_articles, wiki_articles

    catalog = make_catalog()
    articles = wiki_articles()
    by_id = {a["id"]: a for a in articles}
    assert len(by_id) == 36
    assert search_articles(articles, "GQA")[0]["id"] == "gqa"
    assert search_articles(articles, "MOCK-no-such-concept-123") == []
    assert "mqa" in by_id["gqa"]["related"]
    assert all(identifier in by_id for ids in CASE_TOPICS.values() for identifier in ids)
    assert all(r["wiki_ids"] for r in catalog["recordings"])
    assert all(a["aliases"] and isinstance(a["related"], list) for a in catalog["articles"])
    from scripts.build_static_demo import ROOT
    manifest = json.loads((ROOT / "knowledge/llm_wiki/manifest.json").read_text(encoding="utf-8"))
    statuses = {entry["article_id"]: entry["review_status"] for entry in manifest["articles"]}
    assert {a["id"]: a["review_status"] for a in catalog["articles"]} == statuses
    assert all(set(a) == {"id", "title", "aliases", "related", "text", "review_status", "sha256"} for a in catalog["articles"])


def test_archived_article_versions_are_compared_without_changing_evidence():
    from collections import Counter
    from frontend.citation_display import article_text
    from scripts.build_static_demo import ROOT

    raw = featured_recordings(load_recordings())
    catalog = make_catalog()
    statuses = Counter()
    for original, exported in zip(raw, catalog["recordings"], strict=True):
        original_result = original["result"]
        for source, item in zip(original_result["evidence"], exported["evidence"], strict=True):
            if source.get("source_kind") != "wiki_article":
                assert "wiki_version" not in item
                continue
            version = item["wiki_version"]
            assert item["locator"] == source["locator"]
            assert item["text"] == article_text(source["text"])
            assert version["archived_sha256"] == source["source_sha256"]
            current = (ROOT / "knowledge/llm_wiki" / item["locator"]).read_bytes()
            import hashlib
            assert version["current_sha256"] == hashlib.sha256(current).hexdigest()
            statuses[version["status"]] += 1
    assert statuses == {"changed": 8, "matching": 9}
    d07 = next(r for r in catalog["recordings"] if r["id"] == "D07-llm_wiki_graph")
    assert d07["evidence"][0]["wiki_version"]["status"] == "changed"
    assert d07["evidence"][1]["locator"] == "paged-kv.md"
    assert d07["evidence"][1]["wiki_version"]["status"] == "matching"


def test_article_version_missing_or_invalid_metadata_is_unknown():
    from scripts.build_static_demo import wiki_version

    current = {"id": "sample", "sha256": "a" * 64}
    articles = {"sample.md": current}
    source = {"source_kind": "wiki_article", "source_id": "wiki-article:sample",
              "locator": "sample.md", "source_sha256": "a" * 64}
    assert wiki_version(source, articles)["status"] == "matching"
    assert wiki_version({**source, "source_sha256": "b" * 64}, articles)["status"] == "changed"
    for value in (None, "", "a" * 63, "x" * 64, ["a"]):
        version = wiki_version({**source, "source_sha256": value}, articles)
        assert version["status"] == "unknown"
        assert version["archived_sha256"] is None
    for locator in ("../sample.md", "missing.md", None, ["sample.md"]):
        version = wiki_version({**source, "locator": locator}, articles)
        assert version["status"] == "unknown"
        assert version["article_id"] is None
    assert wiki_version({**source, "source_id": "wiki-article:other"}, articles)["status"] == "unknown"
    assert wiki_version(source, {"sample.md": {**current, "sha256": None}})["status"] == "unknown"
    assert wiki_version({**source, "source_kind": "pdf"}, articles) is None


def test_wiki_identity_and_dedicated_full_question_collection():
    html = (SITE / "assets/index.html").read_text(encoding="utf-8")
    js = (SITE / "assets/app.js").read_text(encoding="utf-8")
    assert '<b>Jev Agentic Wiki</b>' in html
    assert '<select id="question"' not in html
    assert 'id="examples-view"' in html and 'id="browse-examples"' in html
    assert 'id="answer-view"' in html
    assert 'el("p", "example-question", record.question)' in js
    assert 'switchView("examples")' in js
