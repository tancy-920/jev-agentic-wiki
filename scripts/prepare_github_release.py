"""Prepare an allowlisted source release, without history, secrets or API calls."""
import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ["build_static_demo.py", "benchmark_live_app.py", "answer_text_coverage_candidate.py",
           "prepare_local_workspace.py", "prepare_github_release.py"]
TESTS = ["conftest.py", "test_desktop_model_settings.py", "test_static_demo.py", "test_math_display.py", "test_offline_simulation.py",
         "test_session_recovery.py", "test_answer_gaps.py", "test_article_repairs.py", "test_dependency_scope.py", "test_semantic_scope.py", "test_quantity_scope.py", "test_chat_agent.py", "test_anthropic_transport.py", "test_provider_runtime.py"]


WORKSPACE_SCRIPTS = [
    "benchmark_live_kv_metadata.py",
    "benchmark_live_public_qa.py",
    "benchmark_live_task_agent.py",
    "benchmark_live_task_generation.py",
    "benchmark_live_task_loop.py",
    "benchmark_live_task_verifier.py",
    "open_diagram_evidence.py",
    "open_task_workspace.py",
    "prepare_sub2api_public_diagrams.py",
    "prepare_task_product_review.py",
    "read_wiki_graph_pdf.py",
    "read_wiki_graph_word.py",
    "recognize_wiki_graph_local.py",
    "recognize_wiki_graph_photo.ps1",
    "replay_kv_candidates_offline.py",
    "run_task_workspace.py",
    "run_wiki_graph_workspace.py",
    "task_diagram_preview.py",
    "task_product_cases.py",
    "task_wiki_maintenance_probe.py",
    "task_workspace_acceptance.py",
    "task_workspace_benchmark.py",
    "task_workspace_diagram_pilot.py",
    "task_workspace_public_runs.py",
    "workspace_diagram_recovery.py",
    "workspace_model_benchmark.py",
    "workspace_model_product.py",
]
WORKSPACE_ASSETS = [
    "build.mjs",
    "formula.bundle.js",
    "formula.mjs",
    "map.bundle.js",
    "map.theme.css",
    "markdown.mjs",
    "package-lock.json",
    "package.json",
    "svg.mjs",
    "theme.mjs",
    "THIRD-PARTY-LICENSES.txt",
    "view.mjs",
]
WORKSPACE_TESTS = [
    "test_task_agent_ledger.py",
    "test_task_service.py",
    "test_task_mechanisms.py",
    "test_wiki_graph_import.py",
    "test_wiki_graph_pdf.py",
    "test_wiki_graph_word.py",
]

# Keep provider binding checks while omitting the developer machine's gateway.
WORKSPACE_GATEWAY = {
    "scripts/benchmark_live_public_qa.py": rb'"base_url": "(https://[^"/]+)"',
    "scripts/benchmark_live_task_loop.py": rb'"sub2api-domestic", "deepseek-v4-flash", "(https://[^"/]+)"',
    "scripts/task_workspace_acceptance.py": rb'"base_url": "(https://[^"/]+)"',
    "scripts/task_workspace_benchmark.py": rb'"base_url": "(https://[^"/]+)"',
    "scripts/workspace_model_benchmark.py": rb'"base_url": "(https://[^"/]+)"',
    "src/jev_rag/llm/adapter.py": rb'config\.base_url\.rstrip\("/"\) != "(https://[^"/]+)"',
    "src/jev_rag/task_agent/live_candidate.py": rb'"base_url": "(https://[^"/]+)", "api_format": "responses"',
}


def publication_files():
    files = {ROOT / name for name in ["README.md", "LICENSE", "PUBLICATION.md", "pyproject.toml",
        ".env.example", ".gitignore", ".gitattributes", ".streamlit/config.toml",
        "configs/base.yaml", "configs/transformer.yaml", "configs/transformer.example.yaml",
        "configs/native-messages.example.yaml", "experiments/__init__.py",
        "experiments/ablation.py", ".github/workflows/wiki-graph-experiments.yml",
        ".github/workflows/static-demo.yml", ".github/workflows/application-offline.yml", "hosted-demo/package.json",
        "hosted-demo/package-lock.json", "hosted-demo/.gitignore", "hosted-demo/README.md"]}
    # Only reviewed captures of public examples and synthetic Android documents.
    files.update(ROOT / "showcase" / name for name in (
        "wiki-tour.gif", "android-document.png", "android-outline.png", "android-compare.png",
    ))
    files.update(ROOT / "scripts" / name for name in (*SCRIPTS, *WORKSPACE_SCRIPTS))
    files.update(ROOT / "tests" / name for name in (*TESTS, *WORKSPACE_TESTS))
    files.update(ROOT / "frontend/mindmap" / name for name in WORKSPACE_ASSETS)
    for directory, suffixes in [("src", {".py"}), ("frontend", {".py", ".css", ".html", ".js"}),
                                ("frontend/fixtures", {".json", ".sha256"}),
                                ("knowledge/llm_wiki", {".md", ".json"})]:
        files.update(p for p in (ROOT / directory).rglob("*") if p.is_file() and p.suffix in suffixes
                     and not {"node_modules", "mindmap"} & set(p.relative_to(ROOT).parts))
    files.update(p for p in (ROOT / "hosted-demo/assets").rglob("*") if p.is_file())
    artifact = ROOT / "experiments/wiki_graph_value"
    manifest = json.loads((artifact / "MANIFEST.json").read_text("utf8"))
    files.update(artifact / rel for rel in [*manifest["files"], "MANIFEST.json"])
    return sorted(files)


def public_content(path):
    """Never copy this machine's chosen gateway into the public default profile."""
    if path == ROOT / "configs/transformer.yaml":
        path = ROOT / "configs/transformer.example.yaml"
    data = path.read_bytes()
    pattern = WORKSPACE_GATEWAY.get(path.relative_to(ROOT).as_posix())
    if pattern:
        matches = list(re.finditer(pattern, data))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one local gateway binding in {path.name}")
        start, end = matches[0].span(1)
        data = data[:start] + b"https://sub2api.example.invalid" + data[end:]
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "release/github-ready")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--zip", action="store_true", help="Optionally create a ZIP; directory export is sufficient.")
    args = parser.parse_args()
    files = publication_files()
    sys.path.insert(0, str(ROOT / "experiments/wiki_graph_value"))
    from reproduce import verify

    verify()
    blocked = re.compile(rb"(?:sk-[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")
    hashes = {}
    for path in files:
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError("Missing or unsafe public input: " + str(path))
        if path.suffix.lower() in {".pdf", ".pt", ".safetensors", ".sqlite", ".log"}:
            raise ValueError("Private/heavy artifact blocked")
        if path.name.startswith(".env") and path.name != ".env.example":
            raise ValueError("Credential file blocked")
        data = public_content(path)
        if blocked.search(data):
            raise ValueError("Credential-shaped data blocked: " + path.relative_to(ROOT).as_posix())
        hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(data).hexdigest()
    destination = args.output.resolve()
    if destination == ROOT or not destination.is_relative_to(ROOT / "release"):
        raise ValueError("Publish only into a dedicated release subdirectory")
    if destination.exists():
        unexpected = [p.relative_to(destination).as_posix() for p in destination.rglob("*")
                      if p.is_file() and p.relative_to(destination).as_posix() not in hashes
                      and p.name != "PUBLICATION_MANIFEST.json"]
        if unexpected:
            raise ValueError("Use a fresh release directory; unexpected files: " + str(unexpected[:5]))
    if args.check:
        for rel, expected in hashes.items():
            path = destination / rel
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Stale or missing release file: " + rel)
        stored = json.loads((destination / "PUBLICATION_MANIFEST.json").read_text("utf8"))
        if stored.get("files") != hashes:
            raise ValueError("Stale publication manifest")
        print(json.dumps({"checked_files": len(hashes), "provider_calls": 0,
                          "public_config_source": "configs/transformer.example.yaml"}))
        return
    for path in files:
        target = destination / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(public_content(path))
    manifest = dict(schema=1, purpose="Curated GitHub source release", provider_calls=0,
                    algorithm="sha256-exact-bytes", files=hashes,
                    configuration_sources={"configs/transformer.yaml": "configs/transformer.example.yaml"},
                    exclusions=["credentials", "private grants", "local logs", "intermediate reports",
                        "unrelated historical runners", "downloaded PDFs", "model weights", "vector indexes",
                        "node_modules", "virtual environments", "Git history"])
    (destination / "PUBLICATION_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf8")
    archive = None
    if args.zip:
        archive = ROOT / "release/jev-agentic-wiki-github-ready.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for rel in [*hashes, "PUBLICATION_MANIFEST.json"]:
                z.write(destination / rel, "jev-agentic-wiki/" + rel)
    print(json.dumps({"directory": str(destination), "files": len(hashes) + 1,
                      "archive": str(archive) if archive else None,
                      "public_config_source": "configs/transformer.example.yaml",
                      "provider_calls": 0}, indent=2))


if __name__ == "__main__":
    main()
