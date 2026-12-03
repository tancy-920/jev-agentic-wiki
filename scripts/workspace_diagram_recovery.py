"""Read host-published replacements for closed failed workbench attempts."""

import json
from urllib.parse import urlsplit
from uuid import UUID

from jev_rag.task_agent.live_candidate import file_hash
from scripts.task_workspace_acceptance import DIRECTORY, DiagramRun, _read_bound_bytes, selected_run


RECOVERY_INDEX = ".local/agent_p5/workspace-diagram-recoveries.json"
RECOVERY_FILES = ".local/agent_p5/workspace-diagram-recoveries"


def load_recoveries(root):
    try:
        value = json.loads((root / RECOVERY_INDEX).read_bytes())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def recover_diagram(root, bundle_id, registration, receipt_path, failed, entry):
    """Keep failed model receipts intact while serving a separately verified result."""
    if not isinstance(entry, dict) or failed.summary["status"] != "failed":
        return failed
    try:
        if (entry["plan_sha256"] != registration["plan_sha256"]
                or entry["failed_receipt_sha256"] != file_hash(receipt_path)):
            return failed
        references = entry["references"]
        if not isinstance(references, list) or not 1 <= len(references) <= 6:
            return failed
        for source in references:
            url = urlsplit(source["url"])
            if url.scheme != "https" or not url.hostname or url.username is not None or url.password is not None:
                return failed
            if not isinstance(source["title"], str) or not source["title"].strip():
                return failed
        origin = entry["origin"]
        notes = entry.get("notes", [])
        if not isinstance(notes, list) or len(notes) > 6 or any(not isinstance(note, str) for note in notes):
            return failed
        if origin == "verified_history":
            run = selected_run(root, str(UUID(entry["source_receipt_id"])))
            if run.summary["status"] != "delivered" or run.summary.get("mode") != "LIVE":
                return failed
            artifacts, files = run.summary["artifacts"], run.files
        elif origin == "local_originals":
            packet = root / DIRECTORY / str(UUID(bundle_id)) / "packet.json"
            if not packet.resolve().is_relative_to(root.resolve()) or file_hash(packet) != entry["packet_sha256"]:
                return failed
            records = entry["files"]
            if not isinstance(records, list) or len(records) != 2:
                return failed
            directory = root / RECOVERY_FILES / str(UUID(bundle_id))
            artifacts = [str(UUID(item["id"])) for item in records]
            files = {identifier: _read_bound_bytes(root, directory / f"{identifier}.svg", item["sha256"])
                     for identifier, item in zip(artifacts, records, strict=True)}
        else:
            return failed
        if len(artifacts) != 2 or len(files) != 2 or set(artifacts) != files.keys():
            return failed
        return DiagramRun({
            "status": "delivered", "goal": failed.summary["goal"], "mode": "LOCAL",
            "delivery_origin": origin, "artifacts": artifacts, "delivery_references": references,
            "delivery_notes": notes, "real_provider_calls": 0,
            "previous_failure": {"receipt_id": registration["authorization_id"],
                                 "category": failed.summary.get("failure_category"),
                                 "original_calls": failed.summary.get("real_provider_calls")},
            **({"source_receipt_id": entry["source_receipt_id"]} if origin == "verified_history" else {}),
        }, files)
    except (OSError, ValueError, AttributeError, KeyError, TypeError, StopIteration):
        return failed
