"""Local execution preference; enabling never creates a live authorization."""

import json
from pathlib import Path

POLICY_PATH = Path(".local/agent_tasks/execution-policy.json")
_UNSPECIFIED = object()


def require_live_enabled(root, *, provider=_UNSPECIFIED, scoped_authorization=None):
    path = Path(root) / POLICY_PATH
    if not path.exists():
        return  # Existing scopes still require their separate finite permit.
    try:
        policy = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError("project_api_execution_policy_invalid") from error
    if not isinstance(policy, dict):
        raise ValueError("project_api_execution_policy_invalid")
    if policy.get("model_api_state") == "paused":
        raise ValueError("project_api_paused_explicit_resume_required")
    if policy.get("model_api_state") != "enabled":
        raise ValueError("project_api_execution_policy_invalid")
    allowed_provider = policy.get("permitted_model_provider")
    if allowed_provider is not None and not isinstance(allowed_provider, str):
        raise ValueError("project_api_provider_not_authorized")
    if allowed_provider is not None and provider is not _UNSPECIFIED and provider != allowed_provider:
        allowed_scope = policy.get("scoped_provider_authorization")
        if (not isinstance(scoped_authorization, dict)
                or set(scoped_authorization) != {"provider", "scope", "authorization_id", "plan_binding_sha256"}
                or any(not isinstance(value, str) or not value for value in scoped_authorization.values())
                or scoped_authorization["provider"] != provider
                or scoped_authorization != allowed_scope):
            raise ValueError("project_api_provider_not_authorized")
