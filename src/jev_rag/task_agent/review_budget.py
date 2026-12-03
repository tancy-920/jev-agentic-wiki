"""Request-count planning shared by the diagram workflow and offline replay."""

from math import ceil

PREFERRED_BATCH = 5
MAX_BATCH = 8
PUBLIC_FLOW_MAX_BATCH = 12
SOURCE_REVIEW_SIX_WIRE = "source-six-bound-quotes-v2"


def plan_review(target_count, *, remaining_calls, audit_calls, format_available, preferred_batch=PREFERRED_BATCH,
                max_batch=MAX_BATCH):
    """Reserve whole-answer, audit and format calls before planning source review."""
    if target_count < 1:
        raise ValueError("diagram_review_requires_targets")
    if (max_batch not in {MAX_BATCH, PUBLIC_FLOW_MAX_BATCH} or type(preferred_batch) is not int
            or not PREFERRED_BATCH <= preferred_batch <= max_batch):
        raise ValueError("diagram_review_invalid_preferred_batch")
    source_calls = remaining_calls - 1 - audit_calls - int(format_available)
    if source_calls < 1:
        raise ValueError("diagram_review_budget_insufficient_for_checks_and_final")
    batch_size = max(preferred_batch, ceil(target_count / source_calls))
    if batch_size > max_batch:
        raise ValueError("diagram_review_budget_insufficient_for_checks_and_final")
    return batch_size


def plan_source_resume(target_count, *, original_review_calls, completed_batches, audit_calls):
    """Keep the original source batches and reserve one spent call for the interruption."""
    batch_size = plan_review(target_count, remaining_calls=original_review_calls, audit_calls=audit_calls,
                             format_available=False)
    remaining = ceil(target_count / batch_size) - completed_batches + 1 + audit_calls
    if (remaining <= 1 + audit_calls or remaining + completed_batches + 1 > original_review_calls
            or plan_review(target_count, remaining_calls=remaining + completed_batches, audit_calls=audit_calls,
                           format_available=False) != batch_size):
        raise ValueError("saved_diagram_source_review_budget_or_batches_changed")
    return batch_size, remaining
