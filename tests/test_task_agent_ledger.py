"""MOCK task limits: restart, isolation, cancellation and conservative accounting."""

from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError

from jev_rag.agent.contracts import ProviderError
from jev_rag.task_agent.contracts import AgentChoice, TaskLimits
from jev_rag.task_agent.ledger import TaskLedger


def task(ledger, **limits):
    row = ledger.create(owner_id="MOCK-owner", goal="MOCK task", source_binding="MOCK-hash",
                        limits=TaskLimits(model_calls=3, **limits))
    ledger.start(row.task_id, row.owner_id, row.source_binding)
    return row


def test_restart_never_replenishes_shared_specialist_counters(tmp_path):
    path = tmp_path / "tasks.sqlite3"
    ledger = TaskLedger(path)
    row = task(ledger)
    for kind in ["iterations", "retrievals", "retrievals", "repairs", "model_calls"]:
        ledger.consume(row.task_id, row.owner_id, kind)
    restored = TaskLedger(path)
    restored.interrupt_running()
    current = restored.read(row.task_id, row.owner_id)
    assert current.status == "interrupted" and current.retrievals == 2
    with pytest.raises(ProviderError, match="explicit_task_resume_required"):
        restored.resume(row.task_id, row.owner_id, source_binding="MOCK-hash")
    with pytest.raises(ProviderError, match="binding_changed"):
        restored.resume(row.task_id, row.owner_id, explicit=True, source_binding="MOCK-drift")
    restored.resume(row.task_id, row.owner_id, explicit=True, source_binding="MOCK-hash")
    restored.start(row.task_id, row.owner_id, "MOCK-hash")
    for exhausted in ["retrievals", "repairs"]:
        with pytest.raises(ProviderError, match=exhausted + "_exhausted"):
            restored.consume(row.task_id, row.owner_id, exhausted)
    assert restored.read(row.task_id, row.owner_id).model_calls == 1


def test_parallel_reservations_cannot_overspend_or_reset(tmp_path):
    ledger = TaskLedger(tmp_path / "tasks.sqlite3")
    row = task(ledger)

    def reserve(_):
        try:
            # Separate connections/instances also share the same transaction guard.
            TaskLedger(ledger.path).consume(row.task_id, row.owner_id, "model_calls")
            return True
        except ProviderError:
            return False

    with ThreadPoolExecutor(max_workers=6) as executor:
        assert sum(executor.map(reserve, range(12))) == 3
    assert ledger.read(row.task_id, row.owner_id).model_calls == 3


def test_verification_format_reservation_is_atomic_persistent_and_separate(tmp_path):
    ledger = TaskLedger(tmp_path / "tasks.sqlite3")
    row = task(ledger)

    def reserve(_):
        return TaskLedger(ledger.path).reserve_verification_format_repair(row.task_id, row.owner_id)

    with ThreadPoolExecutor(max_workers=6) as executor:
        assert sum(executor.map(reserve, range(12))) == 1
    restored = TaskLedger(ledger.path)
    assert not restored.reserve_verification_format_repair(row.task_id, row.owner_id)
    assert restored.read(row.task_id, row.owner_id).repairs == 0
    restored.consume(row.task_id, row.owner_id, "repairs")
    assert restored.read(row.task_id, row.owner_id).repairs == 1
    restored.cancel(row.task_id, row.owner_id)
    with pytest.raises(ProviderError, match="user_cancelled"):
        restored.reserve_verification_format_repair(row.task_id, row.owner_id)


def test_cancel_preserves_inflight_receipt_without_new_work(tmp_path):
    ledger = TaskLedger(tmp_path / "tasks.sqlite3")
    row = task(ledger)
    ledger.consume(row.task_id, row.owner_id, "model_calls")
    ledger.cancel(row.task_id, row.owner_id)
    ledger.record_call(row.task_id, row.owner_id,
                       {"mode": "MOCK", "status": "completed", "estimated_cost_usd": None})
    ledger.finish(row.task_id, row.owner_id, status="completed", answer="MOCK late result")
    current = ledger.read(row.task_id, row.owner_id)
    assert current.status == "cancelled" and current.answer is None and current.model_calls == 1
    with pytest.raises(ProviderError, match="user_cancelled"):
        ledger.consume(row.task_id, row.owner_id, "model_calls")
    with pytest.raises(KeyError, match="task_not_found"):
        ledger.events(row.task_id, "MOCK-other-owner")
    assert ledger.events(row.task_id, row.owner_id)[-1]["data"]["estimated_cost_usd"] is None


@pytest.mark.parametrize("limits", [{"iterations": 6}, {"retrievals": 3}, {"repairs": 2},
                                   {"model_calls": True}, {"model_calls": 0}])
def test_host_limit_contract_rejects_unsafe_values(limits):
    with pytest.raises(ValidationError):
        TaskLimits.model_validate({"model_calls": 5} | limits)


@pytest.mark.parametrize("choice", [
    {"kind": "tool", "tool": None, "answer": "MOCK"},
    {"kind": "final", "tool": {"name": "shell", "arguments": {}}, "answer": "MOCK"},
    {"kind": "final", "tool": None, "answer": "MOCK", "approved": True},
])
def test_model_cannot_mix_execution_and_delivery_or_assert_authority(choice):
    with pytest.raises(ValidationError):
        AgentChoice.model_validate(choice)
