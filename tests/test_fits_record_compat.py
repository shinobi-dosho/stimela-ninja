"""FITS records captured on main at 27f6a0a before the profile registry change.

The local and worker FITS lifecycle tests produced the records. Absolute
machine paths were rebased to synthetic fixture paths before recording them.
"""

import json
from pathlib import Path
from uuid import UUID

import pytest

from shinobi.fits_commit import FITSCommitReference
from shinobi.fits_lifecycle import FITSLifecycleStore
from shinobi.offload.bundle import write_new
from shinobi.offload.records import AttemptRecord
from shinobi.offload.worker import ExecutionPlan
from shinobi.snapshots import ChainJournal


GOLDENS = Path(__file__).parent / "fixtures" / "fits_records"


def test_lifecycle_attempt_round_trip(tmp_path):
    fixture = GOLDENS / "lifecycle-attempt.json"
    record = FITSLifecycleStore(fixture).attempt()
    assert record.outcome == "committed"
    store = FITSLifecycleStore(tmp_path / fixture.name)
    store.create(record)
    assert store.path.read_bytes() == fixture.read_bytes()


def test_commit_reference_chain_round_trip(tmp_path):
    original = ChainJournal(GOLDENS)
    ((chain_id, chain),) = original.all_chains().items()
    assert chain.generation(chain.head).fits_commit is not None
    journal = ChainJournal(tmp_path)
    journal.update_chain(chain_id, lambda _: chain)
    assert journal.path.read_bytes() == original.path.read_bytes()


@pytest.mark.parametrize("version", [1, 2])
def test_commit_reference_round_trip(version):
    original = (GOLDENS / f"commit-reference-v{version}.json").read_bytes()
    reference = FITSCommitReference.model_validate_json(original)
    assert reference.profile == f"fits-commit-reference/v{version}"
    assert reference.model_dump_json(indent=2).encode() == original


def test_attempt_record_v5_round_trip(tmp_path):
    fixture = GOLDENS / "attempt-record-v5.json"
    original = fixture.read_bytes()
    data = json.loads(original)
    record = AttemptRecord.read(
        fixture,
        workflow_id=UUID(data["workflow_id"]),
        attempt_id=UUID(data["attempt_id"]),
        step_path=data["step_path"],
        bundle_digest=data["bundle_digest"],
    )
    assert record.schema_version == 5 and record.fits_lifecycle.outcome == "committed"
    assert record.write(tmp_path).read_bytes() == original


def test_execution_plan_v3_round_trip(tmp_path):
    fixture = GOLDENS / "execution-plan-v3.json"
    original = fixture.read_bytes()
    plan = ExecutionPlan.model_validate_json(original)
    assert plan.schema_version == 3 and plan.fits_lifecycle is not None
    assert write_new(tmp_path / fixture.name, plan).read_bytes() == original
