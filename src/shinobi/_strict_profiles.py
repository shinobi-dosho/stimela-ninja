"""Existing strict snapshot identities and their persisted recovery protocols."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

if TYPE_CHECKING:
    from shinobi.snapshots import StateIdentity


FITS_BYTE_PROFILE = "fits-file-bytes/v1"


@dataclass(frozen=True)
class CommitProtocol:
    field: str
    model: type[BaseModel]
    make_reference: Callable[..., dict[str, Any]]
    requires_reference: Callable[..., bool]
    committed_generation: Callable[..., Any]
    read_worker_oracle: Callable[..., Any]

    @property
    def rollback_field(self) -> str:
        return f"rollback_{self.field}"


@dataclass(frozen=True)
class StrictProfile:
    format_name: str
    identity: Callable[[Path], StateIdentity]
    address_key: Literal["dataset_address", "derived_address"] | None = None
    always_grouped: bool = False
    success_kind: str | None = None
    mutation_committed: Callable[..., bool] | None = None
    commit: CommitProtocol | None = None


def _msv2_identity(path: Path) -> StateIdentity:
    from shinobi.dataset_lifecycle import dataset_identity

    return dataset_identity(path, path.parent)


@cache
def strict_profiles() -> dict[str | None, StrictProfile]:
    # Lifecycle implementations import the snapshot and derived modules too.
    from shinobi import dataset_lifecycle, derived, fits_commit, fits_lifecycle

    # Keep module attribute lookup at call time, as before. The recovery
    # fault tests substitute the oracle after the mutation has started.

    return {
        None: StrictProfile(
            "MSv2",
            _msv2_identity,
            success_kind="dataset-lifecycle",
            mutation_committed=lambda *args, **kwargs: dataset_lifecycle.mutation_committed(*args, **kwargs),
        ),
        "regular-file/v1": StrictProfile("MSv2", lambda path: derived.regular_file_identity(path), address_key="derived_address"),
        FITS_BYTE_PROFILE: StrictProfile(
            "FITS",
            lambda path: fits_lifecycle.fits_file_identity(path),
            address_key="dataset_address",
            always_grouped=True,
            success_kind="fits-lifecycle",
            mutation_committed=lambda *args, **kwargs: fits_lifecycle.mutation_committed(*args, **kwargs),
            commit=CommitProtocol(
                field="fits_commit",
                model=fits_commit.FITSCommitReference,
                make_reference=lambda guard, plan: fits_commit.make_commit_reference(guard, plan),
                requires_reference=lambda marker: fits_lifecycle.committed_oracle_requires_reference(marker),
                committed_generation=lambda *args, **kwargs: fits_lifecycle.committed_generation(*args, **kwargs),
                read_worker_oracle=lambda *args, **kwargs: fits_commit.read_worker_oracle(*args, **kwargs),
            ),
        ),
    }


def strict_profile(name: str | None) -> StrictProfile | None:
    # A journal can contain malformed JSON values for this field.
    return strict_profiles().get(name) if name is None or isinstance(name, str) else None


def commit_protocols() -> Iterator[tuple[str | None, CommitProtocol]]:
    return ((name, profile.commit) for name, profile in strict_profiles().items() if profile.commit is not None)
