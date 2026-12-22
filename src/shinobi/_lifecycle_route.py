"""Internal routing for strict dataset execution."""

from enum import StrEnum
from typing import Any

from shinobi.datasets import DatasetKind


class LifecycleFamily(StrEnum):
    MSV2 = "msv2"
    FITS = "fits"

    @property
    def format_name(self) -> str:
        return "FITS" if self is LifecycleFamily.FITS else "MSv2"


def lifecycle_family(kind: DatasetKind) -> LifecycleFamily | None:
    """Map dataset declarations to their supported execution family."""
    if kind is DatasetKind.MEASUREMENT_SET_V2:
        return LifecycleFamily.MSV2
    if kind in (DatasetKind.FITS_IMAGE, DatasetKind.FITS_TABLE):
        return LifecycleFamily.FITS
    return None


def strict_route(scope: Any, *, recursive: bool = False) -> LifecycleFamily | None:
    """Select the route from declarations, optionally across the scope tree.

    FITS product selectors do not carry lifecycle authority. The legacy MSv2
    route also handles explicit accesses on Path and refuses unsupported CASA
    declarations. Callers enforce their own mixed-contract restrictions.
    """
    from shinobi.dataset_access import scope_has_dataset_contract, scope_tree_has_dataset_contract
    from shinobi.fits_access import scope_has_fits_contract, scope_tree_has_fits_contract

    has_fits = scope_tree_has_fits_contract if recursive else scope_has_fits_contract
    if has_fits(scope):
        return LifecycleFamily.FITS
    has_dataset = scope_tree_has_dataset_contract if recursive else scope_has_dataset_contract
    if has_dataset(scope):
        return LifecycleFamily.MSV2
    return None


def has_strict_contract(scope: Any, *, recursive: bool = False) -> bool:
    """Check for any strict contract in the legacy MS-first validation order."""
    from shinobi.dataset_access import scope_has_dataset_contract, scope_tree_has_dataset_contract
    from shinobi.fits_access import scope_has_fits_contract, scope_tree_has_fits_contract

    if recursive:
        return scope_tree_has_dataset_contract(scope) or scope_tree_has_fits_contract(scope)
    return scope_has_dataset_contract(scope) or scope_has_fits_contract(scope)
