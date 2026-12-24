"""The step model: `Scope` (definition), `ExecContext` (execution state),
`Cab`/`Recipe` (atomic/composite), `StepRef` (binding), and the
`@shinobi.step` decorator. See the module docstrings and the design plan.
"""

from __future__ import annotations

from shinobi.steps.decorator import step
from shinobi.steps.dispatch import (
    ExecContext,
    get_step_backend,
    register_step_backend,
)
from shinobi.steps.pyfunc import pystep
from shinobi.steps.schema import (
    Cab,
    InputRef,
    LoopIteration,
    LoopRef,
    Mutability,
    OutputRef,
    ParamMeta,
    ParamPattern,
    ParamSegment,
    Policies,
    Recipe,
    ScatterSpec,
    SlurmPlacement,
    Scope,
    StepRef,
    path_fields,
)
from shinobi.datasets import CasaTab, CasaTable, MSv2, MSv4, MeasurementSetV2, MeasurementSetV4
from shinobi.dataset_access import (
    DatasetAccess,
    DatasetColumns,
    DatasetFallback,
    DatasetMode,
    DatasetSelection,
    DatasetTable,
    ResolvedDatasetAccess,
)

__all__ = [
    "Cab",
    "CasaTable",
    "CasaTab",
    "MSv2",
    "MSv4",
    "DatasetAccess",
    "DatasetColumns",
    "DatasetFallback",
    "DatasetMode",
    "DatasetSelection",
    "DatasetTable",
    "ExecContext",
    "InputRef",
    "LoopIteration",
    "LoopRef",
    "Mutability",
    "MeasurementSetV2",
    "MeasurementSetV4",
    "OutputRef",
    "ParamMeta",
    "ParamPattern",
    "ParamSegment",
    "Policies",
    "Recipe",
    "ResolvedDatasetAccess",
    "ScatterSpec",
    "SlurmPlacement",
    "Scope",
    "StepRef",
    "get_step_backend",
    "path_fields",
    "pystep",
    "register_step_backend",
    "step",
]

from shinobi.datasets import FITSImage, FITSTable
from shinobi.fits import FITSHDU, FITSDescriptor, FITSStatus, FITSInspectionLimits, inspect_fits, inspect_fits_image, inspect_fits_table
from shinobi.fits_access import FITSAccess

__all__ += ["FITSImage", "FITSTable", "FITSHDU", "FITSAccess", "FITSDescriptor", "FITSStatus", "FITSInspectionLimits", "inspect_fits", "inspect_fits_image", "inspect_fits_table"]
