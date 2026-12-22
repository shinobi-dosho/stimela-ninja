from pathlib import Path

import pytest
from pydantic import create_model

from shinobi import CasaTab, DatasetAccess, FITSAccess, FITSHDU, FITSImage, FITSTable, MSv2
from shinobi._lifecycle_route import LifecycleFamily, lifecycle_family, strict_route
from shinobi.datasets import DatasetKind
from shinobi.products import ProductFamily
from shinobi.steps.schema import Recipe, Scope, StepRef


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (DatasetKind.MEASUREMENT_SET_V2, LifecycleFamily.MSV2),
        (DatasetKind.FITS_IMAGE, LifecycleFamily.FITS),
        (DatasetKind.FITS_TABLE, LifecycleFamily.FITS),
        (DatasetKind.CASA_TABLE, None),
    ],
)
def test_lifecycle_family(kind, expected):
    assert lifecycle_family(kind) is expected


def _scope(name, *, inputs=None, outputs=None, **kwargs):
    return Scope(
        name=name,
        inputs_model=create_model("Inputs", **({"path": (inputs, ...)} if inputs is not None else {})),
        outputs_model=create_model("Outputs", **({"path": (outputs, ...)} if outputs is not None else {})),
        **kwargs,
    )


def _recipe(name, *children):
    return Recipe(
        name=name,
        inputs_model=create_model("Inputs"),
        outputs_model=create_model("Outputs"),
        steps=[StepRef(name=child.name, step=child) for child in children],
    )


@pytest.mark.parametrize(
    ("scope", "leaf_route", "tree_route"),
    [
        pytest.param(_scope("path", inputs=Path), None, None, id="ordinary-path"),
        pytest.param(_scope("ms", inputs=list[MSv2]), LifecycleFamily.MSV2, LifecycleFamily.MSV2, id="ms-list"),
        pytest.param(_scope("casa", inputs=CasaTab), LifecycleFamily.MSV2, LifecycleFamily.MSV2, id="casa-guard"),
        pytest.param(
            _scope("path", inputs=Path, dataset_accesses=[DatasetAccess(field="path", mode="read")]),
            LifecycleFamily.MSV2,
            LifecycleFamily.MSV2,
            id="explicit-path",
        ),
        pytest.param(_scope("image", outputs=FITSImage), LifecycleFamily.FITS, LifecycleFamily.FITS, id="fits-creator"),
        pytest.param(
            _scope("family", outputs=ProductFamily[FITSTable], fits_accesses=[FITSAccess(field="path", mode="read", hdu=FITSHDU(index=1))]),
            None,
            None,
            id="fits-product-selector",
        ),
        pytest.param(
            _scope("ms_with_products", inputs=MSv2, outputs=ProductFamily[FITSImage]),
            LifecycleFamily.MSV2,
            LifecycleFamily.MSV2,
            id="ms-with-fits-products",
        ),
        pytest.param(
            _recipe("outer", _recipe("inner", _scope("ms", inputs=MSv2))),
            None,
            LifecycleFamily.MSV2,
            id="nested-ms",
        ),
        pytest.param(
            _recipe("mixed", _scope("ms", inputs=MSv2), _recipe("inner", _scope("fits", inputs=FITSTable))),
            None,
            LifecycleFamily.FITS,
            id="mixed-fits-first",
        ),
    ],
)
def test_strict_route(scope, leaf_route, tree_route):
    assert strict_route(scope) is leaf_route
    assert strict_route(scope, recursive=True) is tree_route
