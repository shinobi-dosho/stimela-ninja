"""Dependency-light pysteps used by the physical M1 Slurm acceptance probe."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel


class Product(BaseModel):
    product: Path


# The destination is a declared input (a pystep ``write_paths`` field) rather
# than a name chosen inside the function: the worker compiler must know every
# path a step writes before it submits anything.


def image_step(source: Path, product: Path) -> Product:
    product.write_text(source.read_text() + " image")
    return Product(product=product)


def venv_step(source: Path, product: Path) -> Product:
    import venvonlypkg

    product.write_text(source.read_text() + f" venv={venvonlypkg.MAGIC}")
    return Product(product=product)
