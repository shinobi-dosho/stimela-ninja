Quickstart
==========

This walkthrough builds a tiny two-step pipeline: image a measurement set with
`WSClean <https://wsclean.readthedocs.io/>`_, then make a mask from the
resulting image with `breizorro
<https://github.com/ratt-ru/breizorro>`_. It mirrors
``examples/simple_selfcal.py`` in the repository.

Define some cabs
----------------

A :class:`~shinobi.Cab` is a typed, backend-agnostic description of an atomic
task. Give it a ``name``, the ``command`` to run, an optional container
``image``, and pydantic models for its inputs and outputs.

.. code-block:: python

    from pathlib import Path

    from pydantic import BaseModel

    from shinobi import Cab, FITSImage, Recipe
    from shinobi.steps import ParamMeta
    from shinobi.loaders import build_model


    class ImageInputs(BaseModel):
        ms: Path = Path("obs.ms")
        prefix: str = "img"


    class PipelineInputs(ImageInputs):
        mask: Path = Path("mask.fits")


    class ImageOutputs(BaseModel):
        restored: FITSImage | None = None


    wsclean = Cab(
        name="wsclean",
        command="wsclean",
        image="quay.io/stimela/wsclean:latest",
        backend="native",
        inputs_model=ImageInputs,
        outputs_model=ImageOutputs,
        field_meta={"restored": ParamMeta(implicit="{prefix}-MFS-image.fits")},
    )

    breizorro = Cab(
        name="breizorro",
        command="breizorro",
        image="breizorro:latest",
        inputs_model=build_model(
            "MaskInputs",
            {
                "restored_image": ("FITSImage", True, None),
                "outfile": ("File", True, None),
            },
        ),
        outputs_model=build_model(
            "MaskOutputs", {"mask": ("FITSImage", True, None)}
        ),
        backend="native",
        field_meta={
            "restored_image": ParamMeta(nom_de_guerre="restored-image"),
            "mask": ParamMeta(implicit="{outfile}"),
        },
    )

You can hand-write the pydantic models, or build them from a compact
``{name: (dtype, required, default)}`` spec with
:func:`shinobi.loaders.build_model` (the same helper the YAML loaders use).
``FITSImage`` declares the restored image read by Breizorro and the mask it
creates. These direct input and output paths infer read and create access.
Running the FITS contract requires ``stimela-ninja[fits]`` and native WSClean
and Breizorro executables.

Run a single cab
----------------

You can run a cab directly; a function that only calls ``ctx.run()`` is not
needed. Dosho is installed with Shinobi; inspect its ready-made WSClean cab:

.. code-block:: console

    $ stimela-ninja run dosho.cabs:wsclean --help

``stimela-ninja run`` accepts ``module:attribute`` targets and derives the command's
options from the cab's input schema. The hand-defined ``wsclean`` above is
used in the recipe below to illustrate cab declaration and step wiring.

Compose a recipe
----------------

A :class:`~shinobi.Recipe` wires steps together. Use ``add_step`` with the
``recipe.inputs`` / ``recipe.outputs`` proxies to declare the data flow: each
proxy attribute is a reference that the engine resolves at run time.

.. code-block:: python

    selfcal = Recipe(
        name="selfcal",
        inputs_model=PipelineInputs,
        outputs_model=build_model("Out", {"mask": ("FITSImage", False, None)}),
    )
    selfcal.add_step("image", wsclean, ms=selfcal.inputs.ms, prefix=selfcal.inputs.prefix)
    selfcal.add_step(
        "mask",
        breizorro,
        restored_image=selfcal.outputs.image.restored,
        outfile=selfcal.inputs.mask,
    )
    selfcal.set_output("mask", selfcal.outputs.mask.mask)

Here ``selfcal.outputs.image.restored`` is the ``restored`` output of the step
named ``image`` -- wiring it into the ``mask`` step's ``restored_image`` input
creates the dependency edge between the two.
Save the code as ``myrecipe.py`` to run the recipe from the command line.

Preview the graph
-----------------

Before running anything, use ``--dryrun`` to see the execution graph the recipe
produces for a given set of inputs:

.. code-block:: console

    $ stimela-ninja run myrecipe.py:selfcal --ms data.ms --dryrun
          image
            │
            │
            ▼
          mask

    Wiring:
      mask: restored_image <- image.restored

``mask`` sits under ``image`` because it reads the image ``image`` writes; the
wiring line names the consumer input and the producer output. Literal paths
and filesystem access reasons are available with ``--dryrun --dryrun-details``.

Run the recipe
--------------

Drop ``--dryrun`` to execute it for real:

.. code-block:: console

    $ stimela-ninja run myrecipe.py:selfcal --ms data.ms

Where to next
-------------

* :doc:`concepts/cabs` -- defining cabs in Python or loading them from YAML.
* :doc:`concepts/steps` -- ``@shinobi.step`` vs ``@shinobi.pystep``.
* :doc:`concepts/recipes` -- wiring, the dependency graph, and how steps are
  scheduled.
* :doc:`concepts/backends` -- running natively, in containers, or on a cluster.
* :doc:`concepts/provenance` -- image pinning and reproducible run manifests.
* :doc:`offloading` -- compiling a recipe to Slurm and detaching.
