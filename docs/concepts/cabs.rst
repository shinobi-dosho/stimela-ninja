Cabs
====

A :class:`~shinobi.Cab` is a typed, backend-agnostic description of an atomic
task -- a single command with an inputs/outputs schema and *policies* for
turning parameters into a CLI invocation. It is the fundamental unit of work: a
recipe is just cabs (and other steps) wired together.

Dosho owns parameter schema generation, the common policy and metadata models,
and validated-parameter-to-argv formatting. Shinobi supplies framework types
and validates their declarations before constructing the executable ``Cab``.
The existing ``shinobi.steps`` metadata imports remain supported: ``Policies``
is shared with Dosho, while ``ParamMeta``, ``ParamPattern`` and ``ParamSegment``
extend Dosho models with typed framework contracts. Continue to use these
Shinobi types when declaring product families. See :doc:`../design_cab_boundary`.

Defining a cab in Python
-------------------------

A cab needs a ``name``, the ``command`` to run, and pydantic models describing
its inputs and outputs. An optional ``image`` names the container the command
lives in (used by the container/cluster backends).

.. code-block:: python

    from pathlib import Path

    from pydantic import BaseModel

    from shinobi import Cab
    from shinobi.steps import ParamMeta


    class ImageInputs(BaseModel):
        ms: Path = Path("obs.ms")
        prefix: str = "img"


    class ImageOutputs(BaseModel):
        restored: Path | None = None


    wsclean = Cab(
        name="wsclean",
        command="wsclean",
        image="quay.io/stimela/wsclean:latest",
        inputs_model=ImageInputs,
        outputs_model=ImageOutputs,
        field_meta={
            "restored": ParamMeta(implicit="{prefix}-MFS-image.fits")
        },
    )

Fields with a default are optional; fields without one are required. The dtype
comes from the type hint.

Building models from a compact spec
-----------------------------------

Hand-writing a pydantic model per cab is verbose. The same helper the YAML
loaders use, :func:`shinobi.loaders.build_model`, builds one from a
``{name: (dtype, required, default)}`` mapping:

.. code-block:: python

    from shinobi.loaders import build_model

    inputs = build_model("MaskInputs", {"restored_image": ("File", True, None)})
    outputs = build_model("MaskOutputs", {"mask": ("File", False, None)})

This Shinobi adapter delegates model generation to Dosho and supplies trusted
framework dtype bindings. For plain configuration schemas,
``dosho.validation.build_model`` is available without importing Shinobi.
Use the Shinobi helper for ``MSv2``, ``FITSImage`` and product-family dtypes.

``File`` and ``MS`` map to path annotations, which container and cluster
backends inspect to decide which paths to bind-mount. ``MSv2`` additionally
declares a strict dataset contract; ``MS`` remains path-only.

.. _declaring-where-a-tool-writes:

Declaring where a tool writes
-----------------------------

Many tools name their output *family* with a single stem parameter -- wsclean's
``prefix``, ddfacet's ``Output-Name`` -- from which they derive a dozen actual
files. Declare that stem as a plain ``str``, not as a ``File``: a path dtype
would be rewritten to an absolute workspace path when the step runs
:doc:`sandboxed <sandbox>`, and the tool would then write its family outside
the sandbox where harvest cannot see it.

That leaves the *outputs* side to say where the products land, and it must say
so, because nothing else can:

.. code-block:: python

    wsclean = Cab(
        name="wsclean",
        command="wsclean",
        image="quay.io/stimela/wsclean:latest",
        inputs_model=build_model("In", {"prefix": ("str", True, None)}),
        outputs_model=build_model("Out", {"restored_image": ("File", False, None)}),
        field_meta={"restored_image": ParamMeta(implicit="{prefix}-MFS-image.fits")},
        harvest=["{prefix}-*.fits"],  # the rest of the family
    )

An implicit path is still the public output value when an optional product is
absent. With caching enabled, the successful run records only existing optional
outputs and concrete harvest members. For example, a WSClean channel image
family can be reused even when its optional MFS filename was not written;
removing one recorded channel image reruns the cab. Required path fields still
require every non-null member to exist before a cache hit.

Not everything a tool writes is a product, though. A cache tree, a scratch
directory, a tool logfile: those must be *writable* -- so the container
backends have to mount them -- but they must not follow the products back out
of a sandbox into the caller's workspace. Declare those with ``scratch``,
which has the same shape as ``harvest`` and the opposite effect on rescue:

.. code-block:: python

    ddfacet = Cab(
        ...,
        harvest=["{output_name}.*"],       # products: mounted, and rescued
        scratch=["{cache_dir}/*"],         # cache: mounted, never rescued
    )

An ``implicit`` template on a ``File``-dtype output, or a ``harvest`` or
``scratch`` glob, is what tells shinobi that ``prefix`` names a write target.
All three are resolved against the step's own inputs *before* the run, and
drive real behaviour: subprocess execution pre-creates the directories they
imply (absolute or relative, with or without a sandbox), and
the container backends bind-mount them so a write outside the working
directory reaches the host instead of dying inside the container. A cab that
declares none of them is taken at its word -- a bare ``str`` stem is just a string, and a value pointing somewhere no
declaration mentions gets no mount.

Turning parameters into argv
----------------------------

How a cab's parameters become command-line arguments is controlled by its
``policies`` and per-field ``field_meta``. For example, mark a parameter as
positional (passed as a bare argument rather than ``--flag value``) with a
:class:`~shinobi.steps.schema.ParamMeta`:

.. code-block:: python

    from shinobi.steps import ParamMeta

    touch = Cab(
        name="make",
        command="/bin/touch",
        inputs_model=build_model("TouchInputs", {"out": ("File", True, None)}),
        outputs_model=build_model("PathOutputs", {"out": ("File", False, None)}),
        field_meta={"out": ParamMeta(positional=True)},
    )

Positional args come after every flagged/pattern-matched arg, in
field-declaration order -- the right spot for tools that take flags then a
trailing bare value (e.g. simms' ``ms``). Some tools instead only recognise a
positional as their very first argument (``argv[1]``), never as a trailing
leftover -- CubiCal and killMS both only look at ``sys.argv[1]`` for a parset
file. For those, use ``ParamMeta(positional_head=True)`` instead: it emits
the value as a bare argument *before* every flag. Head and tail positionals
can be mixed on the same cab; each group keeps its own field-declaration
order.

See :class:`shinobi.Cab` and :class:`shinobi.steps.schema.Policies` in the
:doc:`API reference <../api/index>` for the full set of knobs (prefixes,
repeat policies, ``nom_de_guerre`` renaming, input patterns, and output
wranglers).

Policy and field metadata reference
-----------------------------------

The cab-level :class:`~shinobi.steps.schema.Policies` object controls the
common spelling shared by all arguments. Its defaults produce
``--name value`` and comma-join lists. The less common forms are explicit:

* ``prefix`` and ``replace`` transform flag names;
* ``key_value=True`` produces one ``name=value`` token;
* ``repeat="[]"`` formats a list as ``[a,b]``, while ``list_sep`` selects the
  ordinary join string;
* ``repeat_list=True`` repeats the flag for each list item;
* ``explicit_true`` / ``explicit_false`` decide whether booleans carry value
  tokens, and ``true_token`` / ``false_token`` choose their exact spelling.

Per-field :class:`~shinobi.steps.schema.ParamMeta` then handles exceptions:
``nom_de_guerre`` selects the tool-facing name, ``positional`` and
``positional_head`` remove the flag, and ``repeat_as_tokens`` emits a list as
separate values after one flag. ``implicit`` supplies a cab-owned input or a
predictable output value. ``writable=False`` protects a path input at the
filesystem mount, while ``write_path=True`` identifies an input that names a
product rather than caller-owned data. ``choices`` and ``abbreviation`` are
normally populated by loaders; choices are real pydantic ``Literal``
validation, not help text alone.

``write_path`` is limited to literal input fields. Dynamic pattern attrs are
rejected because shinobi cannot statically tie an open-ended input name to the
output, harvest or scratch declaration that makes its product durable.

Dynamic parameter names
-----------------------

Some tools derive parameter names from another input. QuartiCal, for example,
lets ``solver.terms=[K,G]`` make ``K.type``, ``G.type``, and each term's
interval fields valid. A static model cannot enumerate names whose first
segment is caller-selected. ``input_patterns`` declares that family while the
input model uses pydantic ``extra="allow"``:

.. code-block:: python

    from pathlib import Path

    from pydantic import BaseModel, ConfigDict

    from shinobi.steps import ParamMeta, ParamPattern, ParamSegment


    class QuarticalInputs(BaseModel):
        model_config = ConfigDict(extra="allow")
        input_ms: Path


    quartical = Cab(
        ...,
        inputs_model=QuarticalInputs,
        input_patterns=[
            ParamPattern(
                separator=".",
                segments=[
                    ParamSegment(regex=r".+?"),
                    ParamSegment(
                        attrs={
                            "type": ParamMeta(),
                            "time_interval": ParamMeta(dtype="int"),
                            "load_from": ParamMeta(
                                dtype="Directory", writable=False
                            ),
                        }
                    ),
                ],
            )
        ],
    )

A match is anchored across every segment. Attribute names are literal and may
contain the separator themselves; use a lazy regex (``.+?``) for an open
segment so the longest applicable attribute wins. Matched extras are emitted
by :func:`shinobi.policies.build_argv`; unmatched extras are retained by the
pydantic model but are not passed to the command.

``output_patterns`` is the output-side analogue used to validate references to
dynamically named products, such as WSClean's ``dirty.per-band`` family. It
does not populate arbitrary fields on ``outputs_model`` after execution: use a
literal output field, an ``implicit`` value, or a wrangler when the concrete
value must appear on :class:`~shinobi.results.StepResult`; use ``harvest`` for
a dynamically named file family that must survive sandboxing.

Output values and wranglers
---------------------------

Cab output fields are filled from wranglers, pass-through inputs, reserved run
fields, implicit templates, or model defaults in a documented priority order.
See :doc:`results` for a complete example and the
``PARSE_OUTPUT:<group>:<type>`` action.

Loading cabs from YAML
----------------------

You do not have to define cabs in Python. Static `cult-cargo
<https://github.com/caracal-pipeline/cult-cargo>`_ YAML can use the compatibility
loader, subject to its documented limits: ``dynamic_schema`` is never executed
and only binary flavours run. Prefer Dosho's maintained definitions for tools
with dynamic upstream schemas. See :doc:`loaders`.

Inspecting a cab
----------------

The ``stimela-ninja cab`` command dumps a loaded cab's resolved schema as JSON, which
is handy for checking how a YAML definition was interpreted:

.. code-block:: console

    $ stimela-ninja cab cabs.yml wsclean

To look a cab up by name across installed ``shinobi.cabs`` providers (e.g.
`dosho <https://github.com/shinobi-dosho/dosho>`_) instead of pointing at
a specific YAML file, use ``stimela-ninja cabs show``/``stimela-ninja cabs list``:

.. code-block:: console

    $ stimela-ninja cabs list
    $ stimela-ninja cabs show wsclean


Dosho definitions and runtime objects
-------------------------------------

``dosho.get(name)`` and direct imports from ``dosho.cabs`` expose neutral
``CabSpec`` definitions or ordinary marked Python functions. They require no
Shinobi import for inspection. Recipes accept either directly. Use
``shinobi.cabs.get(name)`` or ``shinobi.cabs.adapt_definition(definition)`` when
code needs runtime attributes such as ``inputs_model``, ``field_meta`` or
``step``. All adaptation paths use the same compiler and authoritative
framework dtype bindings and declaration validation.
