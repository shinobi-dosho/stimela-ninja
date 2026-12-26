Loaders
=======

For executable cabs, ``shinobi`` reuses definitions from two established
formats, each producing the same :class:`~shinobi.Cab` objects you would build
by hand. A related loader builds pydantic models from CARACal worker config
schemas for validating configuration.

YAML cabs (the scabha dialect)
-------------------------------

shinobi's cab schema uses the scabha dialect, also used by Stimela 2.0.
It supports the same vocabulary --
``inputs``/``outputs`` with ``dtype``/``required``/``default``/``info``/
``choices``, plus ``policies``, ``management.wranglers``, ``image``,
``flavour`` and ``command``. Dosho parses and compiles the static schema;
Shinobi validates framework declarations and adapts the result into a ``Cab``.
``dosho.validation.build_document`` returns a neutral definition without
importing Shinobi. ``shinobi.cabs.build_document`` is a compatibility adapter
that delegates to Dosho and builds a runnable object with trusted framework
bindings. ``Recipe.add_step`` accepts the neutral definition directly.
Recipes are declared separately in Python.

`cult-cargo <https://github.com/caracal-pipeline/cult-cargo>`_ is the largest
published library of cabs written in this dialect. Dosho supplies maintained
static ports, including tools whose cult-cargo definitions depend on executable
schema generation. Both catalogues use scabha's vocabulary; the loader
supports static definitions through the same parser.

:func:`shinobi.loaders.yaml_cab.load_file` reads a YAML file and returns a
``{name: Cab}`` mapping:

.. code-block:: python

    from shinobi.loaders.yaml_cab import load_file

    cabs = load_file("cabs.yml")
    wsclean = cabs["wsclean"]

Use :func:`shinobi.loaders.yaml_cab.loads` to parse from a string instead of a
file.

What is supported
~~~~~~~~~~~~~~~~~

The loader supports static cab definitions and the composition mechanisms
listed below. Expression evaluation and executable schema generation are
outside its supported scope.

Implemented, verified against real upstream cab files:

* ``_include`` -- file composition, resolved wherever it appears in the
  document, not only at the top level;
* ``_use`` -- dotted-path deep-merge;
* package-scoped ``_include`` (``(pkg.dotted.path)file.yaml``) -- resolved
  against a **caller-supplied** ``package_roots`` mapping. shinobi never
  imports a cab package to find its data directory, which would execute
  arbitrary ``__init__.py`` code; see ``SECURITY.md``.

Nullability and omission
~~~~~~~~~~~~~~~~~~~~~~~~

Both cab and worker schema fields may declare ``nullable: false`` to reject
an explicit null independently of whether callers can omit the field. A
non-null default lets callers omit it; Pydantic validates that default against
the dtype, choices and constraints. Without a default, ``nullable: false``
requires ``required: true``. A null default or an explicitly nullable dtype
such as ``Optional[int]`` conflicts with this declaration and fails loading.
The generated annotation carries the contract through compiled worker bundles.

With ``nullable: true``, a required field without a default must still be
supplied, but may contain null. With no ``nullable`` key, a required field
without a default is non-nullable; other fields allow null and use their
declared default (or null when absent).

Unsupported features
~~~~~~~~~~~~~~~~~~~~

The following features are not evaluated by the loader:

* **Expressions and substitutions** (``=config.x.y``, ``=recipe.ms``,
  ``${...}``, ``=IFSET(...)``) -- kept as literal strings, so a value carrying
  one is visible in the built :class:`~shinobi.Cab` rather than silently
  dropped. The one templating shinobi *does* resolve is
  ``ParamMeta.implicit``, and it is plain ``str.format`` against the step's own
  validated inputs: no cross-step name resolution, no calls, no conditionals.
* **Conditionals and control flow** -- a cab is a parameter table. Branching
  over it belongs in the Python that calls the step, where it is visible to the
  reader and to the DAG.
* **Aliases and value propagation** between recipe and step level -- shinobi
  wires steps with typed :class:`~shinobi.InputRef`/:class:`~shinobi.OutputRef`
  objects to declare parameter sources and data dependencies explicitly.
* **``dynamic_schema``** -- a dotted reference to a Python function that would
  have to be imported *and called* to produce the cab's real schema. A cab
  using it loads with a warning and whatever static ``inputs:``/``outputs:``
  it carries. See the module docstring and ``SECURITY.md``.

Strict dataset declarations
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Case-insensitive ``dtype: MSv2``, ``dtype: CasaTab`` and ``dtype: MSv4``
preserve the same versioned metadata as their Python annotations. The aliases
``MeasurementSetV2``, ``CasaTable`` and ``MeasurementSetV4`` do likewise.
``MS`` is a plain ``Path``, including ``List[MS]``. MSv4 supports scalar
declarations for cabs and nested or composite declarations in worker and
configuration schemas. Cab loading preserves the declaration for CLI options
and JSON Schema. Preview and dispatch refuse workflows using MSv4.

Cab-level ``dataset_accesses`` is a list of mappings validated by
:class:`~shinobi.DatasetAccess`. For example:

.. code-block:: yaml

    cabs:
      flag:
        command: flag-tool
        inputs:
          data.ms:
            dtype: MSv2
            required: true
            mutable: true
        dataset_accesses:
          - field: data_ms
            mode: write
            table: MAIN
            columns:
              read: [DATA]
              write: [FLAG]

``field`` and ``root_field`` use literal sanitized model names: ``data.ms``
becomes ``data_ms``. The loader does not rewrite references or propagate
aliases. Malformed declarations report the cab and ``dataset_accesses[i]``.
``_include`` and ``_use`` replace access lists when overridden; they do not
append or merge individual entries. An absent or null list means no explicit
access declarations.

Omitting accesses on a mutable ``MSv2`` input is valid and conservatively
reserves a whole-dataset write. Ordinary inputs infer reads and new outputs
infer creates. An explicit access list may refine a mutable field, but cannot
declare only reads for it; construction refuses that contradiction. Path and
alias contradictions that require resolved filesystem identities are checked
by planning.
Column creation/removal requires ``allow_schema_change: true``; creating a
new dataset with ``mode: create`` alone does not require that flag.
MAIN ``write`` declarations may set ``allow_present_subtable_rewrite: true``
for backing-file rewrites of supported subtables already present in the restored
pre-execution closure and linked at the same path afterward. It permits no
subtable column-schema or membership changes and excludes opaque tables;
explicit table-scoped declarations retain their own schema and column promises.
The flag is invalid on reads, creates, and non-MAIN accesses.
MAIN writers may specify ``allow_subtable_change: [QUALITY_BASELINE_STATISTIC]``
to permit changes to named opaque keyword-linked tables; generic schema or
keyword permission does not permit those changes. See :doc:`datasets`.

A cab may set ``cache: true``, ``cache: false`` or ``cache: null``. Omission
and null inherit the existing cache policy; false makes the cab execute on
every run, including when a containing recipe enables caching. ``_include``
and ``_use`` preserve this setting with ordinary override precedence. A direct
call-time cache argument overrides the cab setting. Strict MSv2 writers retain
their requirement for cache-backed recovery and refuse explicit false.

Column names can be templated from the cab's own validated string inputs:

.. code-block:: yaml

    inputs:
      ms:
        dtype: MSv2
        required: true
      column:
        dtype: str
        default: MODEL_DATA
    dataset_accesses:
      - field: ms
        mode: write
        allow_schema_change: true
        columns:
          create: ["{column}"]

Templates use direct sanitized input names, with no attribute/index access,
conversion or format specification. The same syntax works on Python-authored
``DatasetColumns``. Missing or ``None`` values use whole-dataset column intent;
resolved names are validated and recorded. See :doc:`datasets` for the full
contract, including existing columns named under ``create``.

Executable YAML cabs support direct strict dataset scalars, including
optional scalars with a ``None`` default, and direct input
``List[MSv2]`` (also ``list:MSv2``). Optional list fields may default to ``None``;
concrete lists must be non-empty. One base ``dataset_accesses`` read or explicit write declaration
applies to every element. A compatible same-name list output is an exact
ordered-root passthrough for an explicit WRITE input. Other list outputs,
inferred writes, ``MUTABLE``, ``write_path``, creates and other strict containers, mixed unions or nested models, strict dynamic patterns,
and strict ``choices`` are refused. See :doc:`datasets` for indexed records,
closure overlap refusals and the multi-root execution boundary. Worker/config schemas may retain strict composite annotations.
Legacy ``MS`` containers, patterns and choices retain their existing behavior.
``CasaTab`` and ``MSv4`` support declaration and structural inspection.
Execution refuses these fields, including ``CasaTab`` subtables that declare
``root_field``. A strict cab must also enter through the top-level dataset
lifecycle: dispatch refuses strict declarations beneath a cache path or an
already claimed workspace rather than letting nested execution bypass claims,
validation or recovery. See :doc:`datasets` for the execution boundary.

Literal string constraints
--------------------------

Both static schema loaders accept ``string_pattern`` on a literal scalar
``str`` field. It is a Python regular expression applied by the generated
pydantic model, before execution, and is retained in JSON schema. Defaults
are validated too; omitted optional values remain ``None``. Use anchors
when the complete value must match, as with pydantic's ``Field(pattern=...)``.

.. code-block:: yaml

   inputs:
     destination:
       dtype: str
       required: true
       string_pattern: '\A(?!.*(?:None|[#\s])).+\Z'

This permits a cab to restrict tokens its native CLI would reinterpret,
without a cab-specific validator or an embedded callback. Constraints do
not change string fields into filesystem paths. Invalid regexes, non-string
dtypes and dynamic parameter attrs with this key are rejected at load time.
Python-authored models use ordinary pydantic constrained fields.

Length constraints
------------------

Static cab and worker/config fields accept ``min_length`` and ``max_length``
for strings and containers using ordinary Pydantic constraints. Bounds must
be nonnegative integers, with minimum no greater than maximum. Defaults are
validated too. For example, ``dtype: List[str]``, ``default: []``,
``nullable: false`` and ``max_length: 0`` permit only an empty list. Length
constraints are retained when freezing worker schemas. Dynamic parameter attrs
cannot declare these constraints.

Stimela classic parameter files
--------------------------------

:func:`shinobi.loaders.stimela_classic.load_file` reads a Stimela classic
``parameters.json`` and returns a single :class:`~shinobi.Cab`:

.. code-block:: python

    from shinobi.loaders.stimela_classic import load_file

    cab = load_file("casa_listobs/parameters.json")


Worker/config schemas
---------------------

:func:`shinobi.loaders.worker_schema.load_worker_schema` handles the related
scabha dialect used by CARACal/caracal2 worker *configuration*. It returns a
``ConfigSchema`` with generated ``inputs_model`` and ``outputs_model`` classes,
not a ``Cab``: a config schema validates values but contains no command to
dispatch.

.. code-block:: python

    from pathlib import Path

    import yaml

    from shinobi.loaders.worker_schema import load_worker_schema


    schema = load_worker_schema(
        "schemas/crosscal_schema.yaml",
        package_roots={"caracal": Path("schemas").resolve().parent},
    )
    raw = yaml.safe_load(Path("pipeline.yml").read_text())["crosscal"]
    config = schema.inputs_model.model_validate(raw)
    recipe = build_crosscal_recipe(config)

Nested schema groups become nested pydantic models. ``choices`` become
``Literal`` annotations and are enforced during validation. Both
``List[T]``/``list:T`` and nested ``Tuple[...]``/``Union[...]`` dtype forms
are understood; file-like dtypes become :class:`pathlib.Path`. Parameter names
containing hyphens or dots are sanitized to Python identifiers, with collisions
rejected rather than silently overwriting one field.

``_include`` and ``_use`` share the cab loader's resolution helpers and safety
rules. Package-scoped includes require an explicit ``package_roots`` mapping;
the loader never imports a package named by YAML. Included paths are contained
inside the registered package root, including nested include chains.

Config-supplied mapping keys with ``_each``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Ordinary groups declare all their keys in the schema. An ``_each`` group
declares one value schema while allowing the config to choose the mapping
keys, which is useful for named calibration chains:

.. code-block:: yaml

    inputs:
      chains:
        _key_pattern: '^[A-Za-z][A-Za-z0-9_]*$'
        _each:
          solver:
            dtype: str
            choices: [gaincal, bandpass]
          enabled:
            dtype: bool
            default: true
        default:
          primary:
            solver: gaincal

This produces ``dict[str, ChainModel]``. Set ``_key_pattern`` whenever keys
become step names or path components, so an invalid name fails at config load
rather than much later in a run. Defaults are validated when the schema loads
and rebuilt for every model instance, so mutable mappings are never shared.
Only ``_key_pattern``, ``info``, and ``default`` may accompany ``_each``;
misspelled or inapplicable keys are errors.

The generated CLI deliberately skips ``_each`` fields: there is no fixed set
of names from which to construct options. Supply those mappings in the config
file or programmatically.

Inspecting the result
---------------------

Whichever loader you use, ``stimela-ninja cab`` dumps the resolved schema as JSON so
you can confirm how a definition was interpreted:

.. code-block:: console

    $ stimela-ninja cab cabs.yml wsclean

Output-family declarations
--------------------------

Static outputs may use ``ProductFamily[File]`` or
``ProductFamily[DirectoryBundle]`` with a closed ``family`` mapping. See
:doc:`products` for bounded axes, anchored discovery captures and availability
tables. Unknown family keys and unsupported member types are errors. A family
output cannot also declare ``implicit`` or act as a same-named argv input.
Loading these declarations never executes a tool or external schema function.

Shared Dosho validation
-----------------------

Dosho owns the static compiler and argv formatter. Shinobi's public loaders
adapt the resulting records into its ``Cab`` type.
The current ownership, security and compatibility contract is recorded in
:doc:`../design_cab_boundary`.

Shinobi and Dosho's validation extra require Pydantic 2.14 or newer, including
for threaded product-family handoffs. The tested Python range is 3.11–3.14.

The mandatory validation dependency also supplies reusable recipe input
structures without introducing a recipe language:

.. code-block:: python

    from dosho.validation import build_model
    from shinobi import Recipe

    Inputs = build_model("Inputs", {"iterations": ("int", True, None)})
    # Use Inputs as a Recipe's inputs_model; declare its DAG in Python.

Use ``shinobi.loaders.build_model`` when the dtype names include framework
contracts such as ``MSv2`` or ``ProductFamily[FITSImage]``; that adapter supplies
the trusted type bindings. The bare Dosho compiler refuses unbound framework
dtypes instead of silently weakening them.

The Shinobi adapter accepts the ``dosho-cab-v1`` provider dialect and third-party
``yaml_cab`` and ``stimela-classic`` documents. Dosho's ``get`` and ``define_cab``
return neutral definitions; Shinobi adapts them into runnable objects at recipe
and provider entry points.
