Cab ownership and integration
=============================

Dosho provides reusable cab schemas and argument formatting; Shinobi provides
workflow execution. These contracts apply to ``stimela-ninja`` 0.2.0b1 or
newer and ``dosho`` 0.2.0b2 or newer. Recipes are declared Python DAGs.

Ownership and dependency
------------------------

Dosho owns cab schemas, parameter validation, argument policies, dynamic
parameter patterns and formatting validated parameters into argv. Shinobi
owns declared framework types, DAG construction and wiring, scheduling,
execution and backends, filesystem enforcement, dataset lifecycle and recovery,
and caching.

``stimela-ninja`` requires ``dosho[validation]>=0.2.0b2,<0.3`` and Pydantic
2.14 or newer. Dosho's base catalogue remains readable without Pydantic or
Shinobi. Its ``validation`` extra provides reusable Pydantic structures and a
compiler without importing Shinobi. Install Shinobi to obtain runnable
objects. ``dosho.get`` and ``dosho.define_cab`` return neutral ``CabSpec``
definitions; Python tools remain ordinary functions marked with
``@dosho.pystep``. They can be inspected without Shinobi. ``Recipe.add_step``,
``add_loop`` and ``@shinobi.step`` adapt definitions when constructing runtime
steps. ``shinobi.cabs.get`` and ``adapt_definition`` expose explicit runtime
objects.

Framework declarations
----------------------

``from shinobi.steps import ParamMeta, ParamPattern, ParamSegment, Policies``
provides the framework's public schema types. ``Policies`` is the shared Dosho
model; the three metadata/pattern types extend Dosho models with Shinobi's typed
family contract. Use those Shinobi extensions for framework declarations, and
``shinobi.loaders.build_model`` when dtype names include strict datasets or
product families. Plain configuration schemas can use
``dosho.validation.build_model`` without the execution framework.

Dosho's provider returns the ``dosho-cab-v1`` dialect tag. Third-party
``yaml_cab`` and ``stimela-classic`` documents are also supported.

The built-in execution default is Apptainer. Cabs without a backend selection
need a container image and the runtime on ``PATH``. Select
``stimela-ninja --backend native run ...`` or ``backend.default: native`` for
host-installed tools. See :doc:`concepts/backends` for override precedence.

Compilation and adaptation
--------------------------

``dosho.validation.build_document`` owns dialect selection, composition and
named-definition lookup. It returns a ``CabSpec``. ``describe_cab`` exposes
normalized parameters and declared dtype labels without constructing framework
types; Dosho uses that view to generate its documentation independently.
``parse_document`` captures a composed static cab document;
``compile_cab`` builds its parameter models and command metadata. Shared
model-generation helpers implement sanitization, required/default/nullable
rules, choices, string and length constraints, and safe composition once.
Recipe input schemas and worker schema adapters reuse these structures.
Python signature-to-model derivation is also shared in Dosho: ordinary marked
functions retain their signatures, annotations, docstrings and source identity.
Shinobi's ``@pystep`` returns ``StepRef`` and supplies runtime metadata
validation and execution around these shared schemas.

Shinobi supplies explicit trusted dtype bindings for MSv2, MSv4, CasaTab, FITS,
ProductFamily and DirectoryBundle. Recursive list/tuple/union compilation uses
that mapping. Dosho refuses an unbound dtype in its strict dtype registry.
Shinobi's map also binds its compatibility spellings. Documents cannot
select imports, callbacks, validators or
schema hooks. Unknown ordinary dtypes use the string fallback.
The MSv4 binding preserves path typing and metadata for declaration and
inspection. Shinobi refuses it at execution boundaries.

Dosho's compiled record carries framework declaration fragments as inert JSON.
The Shinobi adapter validates them using its authoritative FamilySpec,
DatasetAccess, FITSAccess and DerivedRead models and constructs the existing
``Cab(Scope)`` class. ``Scope.field_meta`` retains its concrete typed metadata
extension. Provider lookups, YAML, classic JSON and Dosho's Python authoring
helper converge on shared compilation and adaptation. Direct Python ``Cab``
authoring remains supported.

``shinobi.policies.build_argv`` first normalizes framework product values,
then calls Dosho's formatter with its shared policy/pattern models. Unsupported
executable flavours fail before backend access, including dry runs. Dynamic
matched values retain their pass-through behavior and warnings; unmatched
extras are not emitted. Pattern matching covers the complete parameter name.

Safety and identity
-------------------

Includes retain caller-supplied filesystem roots, traversal containment and
cycle diagnostics. No command is evaluated; ``dynamic_schema`` is warned about
and never executed. Framework validation remains separate from schema parsing.

Detached workers stage both installed packages under ``worker-src`` and hash
the combined tree. The closed offload codec refuses arbitrary Python
validators, serializers, factories, subclasses and import references. Known
policy and pattern models reconstruct from data. Local trusted Python schema
validation remains supported independently of offload eligibility.

Cab cache identity is versioned independently of worker source identity. It
includes command/flavour, ordered argument declarations, metadata/patterns,
policies and Dosho schema/formatter contract versions. Implicit input values
are represented by actual formatter-produced argv tokens per field plus an
override-presence marker, preserving field boundaries, mapping order,
boolean modes and trusted scalar spelling. A cab wrapped by an orchestration
function includes both its code identity and cab argument semantics.

Access-bearing cabs additionally include versioned ``cab-access-v1``
semantics: DatasetAccess/FITSAccess declarations and effective read-only input
metadata and patterns. Frozen bundle schema version 3 verifies these semantics
on restoration. Output-only product declarations, non-cab identities, dataset
state IDs, snapshots, worker source digests and worker attempt IDs keep their
separate contracts.

Planning and guarded readers
----------------------------

Finite selected-family path planning, optional scratch destinations,
workspace-aware access planning and restoration of module-level decorated
pysteps are supported by the execution layer. Plans never fabricate observed
family membership: execution selects from actual producer outputs. See
:doc:`concepts/products` and :doc:`offloading` for the bounded handoff rules.

Dosho supplies ``wsclean-readonly``, ``ddfacet-readonly`` and
``quartical-readonly`` with strict MSv2 reads, protected input paths and fixed
validated native controls. General writer variants remain available. Outputs,
caches, wisdom, temporary data and logs must stay outside protected inputs,
including symlink aliases. Relative destinations resolve against the declared
workspace; sibling outputs and scratch remain writable beneath a read-only
input-parent mount while nested protected MS roots remain read-only.

Flagversions backup and delete use ``DatasetAccess(mode="read",
exclusive=True, ...)`` and separately own the attached history bundle. The
reservation blocks every concurrent MS access without granting scientific
write authority or entering MS mutation snapshots. They use ``cache: false``.
Interrupted history updates may require inspection or manual repair; MS
snapshots do not recover that separate directory. See :doc:`concepts/datasets`
for lifecycle limits. Declaration and argv checks alone do not establish
native-tool concurrency or preservation safety.

Paired verification
-------------------

Dosho locks independently, without a reverse Shinobi dependency or Git source
override. Ninja's committed lock resolves published Dosho. Ordinary push,
pull-request and scheduled source checks install locked dependencies, then use
``.github/scripts/install-candidate-pair.sh <dosho-checkout>`` to build and
install both explicit candidate wheels with ``--no-deps --reinstall``.
The helper checks versions, exact wheel origins and archive digests, imports
from the active environment's site-packages, and records both source HEADs.
Local dirty-tree notices distinguish working edits from those HEADs.

CI defaults to Dosho ``main``. For coordinated changes whose Dosho counterpart
has not landed, dispatch the full ``ci.yml`` workflow on the Shinobi candidate
branch with ``dosho-ref`` set to the exact compatible Dosho candidate SHA (or
use a reviewed temporary default). Never silently fall back between published
and source candidates. The manual ``cab-candidate-pair.yml`` also takes an
explicit ``dosho-ref``. After installing the overlay, commands use ``uv run
--no-sync`` and tests clear pytest's source path with ``-o pythonpath=``;
documentation uses normal installed-package imports instead of injecting the
source checkout.

The ``dosho-compat.yml`` source lane, ``main``, accepts an explicit
``dosho-ref``. Automatic runs use only this lane.
Explicit dispatch and reusable calls can select ``released``, a hard-failing
publication gate against the committed registry lock. Release test/docs jobs,
released compatibility, distribution smoke tests and publication gates remain
separate: a candidate-source success does not authorize publication. Publication
requires the released dependencies to pass their compatibility checks.

For local candidate verification from a Shinobi checkout::

    uv sync --locked --python 3.12 --group dev --group docs --extra fits
    bash .github/scripts/install-candidate-pair.sh /path/to/dosho
    uv run --no-sync pytest -q -o pythonpath=
    uv run --no-sync sphinx-build -E -n -W --keep-going -b html docs docs/_build/html

Dosho's independent core job tests validation, catalogue/image metadata, CLI,
publication authorization and versions without Shinobi. Dosho documentation
also builds without Shinobi; its integration CI accepts an explicit
``ninja-ref`` for candidate verification.
