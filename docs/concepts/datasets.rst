CASA and MeasurementSet declarations
====================================

Explicit reusable MSv4/Zarr export and fresh native reconstruction are
documented in :doc:`states`. Stored IDs are not recipe dataset inputs in v1.

``CasaTab``, ``MSv2`` and ``MSv4`` are explicit, versioned annotations
for dataset paths:

.. code-block:: python

   from pydantic import BaseModel

   from shinobi import MSv2


   class Inputs(BaseModel):
       ms: MSv2


They remain ordinary :class:`pathlib.Path` values.  Constructing or serializing
``Inputs`` does not touch the filesystem and does not import
``python-casacore``.  This is important for output paths which do not exist
yet, recipe loading on a login node, and remote execution.  Generated JSON
Schema carries the declaration in ``x-shinobi-dataset`` while the field value
still serializes as a path string.

The named profiles are ``casa-table/v1``, ``msv2-structural/v1`` and
``shinobi-msv4-zarr3-visibility/v1``. The profile name versions each
annotation’s contract. The cab-loader dtype ``MS`` maps to a plain ``Path``.

``CasaTable``, ``MeasurementSetV2`` and ``MeasurementSetV4`` are object-identical
aliases for ``CasaTab``, ``MSv2`` and ``MSv4``. The short names and aliases work
as case-insensitive YAML dtypes. MSv4 supports declaration and explicit
inspection. Local runs, execution previews and detached execution refuse
MSv4 declarations in builder arguments, root fields and nested steps.

Explicit structural inspection
------------------------------

Inspection is a separate operation:

.. code-block:: python

   from shinobi.datasets import DatasetStatus, inspect_measurement_set_v2

   observed = inspect_measurement_set_v2("observation.ms")
   if observed.status is not DatasetStatus.VALID:
       raise RuntimeError(observed.message)

The annotation describes the Measurement Set format and its versioned profile;
``python-casacore`` supplies the current inspector. Install the optional
``ms`` extra in the environment which performs inspection:

.. code-block:: console

   pip install "stimela-ninja[ms] @ git+https://github.com/shinobi-dosho/stimela-ninja.git"

A run with a strict MSv2 contract needs the extra wherever datasets are
observed, even when no step reads an existing dataset, because every dataset
is revalidated after each step. A local run refuses a driver without it, and a
detached worker refuses a compute node without it, before any tool is
launched. A detached submitter that plans only new datasets is not checked,
because its workers perform those observations; one that reads an existing MS
inspects it during submission and needs the extra too.

For a source checkout managed by uv, use
``uv sync --group dev --group measurement-set``.  The development group is
also the environment used for real-table lifecycle and recovery acceptance
tests; those tests must not silently skip during Measurement Set work.

The result is a serializable :class:`~shinobi.datasets.DatasetDescriptor`.
Statuses distinguish a missing path, a non-directory, an unavailable
inspector, an arbitrary directory/non-CASA table, a CASA table which is not an
MS, an incomplete MSv2, an unsupported version or metadata size, and a valid
dataset.  Diagnostics distinguish unreadable required subtables from readable
subtables whose required MSv2 columns are missing.  Optional subtables such as
``SOURCE`` and optional or custom columns remain legal.  The structural MSv2
profile also requires at least one primary visibility-data column: ``DATA``,
``FLOAT_DATA``, or ``LAG_DATA``.  Derived columns such as ``CORRECTED_DATA``
do not replace that collective requirement.

Inspection imports ``python-casacore`` lazily and requests only structural
metadata: column names, keyword names, row count, and ``MS_VERSION``.  Casacore
may materialize complete name lists before Shinobi can count them; Shinobi
retains and accepts metadata only within the configured limits, applying the
same limits to the main table and required subtables.  Inspection never reads
column cells or scans visibility data.  Within those limits, main-table names
are retained including optional and custom columns.

Dataset declarations nested in Pydantic models, sequences, mappings, and
unions are discovered recursively.  Diagnostic paths use ``[]`` for a
sequence item and ``.*`` for a mapping value.

Executable YAML cabs support direct strict scalars and input
``List[MSv2]`` fields, including optional fields with a ``None`` default.
Other strict containers, mixed unions and nested positions, dynamic
``ParamPattern`` attributes and ``choices`` are refused;
worker/config schemas may retain strict composite metadata. Python model
declarations can also contain nested metadata, but current dispatch refuses
those execution shapes. ``CasaTab`` supports declaration and inspection only:
any atomic input or output with that annotation is refused at dispatch, even
a referenced subtable carrying ``root_field``.

MSv4 visibility structure
-------------------------

:func:`shinobi.msv4.inspect_msv4` inspects a local processing-set directory
against ``shinobi-msv4-zarr3-visibility/v1``. It uses the standard library to
read Zarr metadata and can run without Zarr, NumPy, xarray or msutils. Pass
:class:`~shinobi.msv4.MSv4InspectionLimits` to bound the node depth, node count,
bytes per document and total metadata bytes. The
:class:`~shinobi.msv4.MSv4Descriptor` distinguishes a missing path, a
non-directory, invalid metadata or layout, unsupported features, exceeded
limits and a valid dataset. A valid descriptor lists the member paths
relative to the root and the partition names.

* The root is a real Zarr v3 group containing at least one visibility
  partition. Zarr v2 and spectrum or WVR partitions are unsupported. Every
  group entry must be its own ``zarr.json`` or a real child node directory.
  Symlinks and special files cannot supply node directories or metadata.
* Each node has a well-formed UTF-8 JSON document with unique object keys
  and finite JSON numbers. Arrays declare their dtype, shape, dimension
  names, fill value, regular chunk grid, chunk-key encoding and codecs.
  Shape lengths may be zero. Chunk lengths must be positive and match the
  rank. Named dimensions agree in size across sibling arrays. The
  inspector checks codec declarations as metadata and never opens array
  members or interprets fill values or codecs.
* Additional metadata fields require an explicit boolean
  ``must_understand: false``. Nonempty storage-transformer lists are
  unsupported. Inline consolidation is optional. Each physical inline
  index must cover all its descendants and agree with their physical
  metadata. An omitted attributes object or array storage-transformer list
  is equivalent to the corresponding empty value. Ancestor indexes may use
  the synthetic empty group wrappers emitted by Zarr. The inspector checks
  any physical index for that group independently.
* A partition declares ``type: visibility``, a numeric ``4.minor.patch``
  schema version, and creator, observation and processor metadata objects.
  It has an ``antenna_xds`` group and a ``base`` data group. Every declared
  data group references direct local correlated data, flag, weight and UVW
  arrays, plus a group with ``type: field_and_source``. A field/source
  reference names that local group or prefixes it with the declaring
  partition. Path aliases, ambiguity and references to other partitions
  are refused. Additional well-formed nodes and data groups can live
  inside each partition.
* Correlated data is complex, flags are boolean or unsigned integers and
  weights are floating point, all with dimensions
  ``(time, baseline_id, frequency, polarization)``. Floating-point UVW
  uses ``(time, baseline_id, uvw_label)``, where ``uvw_label`` has length
  three. The corresponding one-dimensional coordinates use floating-point
  time and frequency, integer baseline IDs and string polarization and
  UVW labels. String ``field_name`` and ``scan_name`` follow time. String
  ``baseline_antenna1_name`` and ``baseline_antenna2_name`` follow baseline
  ID. The profile checks dtype families, including named-object metadata,
  and allows the supported widths in each family.

The descriptor describes the metadata observed during one inspection.
Chunk presence, decoded values and physical or logical identity require
separate checks.

Explicit access on neutral Python paths
---------------------------------------

A neutral ``@dosho.pystep`` function may retain ordinary direct ``Path``
annotations and declare its dataset contract through ``dataset_accesses``.
Shinobi validates those declarations when adapting the function and grants
only the addressed field the declared dataset authority. Other path inputs,
including ``root_field`` aliases, still require their own containment proof.
A same-name scalar dataset output must preserve its resolved claimed path,
both when returned by execution and when reused from cache. A missing output
model cannot satisfy a declared dataset output. WRITE and CREATE outputs cannot
redirect downstream consumers to an unclaimed root. CREATE
still requires an absent destination unless explicit overwrite is requested.

Fixed ordinary products from MS readers
---------------------------------------

A strict MS reader can create an ordinary report at an explicitly declared,
fixed destination and return that same path:

.. code-block:: python

   from pathlib import Path
   from pydantic import BaseModel
   from shinobi import DatasetAccess, MSv2, pystep

   class Report(BaseModel):
       report: Path

   @pystep(write_paths=["report"], dataset_accesses=[
       DatasetAccess(field="ms", mode="read", external_read=True),
   ])
   def summarize(ms: MSv2, report: Path) -> Report:
       report.write_text(ms.name)
       return Report(report=report)

   summarize(ms=Path("../source.ms"), report=Path("report.txt"))

The report input and same-name output must be direct ordinary scalar paths
(nullable scalar fields also work when a concrete path is supplied). A nullable
input set to ``None`` reserves no path and its same-name output must remain
``None``, including through cache reuse and publication. The input
must declare ``write_path`` and must not declare ``Mutability.MUTABLE``. Its
canonical destination is frozen before ownership acquisition, must be disjoint
from every workflow dataset resource, and cannot change through execution
input overrides, returned outputs or cache reuse. It may replace an existing
ordinary report; it is not a dataset ``CREATE`` declaration and does not become
a scientific mutation snapshot participant. Sandbox harvest proves every source
stays inside its original sandbox and refuses symlink-root artifacts before
moving any product; host destination authority does not grant source access.
Runtime destinations, containers,
family/bundle shapes and generic in-place mutations retain their restrictions.

External read-only MS roots
---------------------------

The default dataset namespace is the canonical workflow workspace. An explicit
``DatasetAccess(field="ms", mode="read", external_read=True)`` permits a
concrete MS root outside that workspace, such as the sibling source above.
The effective namespace is exactly that canonical MS root, independently for
each list element. Every subtable and backing resource must remain inside it;
the flag does not permit linked external subtables, unknown path envelopes,
writes or dataset creation. Structural and physical closure validation,
ownership claims and pre/post read-only comparisons still apply.

Detached workers additionally require the source, workspace and publication
paths to lie inside the site's qualified shared-storage root. This flag never
widens that qualification. Omit it for ordinary workspace-contained access;
false is omitted from serialized declarations for compatibility.

MSv2 lists
-----------

A direct Python ``list[MSv2]`` or YAML ``List[MSv2]`` input can read several
contained datasets in one step, as required by WSClean. One base declaration,
for example ``DatasetAccess(field="ms", mode="read")``, applies its columns
and selection to every element. Omitting it infers whole-dataset reads.
Resolution retains input order and records ``ms[0]``, ``ms[1]``, and so on,
with a non-negative ``element_index`` and the unchanged base declaration.
Scalar records retain ``element_index=None`` and accept existing serialized
records without that field. Each root contributes its own closure resources,
shared read claim, and pre/post observations. A change to any root prevents
success publication. Local container routes mount every root read-only, and
qualified detached workers freeze and revalidate the same indexed accesses.

Concrete lists must be non-empty and contain strict MSv2 elements; duplicate
canonical roots, aliases or overlapping closure resources within a leaf are
refused. Reusing a root in different recipe leaves remains supported. An
optional whole-list ``None`` declares no access. The strict execution lifecycle
still requires at least one concrete MSv2 access: an all-``None`` invocation
is refused, while an omitted optional list alongside a concrete scalar or list
is supported. An unresolved whole list may
reserve one path envelope for planning, but execution requires concrete roots.
Element-level ``None``, mixed unions, nested lists, tuples, sets, mappings and
abstract sequences remain unsupported. Scalar writers may precede list readers
in a flat recipe under the same mutation lifecycle.

Joint MSv2 list writes
~~~~~~~~~~~~~~~~~~~~~~

An explicit ``DatasetAccess(field="ms", mode="write")`` on a direct
``list[MSv2]`` input applies the same table, column and access policy to each
element. WSClean/DDF-style joint invocations can therefore write several MSs
as one strict mutation. List ``CREATE``, inferred writes, ``MUTABLE``,
``write_path`` and ``root_field`` remain refused. New list products are outside
this boundary.

A compatible, same-name strict list output is allowed only with that explicit
WRITE input. It must return exactly the ordered canonical input roots:
reordering, resizing or substituting a root fails the postcondition and rolls
back the invocation. This passthrough enables a whole-list ``OutputRef``;
assembling a list from scalar producer outputs is also supported. Each element
keeps its own producer field and optional index. A boundary ``InputRef`` may
be mixed with scalar producer ``OutputRef`` entries. A keyless producer or a
gathered scatter key cannot name an exact predecessor and is refused.

.. code-block:: python

   from pydantic import BaseModel
   from shinobi import MSv2, DatasetAccess, DatasetColumns, pystep

   class Updated(BaseModel):
       ms: list[MSv2]

   @pystep(dataset_accesses=[DatasetAccess(
       field="ms", mode="write",
       columns=DatasetColumns(create=("MODEL_DATA",)),
       allow_schema_change=True,
   )])
   def predict(ms: list[MSv2]) -> Updated:
       # Invoke the joint predictor once, using every declared MS root.
       joint_predict(ms)
       return Updated(ms=ms)

Every strict invocation with multiple written roots (lists, scalar fields or
both) has one commit decision. Preparation verifies all predecessor and
pre-run rollback snapshots before moving any tree, then atomically fences the
complete participant set in the shared journal. Success snapshots every
successor and journals the heads before publishing one exact success oracle.
Failure before that oracle restores every frozen pre-run state; failure after
it preserves the successors and leaves only cleanup pending. If publication
may have started but its oracle is unreadable, the outcome remains unknown:
every root stays fenced and its rollback source remains available until exact
recovery can read the oracle. Unreadable commit evidence never authorizes rollback.
A same-key rerun keeps a separate physical rollback copy if publishing the successor would
otherwise replace its rollback snapshot.

Recovery requires explicit authority over every frozen participant path.
A scalar writer or a changed list containing only part of a pending group is
refused before any member changes. No marker clears until every restore has
verified: if a later restore fails, even successfully restored earlier roots
remain fenced against readers and reusable-state export. Reconciliation does
not expand the caller's paths. Ordinary unqualified Tier 1 recovery refuses a
strict group. Atomic visibility applies to cooperating Shinobi consumers;
physical filesystem restores are sequential, and external readers are outside
this guarantee.

Physical dataset closure
------------------------

After structural validation, :func:`~shinobi.dataset_closure.resolve_dataset_closure`
can produce a separate, serializable observation of the physical tables that
must travel together.  Its versioned ``msv2-dataset-closure/v2`` profile
contains the canonical main table plus the actual keyword-referenced mandatory
and supported optional subtables, plus any MAIN string keyword beginning with
``Table:`` followed by a space. Extra tables such as AOFlagger's ``QUALITY_*`` tables are opaque
closure members: Shinobi protects their files and links without interpreting
their schemas. A table-reference keyword named ``MAIN`` is refused because
that name identifies the root closure member. Ordinary string metadata,
including non-table ``MAIN`` values, remains supported. Historical v1
records remain readable. Symlink aliases and duplicate member
references collapse to one resource.  A subtable may be outside the MS
directory and shared by several MS roots, but every resource must remain in
the explicit storage namespace.

Resolution supports bounded, ordinary directory-backed tables using known
local storage managers.  It refuses reference tables, virtual concatenations,
opaque managers, escaped or cyclic references, and resources which change
while being observed, with distinct diagnostics.  The serializable result
records the managers, exact table-member files, and explicit requirements for
copy, mount, stage, materialize, and restore operations.  It contains
structural metadata only and retains no table handles.  Resolution rechecks
identities and metadata observations around its reads, but ordinary filesystem
inspection is not an atomic snapshot: a consumer must provide a cooperative
immutable or snapshot boundary and revalidate the observation before acting
on it.

Declarative task access
-----------------------

An atomic scope can state how a field is used with a serializable access
contract.  The same declaration works for binary cabs and Python steps:

.. code-block:: python

   from shinobi import Cab, DatasetAccess, DatasetColumns, DatasetMode

   flagger = Cab(
       name="flag",
       command="flag-tool",
       inputs_model=Inputs,
       outputs_model=Outputs,
       dataset_accesses=[
           DatasetAccess(
               field="ms",
               mode=DatasetMode.WRITE,
               columns=DatasetColumns(read=("DATA",), write=("FLAG",)),
           )
       ],
   )

Modes are ``read``, ``write`` and ``create``.  A declaration targets ``MAIN``
or one supported keyword-referenced MSv2 subtable and can record columns read,
written, created or removed.  Column creation/removal requires
``allow_schema_change=True``; row-count and keyword changes likewise require
their explicit ``allow_row_count_change`` and ``allow_keyword_change`` flags.
Selections are bounded data (half-open row ranges and finite standard ID
sets), not TaQL or executable expressions.

Column entries may use ``str.format`` placeholders for the step's own direct
string inputs, for example ``DatasetColumns(read=("{input_column}",),
create=("{column}",))``. Literal prefixes and suffixes are allowed, as in
``"MODEL_{suffix}"``. Placeholders use sanitized model field names and may
refer to optional strings or finite string choices. Unknown fields, output-only
fields, non-string inputs, attribute/index access, conversions and format
specifications are refused at definition time.

The scope retains its templates. Resolution uses its validated inputs and
stores a copy of the declaration with concrete names in
``ResolvedDatasetAccess.declaration``. Every result must be a valid CASA
column name; errors identify the scope and dataset field. If any referenced
input is missing, unresolved or ``None``, the entire access falls back to
``unknown-columns`` whole-dataset intent, rather than recording a partial or
default column set. A ``None`` dataset input still omits its access.

A column named under ``create`` may already exist: with
``allow_schema_change=True``, the step may populate it or create it when absent.
The postcondition requires that named column to exist afterward and refuses
other undeclared additions. This differs from ``mode="create"``, which creates
a new dataset and retains its existing-target refusal.

Column postconditions apply independently to MAIN and each supported
keyword-linked subtable, including optional tables such as SOURCE. The
successor must contain every declared ``create`` column and omit every
``remove`` column. A schema change needs permission from a writer targeting
that table; known declarations allow only their combined named additions and
removals. Unknown columns relax that restriction for the same target table.
Only an inferred ``undeclared`` writer has whole-dataset scope, and it still
needs schema-change permission. MAIN permission cannot authorize ANTENNA
schema changes, nor can unknown ANTENNA columns relax a MAIN contract.

Lifecycle observations retain bounded column-name evidence for supported
subtables, including optional and custom columns, using read-only metadata
inspection without reading cells. Aliases of one physical resource share one
inspection. Opaque QUALITY tables keep their existing file/link protection.
Failed or oversized supplemental metadata is omitted as unknown evidence;
it does not invalidate an otherwise valid dataset for readers or unrelated
writers. For readers, a change in supplemental evidence availability is not a
mutation: column schemas are compared only for tables with evidence in both
observations, alongside all original structural, closure and file checks.
The same policy applies to local and detached claim revalidation and reader
postconditions; access plans and observation presence/order remain exact.
A writer targeting a present table with missing column evidence
refuses validation, as does an undeclared whole-dataset writer. An absent
optional table is distinct from missing evidence. Original structural and
closure validation still apply. This supplemental evidence does not change the frozen
``msv2-structural-signature/v1`` coverage or any scientific logical identity.

Explicit non-MAIN writing contracts add a versioned cache-key component
containing their scope's dataset-access declarations. Runtime column
parameters and templates also contribute to the key. Ordinary, read-only,
inferred and MAIN-only keys without the present-subtable rewrite grant omit
this component. Reuse checks the committed mutation chain rather than testing
an ancestor's column promise against its live descendant: a later writer may
remove that column.

An explicit MAIN ``write`` may opt into
``allow_present_subtable_rewrite=True`` when a tool also rewrites the backing
files of standard subtables it opens (for example, table headers). This grants
whole-table file rewrites for supported standard and optional subtables present
in the restored pre-execution closure and still linked at the same canonical
member path afterward. An absent optional table is never a grant target. The
grant excludes MAIN and opaque tables, and permits no creation, removal or
relinking of members, even with MAIN ``allow_schema_change=True``. An explicit
table-scoped declaration can separately authorize those changes under the
ordinary contract.

The grant requires pre/post column metadata for its present targets and does
not authorize subtable column-schema changes. Only an explicit writer for that
table supplies schema authority and bounded named column create/remove
promises; unknown MAIN columns do not relax them. The flag belongs only on a
MAIN ``write``, never on ``read``, ``create`` or a subtable access. Each list
element uses its own restored closure. It adds a versioned cache-key component
containing the complete scope access declarations only when true; false is
omitted from serialization and nongrant cache keys.
Structural signatures, member fingerprints, snapshots and logical state
identities retain their existing coverage and meaning.

For a tool that writes MAIN visibility columns while refreshing existing
subtable headers:

.. code-block:: python

   from pydantic import BaseModel
   from shinobi import Cab, DatasetAccess, DatasetColumns, MeasurementSetV2

   class In(BaseModel):
       ms: MeasurementSetV2

   class Out(BaseModel):
       pass

   tool = Cab(
       name="refresh", command="refresh-ms",
       inputs_model=In, outputs_model=Out,
       dataset_accesses=[DatasetAccess(
           field="ms", mode="write",
           columns=DatasetColumns(write=("DATA",)),
           allow_present_subtable_rewrite=True,
       )],
   )

A present SOURCE table is covered automatically; an absent SOURCE table stays
absent unless a separate SOURCE writer permits creation.

An explicit MAIN writer can name opaque keyword-linked tables with
``allow_subtable_change=("QUALITY_BASELINE_STATISTIC",)``. Each named permission
allows creation, removal, replacement and changes to that table. Other opaque
members remain protected even with ``allow_schema_change=True`` or
``allow_keyword_change=True``, and even for an inferred whole-dataset writer.
Read accesses and accesses to standard subtables cannot carry this permission.
New-dataset CREATE may include opaque members in its initial product.

``field`` names a direct path/MS-compatible field or an MSv2 list
input. ``root_field`` remains scalar-only and is not supported on list accesses.
Other containers, nested models and non-path scalar fields are rejected at definition time;
read-only atomic MS scatter has the bounded execution contract below; nested
dataset recipes remain refused.
An explicit ``read`` declaration must also agree with the ordinary filesystem
schema.  A same-named input/output, ``MUTABLE`` path or ``write_path`` marker
on the same resolved dataset is a write and makes a contradictory ``read``
contract fail closed.

Resolution is explicit.  :func:`shinobi.dataset_access.plan_recipe_accesses`
links each declaration to the canonical root and every physical resource in
its :class:`~shinobi.dataset_closure.DatasetClosure`.  The serializable
:class:`~shinobi.dataset_access.ResolvedDatasetAccess` contains paths and
reasons only, never casacore handles.  Aliases therefore converge, a subtable
and its parent MS share one association, and two MS roots which reference one
external subtable conflict through that shared closure resource.

Unknown columns and omitted access metadata conservatively mean the whole
dataset.  The resolved record distinguishes ``unknown-columns``,
``undeclared`` and ``unknown-path`` fallbacks.  A path which is not statically
known must provide a ``reservation`` path envelope or planning refuses it.
Statically resolvable ``OutputRef`` paths (including implicit outputs computed
from known producer inputs) carry the same path through planning and ownership,
in dependency order. Their actual runtime values are validated again before
dispatch. An unresolved ``OutputRef`` remains unknown even when the consumer input has a
default; only its reservation may cover that interval.  A statically named
``create`` followed by a wired reader is planned through one provisional root
identity before the product exists.  ``create`` means a new dataset: an
existing target is refused unless the run names the step in ``--overwrite``
(see "Contained local mutation").
Omitted accesses are valid for mutable ``MSv2`` inputs: mutability infers a
whole-dataset write, ordinary inputs infer reads, and new outputs infer
creates. See :doc:`loaders` for the YAML access syntax and sanitized field
references.
Column detail is currently validation and provenance only: it does **not**
permit concurrent writers, even when they name different columns.  Read/read
access may overlap; every write or create is ordered against all overlapping
access.  Inferred edges carry inspectable reasons such as
``write-after-read: observation.ms, MAIN.FLAG`` and never invent ``OutputRef``
lineage.

Resolved records validate their redundant public fields on deserialization:
the declaration, mode, known-path state, root/resources, column state and
fallback must agree.  Dataset read claims are retained by the shared ownership
registry as reads, so a separately planned writer conflicts with them even
though read/read workflows remain compatible.  The contained execution route
described below holds that claim across backend execution; unsupported routes
are refused and never dispatch an unclaimed reader.

The planner accepts bounded, read-only MSv2 scatter on atomic steps in a flat
recipe. Each validated slice is planned under the same declared graph node;
its access dependencies and reasons are combined before dispatch. Exactly equal
resolved accesses are retained once in the node's plan, while each executing
leaf keeps its own attempt attribution. Closure discovery is memoized by
canonical root within one planning pass; revalidation uses a fresh planner.
Scatter lists and all slice inputs must resolve at the claim boundary, including
non-path inputs. Concrete MS paths may themselves be scattered. Shared dataset
and generic reads are allowed. Before any slice is queued, the actual batch must
retain its frozen cardinality and each slice's own canonical filesystem accesses;
another slice's reservation cannot cover redirected I/O. Scalar refinements
that preserve these accesses are allowed. Any cross-slice overlap involving a write
is refused before any task launches. This includes duplicate outputs, parent
and descendant paths, canonical symlink aliases, and external closure members.
Atomic dataset WRITE/CREATE scatter and generic nested MS dataset recipes
remain refused by access planning. An explicitly placed branch containing
strict MS CREATE followed by atomic read-only imaging scatters is admitted
as its own lifecycle root; see :doc:`../offloading` for that bounded exception.
Execution also refuses authoritative
FITS scatter and nested FITS recipes; their existing planning and dry-run
routes remain available. Flatten unsupported steps (including bounded loop
expansions) so every access has one declared graph node.

Contained read execution
------------------------

``contained-native-msv2-read/v1`` is the first executable strict-dataset
capability.  It accepts one or more pairwise-disjoint ordinary, directory-backed MSv2 closures read by a
direct atomic ``Cab`` or ``@pystep``, or by atomic leaves in one flat recipe,
through a backend route proven by the separate ``msv2-backend-route/v1``
capability profile. Recipe boundary models may carry the same annotation;
access declarations still belong on their leaves. Atomic read-only scatter
uses the existing zip scheduler and reuses each frozen, validated slice model.
Every slice retains the same backend qualification, workflow claim, strict
preconditions and postconditions, and attempt provenance as an ordinary leaf.
An empty-only strict scatter with no concrete dataset access is refused.

Before dispatch, Shinobi resolves the complete access plan and structural
closure observation, acquires a shared read claim for every canonical closure
resource, then resolves and observes again under that claim.  A changed plan
or observation is a refusal before the backend starts.  Pure readers may hold
compatible claims concurrently.  A reader may still produce ordinary
non-dataset reports or images through the existing output lifecycle, but a
generic write overlapping the MSv2 closure is refused.  Every generic path
must be concrete at the ownership boundary and covered by the claim; runtime
``Path`` returns, unresolved path-valued ``OutputRef`` inputs, output default factories,
runtime-dependent derived reads, and generic in-place mutation are bounded
refusals. ``harvest`` and ``scratch`` may declare bounded product families:
literal directories followed by a final basename containing ``*``, ``?`` or
character classes (or a literal filename).
Templates use validated inputs; missing or unset referenced values, including
nested mapping, list and model values, are refused. A literal string ``"None"``
is an ordinary value. Wildcard directories,
recursive ``**`` and ``..`` escapes are refused with the declaration's name.
The canonical parent must lie outside every workflow closure, including planned
CREATE roots. An ancestor parent is allowed only when the basename cannot match
the next component toward any closure resource: ``out-*`` beside ``obs.ms`` is
safe; ``obs*`` and ``*`` are refused. Existing matches are resolved too, so
symlink aliases to existing or planned dataset roots are refused. Inspection
failures refuse execution; hostile concurrent symlink replacement is outside
the cooperative filesystem contract.

Discovery, harvest and scratch pattern parents retain broad write reservations
for ownership and ordering,
including the workspace for a flat ``out-*`` family. This can serialize sibling
writers even when their particular basenames differ. The proof exempts only
the pattern contributor: an ordinary output or write destination sharing its
parent still has to pass the generic containment rules.
Each leaf also retains its own planned canonical pattern directory through an
independent deep snapshot of its reservation inputs. Callback changes to an
execution model, including nested mutable values, cannot change that snapshot.
The original harvest/scratch declarations are retained as immutable tuples;
callbacks may not replace, add, remove, transfer or reorder those declarations.
Runtime inputs and ``ctx.run`` overrides may change a basename within that directory,
provided the new pattern still excludes every closure resource; they may not
select a different directory, even if another leaf has claimed it. All leaf
launchers, including native Python and manual ``Scope`` functions, validate
these reservations before execution. Finite ProductFamily candidates instead
reserve exact canonical paths; runtime refinement must remain a subset of that
leaf's frozen candidates. Shared parents do not serialize disjoint finite
products. Detached workers reconstruct the same
planned inputs from the immutable bundle and original workflow inputs.
An unannotated generic path may not alias the strict closure.  Mixed
read/output claims retain the conservative exclusive workspace authority. Any
overlapping writer remains excluded through the same workspace ownership and
shared registry protocol; there is no second dataset lock.

The boundary covers the complete flat recipe.  Every effective backend,
including one selected by a leaf without a dataset annotation, must have a
tested route capability.  This stops an ordinary sibling from receiving the
claimed MS through an unannotated ``Path`` while executing in a namespace the
outer lifecycle cannot observe.

``native`` and ``venv`` execute in the lifecycle controller's filesystem
namespace.  ``docker``, ``podman``, ``apptainer`` and ``singularity`` augment
their schema-derived mounts with every resolved canonical closure. Each root
starts read-only and only roots this leaf declares ``write`` access to become
read-write. A declaring ``create`` leaf mounts the target's existing parent
read-write; a missing parent, or an absent create root seen by any other leaf,
is refused. Thus an unannotated container leaf receives all existing claimed
roots read-only, preventing its broad workspace mount from bypassing the
boundary or borrowing another leaf's mutation rights. The host lifecycle
still performs inspection, claims and recovery. A closure member outside the
contained root is refused rather than partially mounted. Mount contradictions
are likewise refused rather than weakening either contract.

Docker and Podman qualify only as local routes. An explicit remote
``DOCKER_HOST``, non-default Docker context, remote ``CONTAINER_HOST`` or named
Podman connection makes the route ``unavailable``: a daemon resolves bind
sources in its own host namespace, which might contain different bytes at the
same spelling.

The blocking ``slurm`` step backend is currently ``unavailable`` for strict
dataset execution. Submitting one opaque step from a host does not prove that
its executor sees the same storage namespace or runs
validation and recovery at the execution authority.  This is distinct from
the detached worker compiler described below: its short-lived compute worker
is the lifecycle authority and re-resolves the frozen shared-storage mapping
under the durable workflow claim. This route is available only when submission
is given a persisted physical-M2 qualification for the exact shared tree; the
worker verifies the frozen qualification and digest again on the compute node.
A remote CLI launch likewise delegates
planning to the remote ``stimela-ninja`` process. ``backend="remote"`` is not a step
backend; use the CLI's remote launch option.

After the backend returns or raises, Shinobi observes again while the claim is
still held.  A changed dataset, or an observation which can no longer be
established, raises
:class:`~shinobi.exceptions.DatasetLifecycleViolationError`.  A backend
failure is re-raised unchanged only when the read-only postcondition still
matches the baseline.  Cache entries, snapshot success transitions, and the
top-level run manifest are held until this postcondition succeeds, including
for recipe leaves without dataset annotations.  A failed postcondition cannot
publish a reusable success.  A strict-read recipe that fails publishes none of
them either, so it leaves no :ref:`partial manifest <failed-run-manifests>`.
A recipe with ``SlurmPlacement`` steps differs: the parent only schedules
them, while each of its steps runs as a root dispatch that holds its own claim
and checks its own postcondition before publishing anything.  A failure there
leaves the parent's partial manifest, which records only steps that completed.
Cleanup or lifecycle-store failures are attached to the primary backend
exception rather than replacing it.  The lease is released on every path; a
partial metadata release restores the root claim so an operator can inspect and
retry it without opening an overlap window.

Snapshot crash recovery is mutation and therefore never runs over the MSv2
under a shared read claim.  The lifecycle may reconcile only explicitly
claimed writable non-dataset paths.  If the closure itself has a pending
mutation marker, execution is refused until a writer or operator with
exclusive authority performs recovery.

Every attempt durably records its versioned capability, resolved accesses,
the backend route decisions, claim, pre/post observations, phase events,
reason and terminal outcome below
``.shinobi/dataset-attempts`` in the launch workspace.  The public
:class:`shinobi.DatasetLifecycleAttempt` and
:class:`shinobi.DatasetLifecyclePhase` models describe those records; use
:func:`shinobi.read_dataset_attempt` to read and validate one file.
Successful runs end in ``committed``; pre-execution policy/claim failures in
``refused``; execution or postcondition failures in ``failed``.

Contained mutation
------------------

``contained-native-msv2-mutation/v1`` extends the same route to ``write`` and
``create`` access with **exact** recovery.  A workflow in which any leaf
writes or creates a strict dataset runs this lifecycle instead of the read
one; leaves that only read are checked within it.  It accepts one or more
pairwise-disjoint contained ordinary MSv2 roots (a ``create`` target is
planned as absent), under the same flat-recipe and tested-backend boundary.

Exact recovery reuses the Tier 1 mutation-chain snapshots
(``shinobi.snapshots``) in a *strict* policy.  Tier 1's default promise is
"never worse than an uncached run": a state it cannot name or restore
degrades to running against live disk with a warning.  A strict dataset
promises its exact predecessor instead, so every such degradation is a
refusal **before** the tool launches -- a missing or unaffordable snapshot, a
predecessor that predates a write the journal could not name, two journal
histories for one tree (an alias), a dataset whose root changed outside the
journal, a predecessor whose structure differs from the one recorded for its
state name, or a mutated field Tier 1 would decline (unsupported containers, scattered or
wired to a keyless producer).  Because states are named by the writing step's
cache key, a writing leaf caches automatically, whatever the configured
default.  Only an *explicit* ``cache=False`` refuses the workflow: the call
argument (``stimela-ninja run --no-cache``), the writer's own ``cache`` or an
enclosing recipe's.  Snapshots must not be ``off``, and every writer must
journal into the workflow's cache directory.  Each attempt's cache decision
says when caching was enabled automatically.  A field wired from the
top-level recipe's own input is a boundary dataset, exactly as if it had been
passed to the step directly.

The workflow takes an **exclusive** claim over every written closure and
performs crash recovery for those datasets under it: an in-flight marker left
by an interrupted strict step is decided by that step's own success oracle
(below), and an unvouched successor is rolled back before anything runs.
Datasets the workflow only reads stay under a shared claim and a pending
marker on one is still refused.

Each strict leaf then:

#. records its cache decision -- ``miss``, ``hit``, or ``rejected-hit`` -- with
   the identity used and, per dataset field, the fingerprint coverage (a
   written dataset contributes only its path string; a wired one its producer
   lineage; an unwired one its per-file path/mtime/size fingerprint).  A skip
   cache hit on a writer is reused only when the journal vouches for the live
   dataset -- same structure *and* same member files as the recorded head --
   and that head *descends* from the state the step produced.  This catches
   a same-key re-run of an upstream writer, which moves the dataset back
   while every downstream key still matches;
#. refuses, before anything else, a dataset whose table files changed since
   the journal recorded its head (an in-place write outside the pipeline,
   which moves neither the structure nor the root directory's ctime), rather
   than reusing it or restoring over it;
#. verifies and snapshots all required rollback sources, fences the complete
   invocation in the journal, then restores and verifies its exact
   predecessors and observes them structurally;
#. runs the tool.  A non-zero exit or exception returns the dataset to an
   exact, trusted state **immediately** rather than leaving the partial write
   for the next run: its predecessor when the step ran against the head it
   found, or that head when the step had first restored an older predecessor
   (a mid-chain re-run must not leave the workspace behind the complete state
   it found -- crash reconciliation does the same).  A ``create`` target is
   removed;
#. validates its declared postconditions.  Exit status zero is not success:
   a writer may change the MAIN row count, the schema (MAIN columns,
   subtables, closure membership) and MAIN keyword names only where its
   ``DatasetAccess`` permits, may add or remove only its declared columns
   when its columns are known, and may touch only the tables it declares
   (checked against each table's own backing files).  A ``create`` must
   produce a valid contained MSv2 carrying its declared columns.  Because a
   failed ``create`` removes the tool's whole output, two failures that this
   check would find are refused before launch instead. Planning, including
   ``--dryrun``, refuses a ``create`` target whose canonical path is outside
   the workspace. A driver or compute node without ``python-casacore``
   refuses the step.
   A reader
   must leave the dataset identical.  A writer that breaks its contract is
   rolled back and raises
   :class:`~shinobi.exceptions.DatasetLifecycleViolationError`;
#. snapshots the successor, commits it in the journal with its structural
   signature and parent state, and only then writes its ``committed`` leaf
   record.  That record is the in-flight marker's success oracle; the reusable
   cache index is written after it.

Which *cells* a writer changed is not observable structurally, so declared
column writes are recorded, not verified.  Every mutation record keeps four
identities apart: the physical snapshot directories, the structural signature
(``msv2-structural-signature/v1``: row count, column/keyword/subtable names,
closure membership, table files and storage managers -- explicitly **not**
cell values) together with the member fingerprint
(``msv2-member-fingerprint/v1``: each table file's relative path, size and
mtime), the step's cache key, and the journal state names that give
provenance lineage.  The signature refuses an incompatible tree and the
fingerprint catches a write through the filesystem; neither is a content
hash, and neither is evidence that visibility data are scientifically
unchanged.  A failed mutation's record also names the state it left on disk
(``restored_state``), separately from the one it consumed.  A future MSv4/Zarr
reusable state is a separate identity and never replaces the native
predecessor snapshot as the rollback source.

Reader and mutation attempts with strict leaf evidence are schema version 2
records: the version 1 fields plus
``absent_roots``, crash ``recovery`` notes and one ``leaves`` entry per strict
step with its accesses, cache decision, pre/post observations and, per
written dataset, a :class:`~shinobi.DatasetMutationRecord`
(predecessor/successor state, signature and snapshot, and outcome:
``committed``, ``rolled-back`` (the predecessor is back), ``pre-run-restored``
(the head the run found is back, after a mid-chain re-run failed),
``absent-restored``, ``untrusted`` when a rollback itself failed and the
dataset stays marked for recovery, or ``refused``).
Readers have no mutation records or recovery authority. Each strict atomic
leaf re-resolves its validated inputs before cache lookup or execution, so
``leaves[*].accesses`` records concrete runtime column names even when a
selector's output supplies them. ``planned_accesses`` retains the original
conservative workflow plan, including ``unknown-columns`` for an unresolved
selector. A cached reader also records its resolved accesses and cache
decision. Refused runtime resolution records an empty-access leaf with its
diagnostic. Inserting the first leaf changes an attempt from version 1 to
version 2 atomically with that evidence.

Detached worker execution
~~~~~~~~~~~~~~~~~~~~~~~~~

``stimela-ninja compile --worker --submit`` supports the same contained read,
write and create contracts on a site whose worker, workspace, submission,
cache, snapshot and ownership paths are proven shared at identical absolute
paths.  Preparation retains its submission-host observation as evidence and
freezes the whole-workflow and per-leaf accesses, closure identities, tool
backend decisions, cache store and the versioned
``shared-identity`` compute-worker capability.  It does not authorize a job
from that observation: every allocation re-resolves and observes its leaf on
the compute node and verifies the exact live ownership record and registry
entry.  After the tool exits it repeats the ownership, newest-invocation and
pinned-identity checks once, before the successor snapshot, and refuses any
change to a root the leaf only reads (again at publication).  A leaf observes
its own roots and the roots no step writes; a root only a sibling writes may
change meanwhile, since independent writers are not ordered, and is vouched
for by that sibling's own lifecycle.  The fence keeps a superseded invocation
from publishing; that two invocations never mutate concurrently rests on
Slurm terminating a requeued job's previous run.

The ``slurm-shared-storage/v1`` qualification that admits a site is an
operator attestation protected by filesystem permissions, not a signed
artifact: whoever can write it can claim the route.  Its frozen digest proves
only that every compute node read the bytes the submission host froze.

The immutable worker ``AttemptRecord`` is the detached mutation success
oracle.  A strict leaf snapshots and journals its successor and commits its
lifecycle evidence before that record is linked into place; the reusable
cache index and marker cleanup follow it.  A missing or failed record therefore
forces exact rollback, while a committed uncached mutation remains committed.
The terminal finalizer reconciles every written root and verifies terminal
lifecycle evidence before releasing ownership.  Failed recovery, corrupt
evidence, a lost claim or a superseded invocation leaves ownership in place
for inspection instead of inferring safety from Slurm state.

This route does not turn equal path strings into proof of shared bytes.  Run
the physical shared-metadata and strict MSv2/Casacore gates in
``tests/slurm_physical`` on the exact site storage before treating the route as
supported.  The argv compiler remains planning-only for dataset
contracts.

Re-creating a dataset
~~~~~~~~~~~~~~~~~~~~~

Local execution automatically reuses a completed ``create`` step when its
same-workspace cache entry, committed creation record and current dataset
lineage prove that the output is reusable. The step must still pass the
ordinary execution-key and output checks under ownership before it can be
skipped. This also applies to a local recipe driver running inside a Slurm
allocation; it does not change detached bundle preparation.

An unchanged simulation therefore preserves its exact noise realization on
resume, while a missing downstream image can be rebuilt independently.
Existence alone is never sufficient: unrelated, modified or unverified targets
remain refused. Changed creation parameters or an invalidated creator cache
also refuse an existing target rather than silently replacing it. No creator
is launched against an existing target admitted for cache reuse.

To explicitly regenerate the dataset and invalidate dependent results, use:

.. code-block:: console

   $ stimela-ninja run pipeline.py:sim --ms obs.ms --overwrite simulate

``--overwrite STEP`` (repeatable; ``overwrite_steps=["simulate"]`` from
Python) deletes the existing ``create`` targets of STEP and invalidates the
cached results of STEP and everything downstream of it -- through wiring,
``after`` and access-hazard edges -- before the workflow plans.  The deletion
runs under its own short exclusive claim, after reconciling any interrupted
strict mutation on the target, and drops the target's journal history (its
snapshots stay for ``stimela-ninja cache evict``).  The workflow then plans and
claims as usual; a target recreated by someone else in between is refused,
not overwritten.  The attempt record lists each ``overwrites`` entry.

Because the path comes from a parameter, overwrite deletes only a CASA table
(a directory containing ``table.dat``), and refuses a symlink (its resolved
path is the link's target, which the caller never named) or a path containing
the workspace or cache directory.  These checks run again under the claim,
immediately before deletion.  A symlinked *parent* directory is followed, as
``rm -r`` would: ``data/obs.ms`` with ``data`` linked to scratch storage names
the table on scratch storage.  It names steps that ``create`` a strict
``MeasurementSetV2`` only.  A target whose own parameters include
``overwrite`` keeps its ``--overwrite`` flag; name the step with
``--overwrite-step STEP`` instead.  ``--overwrite`` is refused with
``--dryrun``.

The boundary is intentionally narrow.  Unresolved or runtime-selected generic
products, generic in-place mutation, a strict write addressed through a
subtable path rather than its MS root, several fields writing one root in one
step, replacing an existing ``create`` target without ``--overwrite``,
external closure members (one
directory rename cannot restore a closure spanning several roots),
unsupported/opaque closure shapes, nested dataset recipes, mutating dataset scatter,
orchestration functions, manual ``Scope`` routes, and unproven storage
namespaces remain strict refusals.  Dry-run and both compilers may still plan
dataset-bearing workflows.  The argv compiler retains its planning-only
marker; worker preparation replaces its bundle marker only after constructing
the complete compute-side lifecycle plan.  Use ``Path`` or the loader
dtype ``MS`` when one of the unsupported routes is required.

FITS image and table contracts
------------------------------

``FITSImage`` and ``FITSTable`` are ordinary ``Path`` values with versioned
``fits-image/v1`` and ``fits-table/v1`` declarations. Model construction,
serialization and JSON Schema generation perform no filesystem inspection and
import no Astropy. These contracts describe FITS formats; Astropy supplies the
current parser and WCS validation. Install ``stimela-ninja[fits]`` in
the environment performing lifecycle inspection,
or use ``uv sync --group dev --extra fits`` for FITS acceptance tests.
The ordinary CI matrix keeps these dependencies optional and skips the FITS
modules when Astropy is absent. The measurement-set CI matrix installs the
``measurement-set`` group and ``fits`` extra and runs the FITS modules,
including real MS/FITS product-gate integration tests, on Python 3.11 and 3.12.

``FITSImage`` selects a primary image or ordinary IMAGE extension of any
physical rank: there is no cube subtype or minimum-rank taxonomy. Zero-length
axes are legal. The selected image must explicitly declare WCS that Astropy
can parse without repairs, and its pixel dimensions and reported pixel/array
shape must agree with NAXIS and NAXISn. A header-only image without declared
WCS remains legal as an ancillary HDU, for example before a selected table;
it does not qualify as the selected strict image. Astropy currently synthesizes
two WCS coordinates for NAXIS=0 even with WCSAXES=0, so that selected
zero-rank image refuses the consistency contract rather than hiding the mismatch. Generic explicitly declared
linear coordinates qualify; celestial or spectral coordinates are not required.

The header-only WCS check uses ``WCS(header, fix=False, preserve_units=True)``.
It never subsets coordinates to hide a dimension mismatch or repairs the
header. Missing, invalid, inconsistent or unsupported selected-image WCS
refuses the contract. Serializable observations retain coordinate dimensions,
shape, units, physical types, diagnostics and the Astropy parser version.
This checks declared configuration, not scientific accuracy of a transform.
Astropy's `WCS constructor <https://docs.astropy.org/en/stable/api/astropy.wcs.WCS.html>`_
and `WCS validation/wcslint guidance <https://docs.astropy.org/en/stable/wcs/validation.html>`_
explain its dimensionality and repair behavior.

``FITSTable`` selects ASCII TABLE or BINTABLE extensions, including zero rows
and columns. Indexed physical column metadata retains formats, offsets,
optional names and units, dimensions, scaling and null declarations; duplicate
column names are legal. ASCII A/I/F/E/D layouts require valid widths, precision
and nonoverlapping TBCOL placement. Binary L/X/B/I/J/K/A/E/D/C/M formats,
zero repeats and P/Q variable-array descriptors are supported. THEAP and PCOUNT
are checked against physical row/heap extents. Variable row descriptor offsets
and heap contents are not read or validated.

.. code-block:: python

   from shinobi import FITSTable, FITSAccess, FITSHDU, pystep

   @pystep(fits_accesses=[FITSAccess(
       field="catalog", mode="read", hdu=FITSHDU(extname="CATALOG", extver=1),
   )])
   def summarize(catalog: FITSTable) -> None:
       read_catalog(catalog)

``FITSHDU()`` selects physical index zero. A selector names exactly a
nonnegative integer index, or a nonempty EXTNAME and positive EXTVER pair.
Booleans, ambiguous selector forms and multiple matching named HDUs refuse.
Tables normally need an explicit extension selector because HDU zero is the
primary image. ``fits_accesses`` works on Scope, Cab, ``@pystep`` and YAML
cab documents; named FITS dtypes and ``List[FITSImage]``/``List[FITSTable]``
retain the same metadata.

``inspect_fits_image`` and ``inspect_fits_table`` read 2880-byte header blocks
incrementally and seek past payloads. They never open HDU arrays, sections,
checksums, table rows or external WCS arrays. Bounds apply before allocating
headers or WCS: at most 128 HDUs, 16 axes, 4096 cards per HDU, 16 MiB total
header bytes and 4096 table columns. SIP polynomial orders/indices are limited
to nine. Whole-file compression, compressed image/table HDUs, random groups,
UVFITS, unknown extension layouts and external/lookup WCS are unsupported.
All physical header/data/padding extents must fit the file; payload and padding
contents are not interpreted. Optional ``include_wcs=True`` also inventories
WCS diagnostics on ancillary images without making them selected products.

Atomic cabs and pysteps, and flat recipes, support native, pre-provisioned
venv and local Docker, Podman, Apptainer and Singularity routes. Detached Slurm
compute workers use the same contracts on qualified shared storage; see
:doc:`../offloading`. Remote container daemons and the blocking ``slurm`` tool
backend remain unqualified, as they do for MSv2.
Optional direct scalars and concrete nonempty direct input lists are supported.
Lists require explicit READ or WRITE; list CREATE and inferred list writes
refuse. Same-name list WRITE outputs must return the exact ordered canonical
input roots. All-None invocations, aliases, hardlinks, symlinks, overlapping
roots, nested containers, element None, authoritative FITS scatter, nested recipes, dynamic paths,
opaque orchestration and mixed authoritative FITS and MS access workflows
refuse before launch. FITS reusable states are deferred.

Access mode grants authority over the whole physical file, regardless of HDU
selection. READ protects every byte even when a tool fails. WRITE and CREATE
use shared ownership, re-observation under the claim and the existing exact
snapshot journal. WRITE may change dimensions, headers, columns and rows so
long as its successor satisfies the selected contract; there are no per-HDU,
header-card or column mutation promises. CREATE restores absence on failure
and refuses unrelated existing targets. The byte identity ``fits-file-bytes/v1``
is a full streaming SHA256 over the entire physical file, distinct from the
structural descriptor, skip-cache key, journal state name and attempt ID.

Container writers bind the file's existing parent directory read-write so a
tool can replace the file with a temporary file and rename. Existing sibling
inputs and other workflow FITS roots retain nested read-only mounts unless the
current leaf owns their writes. Contradictory declarations, missing parents,
filesystem-root mounts and absent non-owned targets exposed through a writable
parent refuse before launch. The planner never creates placeholder inputs.

Exclusive read reservations
---------------------------

``DatasetAccess(mode="read", exclusive=True, ...)`` reserves the complete
canonical MS closure against every concurrent access, including linked
external subtables. It grants no write permission: backend mounts remain
read-only, mutation-cache gates and scientific snapshots remain inactive.
The default false field is omitted from serialized records, preserving ordinary
read contracts. WRITE and CREATE already require exclusivity and reject this
redundant option. Unknown paths still require a bounded reservation.

Workspace claims must be at least as strong as the resolved access. An
exclusive claim covers an ordinary read; a shared claim never covers an
exclusive read. Access planner hazard labels describe reservation conflicts,
so a write-labelled hazard for an exclusive read does not imply byte mutation.

Flagversions backup and delete use this contract with separately owned history
bundles and ``cache: false``. Partial sidecar updates are not scientifically
rolled back by MS snapshots; failed operations have no committed result, and
the sidecar may require inspection or manual repair.

Guarded catalogue readers
-------------------------

Dosho provides ``wsclean-readonly``, ``ddfacet-readonly`` and
``quartical-readonly`` alongside the general writer cabs. Resolve them with
``dosho.get("wsclean-readonly")`` or import the underscored attributes, for
example ``from dosho.cabs import wsclean_readonly``. Inspect their required
inputs with ``stimela-ninja run dosho.cabs:wsclean_readonly --help``.

These variants declare strict MSv2 reads and protect their input paths with
``writable: false``. Fixed schema choices and cab-owned argv constants disable
native MS writes. WSClean requires an external temporary reorder directory;
DDFacet disables prediction and weight columns; QuartiCal emits no MS products,
columns or flags, while still publishing gains and logs. DDFacet and QuartiCal
disable parset overrides that could bypass those controls.

Give each invocation its own declared output and scratch destinations outside
the input MS and other protected dependencies. Symlink aliases into an input
are refused. Disjoint readers may run concurrently, while a writer or exclusive
read reservation orders every conflicting access over the same closure.
The ordinary strict lifecycle, inspector requirements and route limits still
apply; a read-only name does not bypass them. See :doc:`../design_cab_boundary`
for the shared compiler and compatibility contract.
