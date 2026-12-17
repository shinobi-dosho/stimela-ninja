Output families and local bundles
=================================

A ``ProductFamily[Path]`` is a coordinate-labelled table of files emitted by
one step. ``ProductFamily[DirectoryBundle]`` holds local directory products,
such as an entire QuartiCal gain store. Membership can be bounded by validated
inputs or discovered from declared filename templates after execution. Both
use the ordinary execution, sandbox, ownership and cache lifecycle.

A family has two distinct states: ``resolved=False, members=()`` means unknown,
including a failed command; ``resolved=True, members=()`` means successful
resolution found no accepted products. A required family field requires a
family value, not a nonempty table. Declare ``min_members`` when nonempty
membership is part of the tool contract.

Members retain named integer or string coordinates. Integers and strings are
distinct addresses, and booleans are rejected. Coordinates describe filenames
and products, not physical frequencies, timestamps or scientific array axes.
A singleton Q image remains labelled Q even when its filename omits ``-Q``.
Sparse source IDs and saved major-cycle products remain sparse; configured
maximum counts do not prove that files were emitted.

Bounded declarations
--------------------

Python output models declare ``ProductFamily[Path]`` or
``ProductFamily[DirectoryBundle]``. ``ParamMeta.family`` accepts a ``FamilySpec``;
its ``MemberRule`` and ``AxisSpec`` children are closed Pydantic models.
The equivalent static YAML vocabulary is:

.. code-block:: yaml

   outputs:
     image:
       dtype: ProductFamily[File]
       required: true
       family:
         root: "."
         coordinates:
           time: int
           frequency: [int, str]
           polarization: str
           component: str
         rules:
           - path: "{prefix}{time}{frequency}{polarization}-image.fits"
             coordinates: {component: real}
             axes:
               time:
                 count_input: intervals_out
                 suffix: "-t{index:04d}"
                 singleton_suffix: ""
               frequency:
                 count_input: nchan
                 suffix: "-{index:04d}"
                 singleton_suffix: ""
                 aggregate: {value: mfs, suffix: "-MFS", only_multiple: true}
               polarization:
                 values_input: pol
                 tokens: [I, Q, U, V, XX, XY, YX, YY, RR, RL, LR, LL]
                 uppercase: true
                 split: csv_or_compact
                 suffix: "-{value}"
                 singleton_suffix: ""
             required: false

Counts are nonnegative integers from validated inputs. Axes may instead take
an explicit ``values`` sequence or a ``values_input`` sequence. ``include``
filters a finite set. CSV/compact tokenization uses the declared finite token
vocabulary and rejects ambiguous spellings. Compact parsing solves each suffix
once and retains at most two interpretations, bounding work even for
overlapping tokens. Defaults belong to the input
model. Expansion is limited by ``max_members`` (default 10,000; maximum
100,000), before allocating the Cartesian product.

Rules form a union. Duplicate coordinate addresses, duplicate canonical paths,
and directory-bundle ownership overlaps are errors. Constant coordinates name
components, product kinds, representations, formats or flux scales. A finite
``when`` table permits conjunctions of input-value membership, for example
``when: {mode: [Clean, Dirty], predict: [false]}``. It cannot execute expressions,
import callbacks, address other steps or change the declared DAG.

``required: true`` on a bounded rule requires evidence for every active
candidate. The default ``false`` retains only observed members. Rule and
family ``min_members`` constraints are checked before harvesting and success
publication. The example describes filename dimensions; a cab author must
separately declare which modes actually emit those products.

Discovered and bundled products
-------------------------------

.. code-block:: yaml

   family:
     root: "{output_directory}/{output_filename}_cubelets"
     coordinates: {source: int, product: str, format: str}
     rules:
       - path: "{output_filename}_{source}_spec.txt"
         captures: {source: int}
         coordinates: {product: spectrum, format: text}
       - path: "{output_filename}_{source}_cube.fits"
         captures: {source: int}
         coordinates: {product: cube, format: fits}
       - path: "{output_filename}_{source}_cube.h5"
         captures: {source: int}
         coordinates: {product: cube, format: hdf5}

Capture templates match the entire relative filename. Integer captures accept
decimal digits; string captures accept a bounded ASCII filename component
(letters, digits, underscore and hyphen, at most 128 characters). Literal text
and formatted inputs are escaped. Captures cannot cross directory components;
literal nested directories are permitted. The first version keeps captures and
bounded axes in separate rules. There is no arbitrary regex or recursive glob
language in a family declaration.

For a bundle, use ``dtype: ProductFamily[DirectoryBundle]`` and an exact rule
such as ``path: "{gain_directory}"``. The bundle root is one owned product.
Its execution inventory freezes every regular file and directory, including
empty directories. Symlinks, special nodes and failed enumeration prevent
success publication. Bundle children do not become independently owned files
or scientific partitions.

The ``root`` is a containment/search boundary, never itself a produced
directory or a target to clear. Members cannot escape it through
``..``, absolute paths or symlinks. Families may share a search parent, but
cannot claim overlapping physical products. Output members cannot overlap
input trees. Discovery namespaces are checked against every physical input
before launch, including future members and whole-family/bundle inputs.
Filename prefix proofs permit disjoint output families beside input MS trees.
Source and harvest-destination containment are rechecked against their frozen
canonical boundaries before accepting or publishing members, so a run-created
ancestor symlink cannot redirect a product into another tree. A killMS output
implicitly placed inside its input MS therefore
needs a different explicit destination.

Finite candidates reserve their canonical exact paths for dependency ordering
and workspace ownership, including candidates that have not been created yet.
Sibling files can run concurrently; identical paths and directory/descendant
overlap remain ordered. Discovery, harvest and scratch retain conservative
parent reservations. Candidate parents still drive directory creation and
container mounts. Nested recipes reserve their leaves' combined accesses when
ordered against sibling steps. Runtime inputs may shrink or reorder the frozen candidate
set, but may not add or redirect a candidate, even to a path reserved by another
leaf. Canonical candidates are frozen at planning time, so retargeting a
symlink cannot transfer a reservation. Local scatter freezes each slice
separately. Finite-family scatter requires its slice inputs and candidate
paths to resolve before dispatch; an unresolved upstream reference cannot
supply an execution-time slice envelope. Atomic MSv2 read scatter may emit finite
``ProductFamily[FITSImage]`` outputs with validation-only FITS selectors. Each
slice reserves and validates its own candidates; gathered outputs remain a
list of observed families. Planning does not synthesize family values, and
coordinate selection through a gathered list is unsupported. Local execution and detached workers
enforce the same per-leaf
boundary before clearing outputs or launching tools. Sandbox preparation retains
workspace destinations derived from anchored Path inputs; declarations that
remain relative use the sandbox cwd.

Execution evidence and reuse
----------------------------

Family resolution runs with caching enabled or disabled. Direct candidates
and discovery matches are observed before the command runs. New or changed
files count as evidence; unchanged workspace matches do not. Fresh sandbox
products count after successful execution. Existing broad harvest patterns
cannot supply coordinates for files outside a declared member rule.

``accept_existing: true`` permits unchanged exact candidates or an exact whole
bundle following successful execution. It is refused for discovery. Accepted
existing products are protected from stale-output clearing. Relative sandbox
reuse of an existing workspace product is refused before launch because it
would require explicit staging; use direct execution or an absolute shared
output location. Discovery roots and shared output parents are never cleared
wholesale.

Nonzero commands retain unresolved families and publish no reusable success.
SoFiA's no-source exit code 8 remains a command failure. Required-member,
containment, inventory and cardinality errors are checked before harvest;
existing rollback and immutable publication ordering remain unchanged.

Wiring and selection
--------------------

Whole-family wiring consumes the typed collection. A unique selection returns
a typed file or bundle:

.. code-block:: python

   selected = result.outputs.image.select(
       time=1, frequency="mfs", polarization="Q", component="real"
   )
   reference = recipe.outputs.clean.image.select(
       time=1, frequency="mfs", polarization="Q", component="real"
   )

``OutputRef.select`` remains an ordinary dependency on its producer. Partial
selectors are permitted only when one member matches; unavailable, ambiguous,
unknown and incorrectly typed coordinates raise clear errors. A reference
cannot be selected twice. Selection supplies no runtime graph nodes or array
slicing. Whole-family argv inputs emit member paths using ordinary cab list
policies; bundle inputs emit their physical roots.

For a non-scattered cab, planning can fix the canonical path of a uniquely
selected finite file candidate when the family inputs are known. This lets
an MS workflow wire selected imaging products into ordinary ``Path`` readers
without a mixed authoritative MS/FITS lifecycle. It does not fabricate a
resolved family or promise the candidate will be emitted: execution still
selects from the producer's observed members and fails if the product is absent.
Discovery rules must be excluded by the selector's constant coordinates or
coordinate types. A selection that could match a discovered member, an
ambiguous selection, unknown family inputs, whole families, bundles and
Python-returned families remain runtime-dependent. Gathered scatter families
retain their existing restrictions.

Cache and worker boundaries
---------------------------

Product contract version 2 includes normalized family declarations separately
from scientific invocation identity. Cache lookup restores the saved table;
it never rescans to replace missing members. Every recorded member and bundle
child must still exist with its recorded kind, including optional products
that were present. Additional files cannot repair deleted evidence. This uses
the existing intermediate-product existence policy, not an implicit promise of
content checksums. Boundary family inputs use typed values and physical path
fingerprints; selected upstream identities additionally contain the original
producer field and sorted typed coordinate address.

Detached workers preserve framework types with a closed codec and selection
bindings in bundle schema version 2. Arbitrary subclass validators remain
unsupported. Coordinate-bearing produced states and bundle inventories use
attempt-record version 4. Scalar and indexed-MS records use their respective
schemas. See :doc:`provenance` and :doc:`../offloading`.

Supported boundaries
--------------------

Remote schemes (including already-normalized ``Path('s3:/...')``) and store
subresources such as ``gains.qc::G`` are rejected. The initial QuartiCal shape
is one local directory bundle; a trusted consumer chooses a gain group through
its storage library. Internal time/frequency/antenna/partition axes do not
become files. ``StoreRef`` and remote storage adapters are deferred.

Legacy static argv compilation rejects family declarations/selections; use
the detached worker path. Families cannot represent strict mutable MS states
or replace ``dataset_accesses``, snapshots or reusable state-store contracts.
Cab migration, image bumps and scientific-tool product completeness remain
separate downstream work. Engine fixture tests cover naming, sparse capture,
evidence, cache deletion, bundles, selection, mounts and worker transport;
real-tool conformance additionally requires supported tool versions, modes,
input dimensions and container builds.

Finite derived dependencies
---------------------------

A tool may read a file whose name it derives from a string prefix, or a saved
version beside an input MS. ``Cab.derived_reads`` declares these dependencies
without converting naming parameters into path inputs or emitting extra argv.
Nonempty declarations on Python scopes (including ``@pystep``) and recipes
are unsupported and refused before execution. Each named ``DerivedRead`` has
``member: file`` or ``member: directory`` and a finite ``FamilySpec``. Discovery captures and attribute/index expressions are
refused. Rules can use finite ``when`` values and ``when_set`` presence checks;
an empty string/list or ``None`` means absent for a presence check.

.. code-block:: yaml

   derived_reads:
     saved_version:
       member: directory
       family:
         root: "{ms}.flagversions"
         coordinates: {}
         rules:
           - path: "flags.{name}"
             required: true

A read whose inputs are known at planning, from literals, ordinary defaults,
recipe inputs or statically predicted ``OutputRef`` values, is claimed at its
canonical path even before a producer creates it. If execution then resolves
it to a different path, the step is refused as changed after planning.

A read that needs an input planning cannot know is a runtime-dependent read.
Such an input is typically a ``prefix`` wired from a step whose returned value
cannot be predicted. When such a wired input leaves the step's inputs
unvalidated, planning fills in only plain defaults that pass their own field's
validation, never a default factory's value, so a condition backed by a
default factory is unknown too. An ordinary run neither claims nor orders a
runtime-dependent read; execution resolves and checks it before that step's
outputs are cleared, so an error in it, such as a path that escapes its root or
overlaps a declared output, is reported only when the step runs, after the
steps before it. If a sibling step writes its file, order the two by wiring
or ``after``. A contained dataset lifecycle refuses it instead, naming the read
and the inputs it needs. A rule whose ``when`` or ``when_set``
condition already fails on a known input needs nothing, so a read whose only
rule is switched off by a default is not runtime-dependent, even when its path
names a wired input.

Required members must exist before cache lookup or execution; optional absence
is part of cache identity. Read-only dependencies use the framework's recursive
mtime/size fingerprint plus kind inventory even when the naming input is wired.
They reject symlinks and unsupported member kinds. Container mounts retain
nested read-only binds. Relative dependencies are staged before sandbox product
capture; unchanged staged prediction inputs are never harvested as products.

An existing regular file that exactly matches an ``accept_existing`` family
output can participate in an existing strict MS mutation lifecycle. Its named,
typed coordinate address is separate from an MS list address. These auxiliary
participants use the same snapshot guard, group fences and success oracle as
the MS; no second transaction or dataset record is invented. Their allowlisted
``regular-file/v1`` identity hashes bytes independently of a snapshot basename,
and refuses hardlinks. Failure and S1--S5 recovery settle every participant
jointly. The same logical step keys its original consumed predecessor; a new
logical step consumes the trusted current head. Untracked file edits refuse
with inspection/invalidation guidance rather than being overwritten by restore.
Directory mutation is outside this strict profile.

Read-only derived dependencies round-trip and execute in worker bundles.
Workflows with strict auxiliary mutation are explicitly refused during worker
preparation in the initial profile; their local recovery evidence cannot be
silently omitted from detached results. Historical attempts omit the empty
auxiliary evidence field and retain their serialized shape.

A derived dependency cannot also be a newly declared product at the same
path or inside a product tree that would replace it. Planning rejects these
contradictions before clearing or preparing outputs; execution rejects them
for a runtime-dependent read, also before clearing or preparing outputs. The
supported exception is an exact finite ``accept_existing`` output member, which
declares the existing file as a mutation participant. Scratch writes must also be disjoint
from readonly dependencies. A writable parent reservation alone remains
compatible with a separately protected readonly child.

Relative readonly directory dependencies and their descendants are excluded
from sandbox harvesting and product inventories. A harvest target that would
carry a readonly dependency inside an ancestor tree is refused rather than
moving that tree over the original input.

FITS members
------------

Canonical ``ProductFamily[FITSImage]`` and ``ProductMember[FITSTable]`` retain
strict FITS declarations while behaving like path members. Every newly emitted,
explicitly reused or cached member passes the same structural validation before
success publication. A table family can set its output field's selector using
``FITSAccess(field="tables", mode="read", hdu=FITSHDU(index=1))``; this is a
validation selection and grants no file mutation authority. Selectors and FITS
profiles participate in product contracts and cache identity. Missing declared
WCS and image/WCS dimension mismatch invalidate strict image products.

Typed FITS outputs in an existing local or detached MS lifecycle are validation-only
products: an invalid member prevents the MS writer's commit and restores its
exact predecessor. Families have no mutation-recovery guarantee. Select members
into direct scalar/list FITS inputs to request file authority; whole-family FITS
inputs remain deferred. Detached workers validate typed FITS output products
before publishing fresh or cached results. The dosho WSClean image,
dirty, residual, model and PSF families use this validation boundary.

A FITS validation selector applies only to an actual canonical FITS-typed
family/member field (including supported optional and homogeneous sequence
shapes). Mappings, mixed non-product unions and unsupported wrappers refuse
construction and output validation; every declared branch is checked. Generic ``Path`` and ``DirectoryBundle`` products cannot accept a
``FITSAccess`` selector. Validation-only products permit READ selection only;
WRITE/CREATE authority remains limited to the strict scalar/list lifecycle.
