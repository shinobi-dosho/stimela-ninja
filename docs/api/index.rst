API reference
=============

This reference is generated from the source docstrings. The most useful names
are re-exported from the top-level :mod:`shinobi` package and documented here;
supporting types live in their home modules below.

Top-level package
-----------------

.. automodule:: shinobi
   :members:
   :imported-members:

Recipe construction
-------------------

``shinobi.RecipeBuilder`` and ``shinobi.recipe_builder`` expose the explicit
validated Python construction boundary described in :doc:`../concepts/recipes`.
Their arguments declare construction settings; the returned graph retains its
own runtime input schema.

Schema helpers
--------------

Supporting types used when defining cabs, not re-exported at the top level.
``Policies`` is re-exported from Dosho; Shinobi's ``ParamMeta``, ``ParamPattern``
and ``ParamSegment`` extend the shared models with typed framework contracts.
The public import paths below remain supported. For framework-independent
schema compilation and argv formatting, use ``dosho.validation``;
``shinobi.policies.build_argv`` normalizes framework product values before
calling the shared formatter.

.. autoclass:: shinobi.derived.DerivedAddress
   :members:

.. autoclass:: shinobi.steps.schema.ParamMeta
   :members:

.. autoclass:: shinobi.steps.schema.ParamPattern
   :members:

.. autoclass:: shinobi.steps.schema.ParamSegment
   :members:

.. autoclass:: shinobi.steps.schema.Policies
   :members:

.. autoclass:: shinobi.steps.schema.ScatterSpec
   :members:

.. autofunction:: shinobi.steps.schema.path_fields

.. autofunction:: shinobi.steps.schema.declared_output_dirs

.. autofunction:: shinobi.steps.schema.declared_output_paths

.. autofunction:: shinobi.steps.schema.readonly_path_fields

.. autofunction:: shinobi.steps.schema.mutated_path_fields

.. autofunction:: shinobi.steps.schema.paths_overlap

Datasets
--------

.. autoclass:: shinobi.dataset_access.DatasetAddress
   :members:

.. autoclass:: shinobi.dataset_state.DatasetStateStore
   :members:

.. py:class:: shinobi.state_codecs.LosslessProfile

   Closed, versioned MSv4 lossless codec and chunk layout selection.

.. py:class:: shinobi.dataset_state.LogicalState

   Strict ``shinobi-logical-state/v1`` manifest: native state ID, native model,
   hash/profile/structural/closure contracts, and exact-logical fidelity.

.. py:class:: shinobi.dataset_state.StateRepresentation

   Strict ``shinobi-state-representation/v1`` physical inventory, logical
   bindings, source observation, software versions and export provenance.

.. py:class:: shinobi.dataset_state.StateResult

   State and representation IDs, ``verified`` flag, fidelity, optional native
   destination and attempt-record path. Provides Pydantic JSON serialization.

.. py:class:: shinobi.dataset_state.StateAttempt

   Versioned durable operation record: ownership, phases, native state,
   physical representation, staging identities and recovery outcome.

.. py:class:: shinobi.dataset_state.StateProvenance

   Closed logical-state, representation, mapping, reconstruction, fidelity and
   decision evidence embedded by state-attempt schema v2.

.. autofunction:: shinobi.dataset_state.read_state_attempt

.. autoclass:: shinobi.dataset_state.StateError

.. currentmodule:: shinobi.datasets

.. py:data:: CasaTab

   A path annotated with the versioned ``casa-table/v1`` declaration.

.. py:data:: MSv2

   A path annotated with the versioned ``msv2-structural/v1`` declaration.

.. py:data:: MSv4

   A path annotated with the versioned ``shinobi-msv4-zarr3-visibility/v1``
   declaration for structural inspection.

.. py:data:: CasaTable

   Object-identical alias for :data:`CasaTab`.

.. py:data:: MeasurementSetV2

   Object-identical alias for :data:`MSv2`.

.. py:data:: MeasurementSetV4

   Object-identical alias for :data:`MSv4`.

.. autofunction:: shinobi.msv4.inspect_msv4

.. autoclass:: shinobi.msv4.MSv4Descriptor
   :members:

.. autoclass:: shinobi.msv4.MSv4InspectionLimits

.. autoclass:: shinobi.msv4.MSv4Status
   :members:

.. autoclass:: shinobi.datasets.DatasetType

.. autoclass:: shinobi.datasets.InspectionLimits

.. autoclass:: shinobi.datasets.DatasetDescriptor
   :members:

.. autoclass:: shinobi.datasets.DatasetKind
   :members:

.. autoclass:: shinobi.datasets.DatasetStatus
   :members:

.. autoclass:: shinobi.dataset_closure.DatasetClosure
   :members:
   :no-index:

.. autoclass:: shinobi.dataset_closure.ClosureRequirement
   :members:

.. autoclass:: shinobi.dataset_closure.ClosureCapabilities

.. autoclass:: shinobi.dataset_closure.ClosureResource

.. autoclass:: shinobi.dataset_closure.ClosureStatus
   :members:

.. autofunction:: shinobi.dataset_closure.resolve_dataset_closure

.. autoclass:: shinobi.dataset_access.DatasetAccess

.. autoclass:: shinobi.dataset_access.DatasetMode
   :members:
   :no-index:

.. autoclass:: shinobi.dataset_access.DatasetFallback
   :members:

.. autoclass:: shinobi.dataset_access.DatasetTable
   :members:

.. autoclass:: shinobi.dataset_access.DatasetColumns

.. autoclass:: shinobi.dataset_access.DatasetSelection

.. autoclass:: shinobi.dataset_access.ResolvedDatasetAccess
   :members:

.. autoclass:: shinobi.dataset_access.RecipeAccessPlan

.. autofunction:: shinobi.dataset_access.resolve_scope_dataset_accesses

.. autofunction:: shinobi.dataset_access.plan_recipe_accesses

.. autoclass:: shinobi.dataset_backends.DatasetBackendCapability
   :members:

.. autoclass:: shinobi.dataset_backends.DatasetBackendMount
   :members:

.. autoclass:: shinobi.dataset_backends.DatasetBackendPlan
   :members:

.. autoclass:: shinobi.dataset_backends.DatasetBackendStatus
   :members:
   :no-index:

.. autoclass:: shinobi.dataset_backends.DatasetNamespaceMode
   :members:
   :no-index:

.. autofunction:: shinobi.dataset_backends.dataset_backend_capability

.. autofunction:: shinobi.dataset_backends.plan_dataset_backend

.. autofunction:: shinobi.datasets.dataset_fields

.. autofunction:: shinobi.datasets.dataset_declarations

.. autofunction:: shinobi.datasets.inspect_dataset

.. autofunction:: shinobi.datasets.inspect_casa_table

.. autofunction:: shinobi.datasets.inspect_measurement_set_v2

.. autoclass:: shinobi.dataset_lifecycle.DatasetLifecycleEvent
   :members:

.. autoclass:: shinobi.dataset_lifecycle.DatasetFileObservation
   :members:

.. autoclass:: shinobi.dataset_lifecycle.DatasetObservation
   :members:

.. autodata:: shinobi.dataset_lifecycle.STRUCTURAL_SIGNATURE_COVERAGE

.. autofunction:: shinobi.dataset_lifecycle.structural_signature

.. autofunction:: shinobi.dataset_lifecycle.leaf_postcondition_issues

.. autoclass:: shinobi.ownership.WorkspaceAccess
   :members:

.. autoclass:: shinobi.ownership.WorkspaceOwner
   :members:

Execution
---------

.. autoclass:: shinobi.results.BackendRun
   :members:

.. autoclass:: shinobi.results.StepResult
   :members:

.. autofunction:: shinobi.steps.dispatch.register_step_backend

.. autofunction:: shinobi.steps.dispatch.get_step_backend

.. automodule:: shinobi.wranglers
   :members:

.. automodule:: shinobi.steps.loops
   :members:


Graphs and resources
--------------------

.. automodule:: shinobi.graph
   :members:

.. automodule:: shinobi.resources
   :members:

Backends
--------

.. automodule:: shinobi.backends
   :members:

Building argv
-------------

.. automodule:: shinobi.policies
   :members:

Loaders
-------

.. automodule:: shinobi.loaders.yaml_cab
   :members:

.. automodule:: shinobi.loaders.worker_schema
   :members:

.. automodule:: shinobi.loaders.stimela_classic
   :members:

.. automodule:: shinobi.loaders
   :members:

Configuration
-------------

.. automodule:: shinobi.config
   :members:

Caching
-------

.. autoclass:: shinobi.cache.ProvenanceKey
   :members:

Exceptions
----------

.. automodule:: shinobi.exceptions
   :members:
   :show-inheritance:

Product declaration helpers
---------------------------

.. currentmodule:: shinobi.products

.. autoclass:: shinobi.products.AggregateSpec
   :members:

.. py:class:: ProductModel

   Internal closed, frozen base for framework product values and declarations.

.. py:data:: T

   Type parameter for File and DirectoryBundle members.

.. py:data:: Coordinate

   Strict integer or string coordinate; bool values are rejected.

FITS contracts
--------------

.. autodata:: shinobi.datasets.FITSImage
.. autodata:: shinobi.datasets.FITSTable
.. autoclass:: shinobi.fits.FITSHDU
   :members:
   :no-index:
.. autoclass:: shinobi.fits_access.FITSAccess
   :members:
.. autoclass:: shinobi.fits.FITSDescriptor
   :members:
   :no-index:
.. autoclass:: shinobi.fits.FITSHDUDescriptor
.. autoclass:: shinobi.fits.FITSColumn
.. autoclass:: shinobi.fits.FITSWCS
.. autoclass:: shinobi.fits.FITSInspectionLimits
.. autoclass:: shinobi.fits.FITSStatus
   :members:
.. autofunction:: shinobi.fits.inspect_fits
.. autofunction:: shinobi.fits.inspect_fits_image
.. autofunction:: shinobi.fits.inspect_fits_table
.. autoclass:: shinobi.fits_lifecycle.FITSLifecycleAttempt
   :members:
.. autoclass:: shinobi.fits_lifecycle.FITSBackendCapability
.. autoclass:: shinobi.fits_lifecycle.FITSObservation
.. autoclass:: shinobi.fits_lifecycle.FITSMutationRecord
.. autoclass:: shinobi.fits_commit.FITSCachePublication
.. autoclass:: shinobi.fits_lifecycle.FITSLeafAttempt
.. autoclass:: shinobi.fits_access.ResolvedFITSAccess
