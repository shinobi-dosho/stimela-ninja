# stimela-ninja -- agent notes

`stimela-ninja` (import `shinobi`, CLI `ninja`) is the spiritual successor to
Stimela classic, using Python to declare workflow DAGs. Read first:

- [`CONTRIBUTING.md`](CONTRIBUTING.md): design philosophy, setup, lockfile and
  pre-commit hook, tests, lint and format, docs build, PR process, commit
  trailers.
- [`docs/design_cab_boundary.rst`](docs/design_cab_boundary.rst): Dosho and
  Shinobi ownership, paired-change verification.
- [`SECURITY.md`](SECURITY.md), before changing loaders, `build_argv()`,
  script generation, path publication or include resolution.
- The concept page under [`docs/concepts/`](docs/concepts/) for what you
  touch; `recipes.rst` and `loaders.rst` for the core rule below.
- [Organisation conventions](https://github.com/shinobi-dosho/.github/blob/main/AGENTS.md).
  This file wins where they disagree.

Sources of truth, in order: maintained docs under `docs/`, public and module
docstrings, then tests and the implementation. If they disagree, don't make
code conform to stale prose: reconcile the docs, or ask the maintainer when
the intended contract is ambiguous.

## Core rule: a recipe is a declared DAG

`build_graph()` must be able to validate and render every possible node and
edge before dispatch. `InputRef`/`OutputRef` wiring carries data
dependencies; `after` is ordering only. `add_loop()` may short-circuit
already-declared, bounded iterations; use it when repetition is graph
structure. Ordinary Python stays at the boundary: a recipe builder decides
which nodes to declare, and a function bound by `@shinobi.step` may do local
work inside one opaque node, which is then not eligible for
compile-and-offload.

Deliberately left out -- do not add:

- string expressions for cross-step references or substitutions;
- alias propagation between recipe and step parameters;
- run-time control flow, expression evaluation or alias resolution in YAML.

Static YAML/JSON cab schemas, `AppConfig`, worker configuration and supported
`_include`/`_use` composition are data. Package-scoped includes resolve only
through caller-supplied filesystem roots; loading never imports a named
package or executes `dynamic_schema`. Never `eval()`/`exec()` a cab's
`command`: cab definitions are untrusted, and real dialects carry inline code
or dotted function references. `ParamMeta.implicit`, `harvest` and `scratch`
may format the step's current validated inputs, but never address other steps
or evaluate code.

## Dosho/Shinobi boundary

Dosho owns schemas, validation, policies, patterns and argv formatting,
including generic schema algorithms and Python signature-to-schema derivation.
Shinobi owns framework types, wiring, scheduling, execution, filesystem
enforcement, dataset lifecycle and caches; its adapters supply trusted dtype
bindings and validate inert framework declarations.

- Dosho validation, lookup, docs and catalogue inspection never import
  Shinobi, not even to obtain runtime models. Base catalogue access needs
  neither Pydantic nor Shinobi.
- Dosho definitions (`CabSpec` data or `@dosho.pystep` functions) become
  runtime objects only through `shinobi.cabs.adapt_definition`, at provider
  and recipe entry points.
- Framework normalization stays in `shinobi.policies` and argv formatting in
  Dosho; backends receive ready-made argv. Backend `run()` blocks and returns
  `BackendRun`.

## Invariants

- File-like schema annotations, not string-value heuristics, decide path
  behaviour. Declaration discovery stays shared across loaders, sandboxing,
  backends, CLI generation and dataset planning.
- Outputs and write targets must be declared. Never discard either side of a
  read-only/write collision: keep nested read-only mounts where possible and
  refuse contradictory access over the same tree.
- `Mutability.IMMUTABLE` protects Python objects, not files. Filesystem access
  comes from `writable`, declared outputs, `write_path` and dataset-access
  declarations.
- The skip cache, mutation snapshots, reusable dataset states, ownership and
  worker attempt records are distinct systems with distinct identities. Read
  `docs/concepts/provenance.rst`, `docs/concepts/states.rst` and
  `docs/offloading.rst` before changing how they interact. Never collapse an
  observed state, cache key, snapshot name, logical state ID or attempt ID
  because two currently hold related hashes.
- Keep no-replace publication, durable liveness evidence and exact-path
  recovery. Don't replace them with age tests, broad globs or PID guesses.

## Conventions

- **GitHub.** Use `gh`. If a sandboxed call reports an invalid token or cannot
  connect, retry it with sandbox network access before diagnosing auth; if it
  still fails, ask before switching interfaces.
- **Upstream state** comes from this working tree, `gh`, or a fresh scratch
  checkout. Never infer it from another existing local checkout unless the
  maintainer says to; it may hold experimental work.
- **Commit signing.** With `commit.gpgsign` on, every commit you create is
  signed. Never use `--no-gpg-sign`, `-c commit.gpgsign=false` or a config
  change to bypass it unless the maintainer authorizes that unsigned commit; a
  planned squash merge doesn't waive this. If signing fails, diagnose the key,
  agent or config and retry; failing that, leave the work uncommitted and
  report it. Check new commits are signed before pushing.
- **Attribution.** Commits end with `Assisted-by: <LLM> <MODEL>`, with no
  address, replacing any default assistant `Co-authored-by:` trailer. PR
  descriptions carry no trailer, badge or "Generated with" line. The trailer
  never substitutes for a message that explains the decision.
- **Review against the tree.** Before saying something is missing, dead or
  unreferenced, search the tracked files, not just the diff.
