# Security Policy

## Supported versions

stimela-ninja is early-beta software. Security fixes are applied to the latest
`0.x` release only; there are no long-term-support branches yet.

| Version | Supported |
| ------- | --------- |
| latest `0.x` | :white_check_mark: |
| older       | :x: |

## Reporting a vulnerability

**Please do not report security issues in public GitHub issues.**

Report vulnerabilities privately by email to **sphemakh@gmail.com** (or via
GitHub's [private vulnerability reporting][ghsa] on this repository, if
enabled). Include enough detail to reproduce — affected version, backend,
inputs, and the impact you observed.

We aim to acknowledge reports within a reasonable time, work with you on a fix,
and credit you in the release notes if you'd like.

[ghsa]: https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability

## Security posture

Cab definitions — especially YAML cabs in the scabha dialect, which shinobi loads from
arbitrary files — are effectively untrusted content that can contain
executable code as data. Real cult-cargo cabs exist where `command:` is
inline Python/shell source (e.g. `bdsf.catalog`) or a dotted reference to a
function to import and call (e.g. `msutils.copycol`'s `flavour: python`);
these are non-`"binary"` flavours.

### Recipes execute trusted Python

**A Shinobi recipe is a Python file. `stimela-ninja run file.py:target` imports and
executes it with your privileges**, before any cab is dispatched or any sandbox
exists. Recipe builders use Python to select steps and declare their wiring.

Run recipes from trusted sources and review them as you would other Python
scripts. The cab and configuration loading guarantees below apply to data
definitions. Recipe code has the same authority as the user running it.

### Run input schemas must not resolve imports

Pydantic's ``ImportString`` imports the module named by an input value
during validation, before the imported value is used or checked for
callability. Workflow input schemas reject this facility at definition
time, including imports nested in models, containers, and type aliases.
The complete scope tree is checked before dispatch and ownership planning,
including paths that reuse validated inputs. CLI option generation also
applies the schema check.
Plain dotted strings remain data. Bind implementations in recipe source
and expose declared choices when a run selects among known algorithms.

This is a restriction on a supported schema facility, not isolation of
Python validators or recipe code. Custom validators, types, and default
factories are trusted source and must not resolve input-selected imports
to bypass this restriction. An author can still write arbitrary Python;
the framework does not sandbox it.

### Never eval()/exec() a cab's `command`

shinobi never treats a non-`"binary"` cab's `command` as code to run: every
backend shells out via `subprocess.run(argv_list, ...)` with a **list**
(never `shell=True`, never `eval()`/`exec()`), and
`shinobi.policies.build_argv()` explicitly rejects any cab whose `flavour`
isn't `"binary"` with `UnsupportedFlavourError`, *before* argv is ever built
— so a non-executable `command` can never reach subprocess as `argv[0]` in
the first place, let alone be interpreted as code. Dispatch makes the same
refusal earlier, through `shinobi.policies.require_executable_flavour()`,
before it clears stale outputs, creates a sandbox or touches the backend.
`require_executable_steps()` applies it to every step of a recipe that runs
its cab directly, before the first step starts and during
`stimela-ninja run --dryrun`, so a recipe hitting an unsupported-flavour cab is
reported clearly rather than silently mishandled.

If proper support for a code-carrying flavour is ever added: don't
`eval()`/`exec()` the embedded string in-process. The safe shape is to write
it to a temp file and invoke a real subprocess on it (`python /tmp/x.py
--args`, still a list argv, no shell) — same sandboxing boundary as every
other cab, no in-process code execution.

### `dynamic_schema` and package-scoped includes are not resolved

`dynamic_schema: dotted.path` (real cult-cargo's `wsclean.yml` uses this) is
a related, separate risk — resolving it means *importing* an arbitrary
module and *calling* a function it names, at cab-load time. Not implemented;
`shinobi.loaders.yaml_cab` warns when it sees the key rather than silently
producing a possibly-incomplete schema (a cab relying solely on
`dynamic_schema` with no static `inputs:`/`outputs:` loads empty).

The same boundary extends to "never import a cab package": resolving the
package-scoped `_include` form would normally mean importing the named
package (`importlib`) to find its data directory, but that risks executing
arbitrary code from *any* `__init__.py` on the path. Instead, callers pass
an explicit `package_roots={"cultcargo": Path(...)}` mapping into the
loader, and a dotted name is resolved against the longest registered prefix
as a plain filesystem lookup — never through Python's import machinery.

This applies to **both** loader dialects — `shinobi.loaders.yaml_cab`
(cab schemas) and `shinobi.loaders.worker_schema` (scabha-dialect config
schemas) — which share one `resolve_package_root` helper precisely so
neither can drift away from the rule. A package-scoped `_include` naming a
package with no registered root is a load error, never an import.

#### What a registered root does and does not promise

A `package_roots` entry is a **containment** boundary, not just a lookup
table: an `_include` chain that enters through a root may only read files
*within* that root. `resolve_package_root` constrains the dotted part of the
name, and `_modelgen.contain_include` constrains the file part at the join,
so neither `_include: (cultcargo)../../../etc/anything.yaml` nor
cult-cargo's `{"(cultcargo)": ["../../../etc/anything.yaml"]}` dict form can
read outside the directory you pointed at. Paths are resolved on both sides
before comparison, so a symlink planted inside the package is caught too.

The boundary is **transitive**. A file legitimately included from a root
cannot re-escape with a plain relative `_include: ../../../etc/anything.yaml`
of its own, even though that resolves against its own directory rather than
the root. A nested *package-scoped* include is the one thing that changes the
boundary, replacing it with the new package's root — that hop goes back
through the `package_roots` mapping, which only the caller controls.

What this does **not** cover: a plain relative `_include` below no package
root at all. `../common/base.yaml` from a schema file you passed by path is
ordinary, widely-used layout, and only `package_roots` ever made a
containment promise — so relative includes there are unconstrained, exactly
as the file's own directory placement already implies. Treat the schema
files you point shinobi at as you would the recipe that loads them.

### Backends never shell out through a shell

Backends invoke commands with **list-form** `subprocess.run` — never
`shell=True`, never string interpolation into a shell.

### Snapshots copy in-process, not through `cp`

The mutation-chain snapshots (`shinobi.snapshots`) copy and restore
measurement-set trees through `shinobi.clonefs`, which uses `fcntl.ioctl`,
`os.copy_file_range` and plain reads/writes **in this process**. It never
shells out at all — not to `cp`, not to `tar`.

That is the stronger version of the exec-form discipline above, and it is
deliberate: these operations take *workspace paths* as arguments, which are
user-supplied data, and a path is exactly the kind of string that acquires a
shell meaning it did not have when written. Copying in-process removes the
question rather than answering it, and as a bonus removes a dependency on
which GNU `cp` version is installed. Should a cold tier ever add `tar`/`zstd`
(Tier 2, deferred), it must use exec-form argv, as everything else here does.

### Offload scripts are charset-validated before interpolation

Compiled offload scripts (`shinobi.offload.slurm` and the `slurm` step
backend share one script-writing module, `shinobi.backends.slurm_script`, so
the hardening below can't drift between the two) embed **exec-form argv
only** (via `shlex.join`, never a shell template), and `cab.name`/job-name/
sbatch-option keys are charset-validated before being interpolated into a
`#SBATCH` line — a newline in a cab name pulled from untrusted cult-cargo
YAML would otherwise be able to smuggle in an extra `#SBATCH` directive. The
non-`"binary"` flavour guard is inherited via `build_argv()`, so an offloaded
recipe gets the same guarantee as a locally-run one.

### Cancel never signals on a handle's word

A `--remote` launch handle is a file on storage other people may be able to
write, so `stimela-ninja cancel` treats its process id as a claim to check, never as
something to signal. The fields that reach the remote command are validated
first: the host is a plain `[user@]hostname`, the pid a decimal integer from 2
(`kill -- -1` would signal everything the user runs), and the exit file a bare
file name.

The remote command then requires that the process belongs to the connecting
user, that its argv is `bash -c` with text starting with this launch's id, that
it leads its own process group and session, and that it already handles SIGTERM.
It makes these checks from inside `/proc/<pid>` and sends the request to a pipe
that process holds, through the same directory, which stops working when the
process exits. The run's own listener then signals its own process group. No
process id is signalled, so one reused after the checks is not hit either.

An exit status is believed only if it names this launch and the launch's
process has exited. The exit file is in the workspace, so this guards against a
wrong or stale file, not against someone who can write there.

A reference matching several launches is refused. `--latest` settles only a
name that several launches share: an ambiguous id prefix, or a name that also
spells the start of another launch's id, is refused even then.

The launch id is not a secret. Someone who can write the workspace and read
`/proc` on the host can plant a handle for another genuine launch of yours, and
a name or `--latest` may then resolve to that launch. They cannot make
cancel signal a process that is not one of your launches. Give the full launch
id when the workspace is shared with people you do not trust.

If you find a way around any of these guarantees, it's a security issue — please
report it as above.

## Static compiler ownership

From v0.2.0b1 Dosho owns static cab parsing, parameter model generation and
argv formatting. Its validation extra never imports Shinobi. Caller-supplied
trusted dtype bindings preserve strict framework annotations; known framework
dtypes without bindings are refused. Framework declaration fragments are inert
JSON until the Shinobi adapter validates its authoritative models. Neutral
schema descriptions retain declared type names and do not pretend to validate
framework contracts. Recipe entry points and provider lookup adapt these
definitions with real framework bindings before execution.

Dosho's Python tools are trusted annotated functions marked with an inert
`@dosho.pystep` decorator. Inspection imports trusted Python modules and
resolves their annotations; it does not call the tool body. Generic signature
schema derivation lives in Dosho, while Shinobi supplies runtime wrapping and
execution checks. This is distinct from executing schema-generation code
embedded in an untrusted cab document.

Composition never imports packages or evaluates commands or schema hooks.
Package-root containment, cycle detection, unsupported-flavour refusal and
explicit output/write declarations remain enforced. Detached Shinobi workers
stage and digest both packages and validate frozen cab semantics. That source
digest does not replace scientific cache, dataset or attempt identities.
