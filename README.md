# ocaml-openxla

Experimental OCaml integration with OpenXLA built from source through Dune and
Bazel. This repository pins OpenXLA and builds a small C ABI adapter that compiles
and executes vector addition on the CPU. It is a working build probe, not yet a
full OCaml binding library.

The project began as an experiment in
[ocaml-xla](https://github.com/mt-caret/ocaml-xla), originally developed by
[Laurent Mazare](https://github.com/LaurentMazare/ocaml-xla).

The end-to-end probe passes: Dune builds XLA from source with networking
disabled, OCaml executes the result, and an installed copy runs with both the
repository and preparation workspace hidden. This establishes that the Dune /
Bazel boundary is workable. Incremental native compilation and migration of the
public bindings remain follow-up work.

## Run

Requirements: Linux x86-64, Python 3.12+, curl, Bubblewrap with permission to
create a network namespace, an OCaml compiler, and Dune 3.1+. Preparation
downloads the pinned Bazel executable, compiler toolchain, XLA sources, and
transitive dependencies. It does **not** download a precompiled XLA library.
Allow substantial disk space for preparation, the bundle, Dune's sandbox copy,
and compilation. The vendored dependency tree alone is approximately 16 GB.

From the repository root:

```sh
# Explicit network-enabled preparation; use a dedicated scratch directory.
python3 prepare.py --work-dir /tmp/ocaml-xla-prepare

# Cheap checks, requiring neither downloads nor XLA compilation.
dune build @check-driver smoke.exe

# Expensive: fresh native compilation, with network access disabled.
dune build --no-buffer @native
dune runtest
```

The native build is deliberately conservative: every native-rule execution
extracts the prepared bundle into a fresh workspace with an empty Bazel output
root. A repeated unchanged Dune build should skip this rule completely. Changing
the adapter causes a cold native rebuild; efficient incremental Bazel reuse is
a follow-up, not something this experiment claims to solve.

`build-flags.json` caps Bazel at 100 compilation jobs, independently of Dune's
`-j` option. Changes to pins, flags, or the Bazel BUILD file require another
preparation run. Use a new preparation directory when changing pins. Ordinary
`adapter/probe.cc` edits are overlaid onto the prepared source during the build.
The workspace defaults to copy sandboxing so build, test, and install commands
use the same mode. Changing sandbox modes can invalidate the native rule.

## Boundary and reproducibility

* `pins.json` records the XLA commit and checksums of the XLA source archive and
  Bazel executable. XLA's own lockfile and repository rules govern transitive
  dependencies.
* `prepare.py` runs `bazel vendor` for the adapter's dependency closure and
  packages sources, vendored dependencies, and a configuration manifest into
  `prepared/bundle.tar`. This is a local, trusted build input, not a binary XLA
  distribution or a format for accepting arbitrary third-party archives.
* Dune declares the bundle, Bazel executable, adapter source, pins, flags, and
  driver as dependencies. There are no implicit reads from a user Bazel cache.
* `build.py` uses Bazel batch mode, `--repository_disable_download`, and a fresh output root. It runs
  Bazel inside `bwrap --unshare-net`; this blocks networking for repository
  scripts and compiler subprocesses too. A Bazel flag alone is not that guarantee.
  `--nofetch` is unsuitable for this cold build: it also prevents initialization
  of Bazel's bundled `bazel_tools` repository, which requires no download.
  A private `/tmp` hides the preparation workspace and shared temporary caches;
  `/dev` is explicitly bound so Python generators can use randomness and
  `/dev/null`.
* Bazel uses the standalone spawn strategy inside Dune's filesystem sandbox and
  Bubblewrap's network namespace. This avoids requiring nested Bazel Linux
  sandboxes. Neither Dune nor this probe is intended as a security boundary for
  untrusted code.
* User Bazel rc files are disabled, and preparation/build use a small explicit
  environment. The host kernel and basic `/usr/bin` utilities remain inputs;
  this is not a claim of bit-for-bit reproducibility across machines.

The preparation workspace is retained for retries. The sandbox's native build
workspace is deleted after execution. `prepared/` is ignored by Git; remove it
explicitly when no longer needed. No downloads occur implicitly from Dune.

## Validation

The following checks passed in the original experiment before extraction into
this repository, on Linux x86-64 with Python 3.12.3, OCaml 5.2.0+ox,
and Dune nightly revision `d2f84841ca0690da9b092fb7c2e34dc6b90b6300`:

| Check | Result |
| --- | --- |
| Fresh native compilation, blocked network, 100 jobs | Passed; 13,127 Bazel actions |
| OCaml smoke test through `dune runtest` | `[1; 2; 3] + [4; 5; 6] = [5; 7; 9]` |
| Unchanged `@native` build | Passed; 0.146 seconds, no Bazel invocation |
| Build/test/install using the workspace's copy sandbox setting | Passed without native recompilation |
| Installed execution with repository and preparation workspace hidden, network disabled | Passed |
| Vendor relocation regression tests | Three passed |
| Native artifact | 379,515,392 bytes (about 362 MiB), no RPATH/RUNPATH |

After extraction, the three regression tests and a newly built OCaml smoke
consumer also passed in this standalone repository, using the previously built
XLA library. The native build inputs are identical; a full cold compilation was
not repeated for the repository move.

The shared library's dynamic dependencies resolve to the host's standard Linux
runtime libraries; no Bazel output or vendored library is needed at runtime.
This verifies installation on this host, not compatibility with other Linux
distributions or architectures. The minimum Dune version has not been tested.

To repeat the installation check from the repository root, adjusting the
preparation path if necessary:

```sh
dune build @install
probe_install_dir=$(mktemp -d /tmp/ocaml-xla-installed.XXXXXX)
dune install --prefix "$probe_install_dir"
bwrap --unshare-net --bind / / --dev-bind /dev /dev \
  --tmpfs "$PWD" --tmpfs /tmp/ocaml-xla-prepare --chdir /tmp \
  "$probe_install_dir/bin/openxla-build-probe" \
  "$probe_install_dir/lib/openxla_build_probe/libocaml_xla_probe.so"
```

Hiding the trees in a mount namespace tests runtime independence while keeping
the expensive build output available for further work. The prepared bundle is
16,608,081,920 bytes (about 15.5 GiB).

Before adoption, still exercise adapter edits, stale manifests after flag
changes, and cache deletion/relocation as an explicit invalidation matrix. The
current checks do not establish those incremental-build properties.

The smoke program loads only the named shared library through `dlopen`, then
calls its C ABI. The adapter waits for the result before returning; it does not
expose C++ objects or ownership to OCaml. This intentionally tiny API is a build
probe, not the proposed public binding API.

## Build integration findings

* Target analysis and online dependency vendoring succeeded at the pinned
  OpenXLA revision.
* Moving the prepared workspace exposed absolute symlinks from vendored LLVM
  and other BUILD files into the original XLA checkout. Preparation rewrites
  these to relative links and rejects unknown absolute links.
* The Python toolchain also creates symlinks to `/tmp/rules_python_pycache`.
  Preparation replaces those disposable bytecode caches with local directories.
* Three regression tests cover these relocation cases. The OCaml/C smoke
  consumer builds independently of XLA and loads the source-built library at
  runtime.
* A fresh, network-disabled Dune run reached Bazel, but `--nofetch` rejected its
  bundled tools. The driver now allows local repository initialization while
  disabling downloads, with OS-level network isolation still enforced.
* Offline analysis succeeded and C++ compilation began. An initial compilation
  attempt exposed inaccessible device nodes in the Bubblewrap bind mount; an
  explicit device bind fixes the Python generator's `/dev/null` and randomness
  access. A separate isolation check verified blocked networking, usable device
  nodes, and an inaccessible preparation directory.
* Two full offline native builds succeeded, each with 13,127 actions: one with
  16 jobs and one with 100 jobs. Unchanged builds skipped Bazel in both cases.
* Switching the subsequent test command to a different Dune sandbox mode
  invalidated the native rule. `dune-workspace` now sets copy sandboxing for all
  commands. The default parallelism has also been raised to 100 jobs.

These runs share the machine with other workloads. Their elapsed times are
observations, not a controlled comparison of parallelism settings.

## Next decision

The source-build and installation boundary now works. The next step is to make
native edits practical before expanding the bindings: measure resource needs
under known load and add optional compilation-cache reuse. A separate
source-built native dependency package is also an option for amortizing XLA
compilation across OCaml projects. Port the full OCaml API only after settling
that boundary.

The next implementation should keep the source bundle as the declared input
and investigate a Bazel disk action cache as an optional acceleration. An empty
cache must remain correct; it must not be the only place dependencies live.
Validate adapter edits, flag changes, cache deletion, and sandbox relocation
before relying on it. Treat source preparation and compilation-cache lifecycle
as separate concerns. Job count should eventually be separate from semantic
build flags so tuning parallelism does not require repacking sources.

For packaging, a separate native dependency would amortize this expensive build
across OCaml consumers. Keep the C++ adapter in Bazel's graph with XLA, expose a
small C interface to Dune, and test installed consumers outside both build
trees. Add GPU configurations only after the CPU installation and cache
contracts are established. The current experiment does not migrate the existing
public OCaml API or its CI workflow.

References: [Dune foreign builds](https://dune.readthedocs.io/en/stable/foreign-code.html),
[Bazel vendor mode](https://bazel.build/external/vendor),
[OpenXLA builds](https://openxla.org/xla/build_from_source).

## License

MIT; see [LICENSE](LICENSE). Dependencies downloaded during preparation retain
their respective licenses.
