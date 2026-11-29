# Building and developing ocaml-openxla

## Source preparation

`python3 tools/prepare.py --work-dir /tmp/ocaml-openxla-deps` downloads the
pinned Bazel executable, XLA source, compiler toolchain, and transitive
dependencies. It creates `prepared/bundle.tar` and `prepared/bazel`; these are
ignored by Git. It does not download a precompiled XLA library.

Preparation needs network access. The compilation action starts with fresh
Bazel state and blocks networking for Bazel and its subprocesses using
Bubblewrap. Dune never downloads dependencies implicitly. Keep the preparation
directory for retries; use a fresh directory when changing source pins.

`native/pins.json` contains the source revision and checksums.
`native/build-flags.json` controls Bazel, including its 100-job limit; Dune's
`-j` option does not control that limit. Changes to these files or
`native/BUILD.bazel` require running preparation again. Edits to the native
adapter are overlaid onto the prepared sources during compilation.

The checkout and Dune build directory must be outside `/tmp`, which is hidden
from the native build.
Allow disk space for the approximately 16 GB bundle, its sandbox copy, extracted
sources and compiler outputs. The project currently targets Linux x86-64.
Bubblewrap must be allowed to create a network namespace; some containers and
CI runners prohibit this.

## Commands

```sh
dune build @check-driver       # Fast preparation-driver regression tests.
dune build @native             # Only the native shared library.
dune build                     # Library, examples, and tests.
dune runtest                   # Numerical, lifetime, error, and loader tests.
dune exec examples/vector_add.exe
```

Unchanged builds skip the native action. Without a compiler cache, changes to
native inputs trigger a full XLA rebuild. To retain Bazel action results:

```sh
export OPENXLA_BAZEL_CACHE="$HOME/.cache/ocaml-openxla/bazel"
dune build
```

The optional cache must be outside `/tmp`. It contains compilation results,
not required source dependencies; deleting it only affects build speed.
The workspace uses copy sandboxing consistently. Switching sandbox modes can
invalidate the native action.

## Installation and backend loading

```sh
dune build @install
dune install --prefix /path/to/prefix
```

This installs the OCaml `openxla` package and `libopenxla.so` in `lib/stublibs`.
Use the same OCaml compiler when building consumers. The native library is
found beside the OCaml stub DLL, through `CAML_LD_LIBRARY_PATH`, in the active
opam switch, or relative to an executable in the installation's `bin/`.
Inside this repository, `dune exec examples/vector_add.exe` finds the build
output automatically.

For another installation layout, set
`OPENXLA_LIBRARY=/path/to/prefix/lib/stublibs/libopenxla.so`, or call
`Openxla.Backend.load` with that path before creating a client or builder.
The backend remains loaded for the lifetime of the process. Only the installed
library is needed at runtime, not the source, preparation workspace, or Bazel.

The package is not yet published in opam. Local installation still requires
the explicit preparation step above; an ordinary opam build does not download
the XLA dependencies.

## Layout and build boundary

* `lib/`: public OCaml API and GC-managed C stubs.
* `native/`: private versioned C interface, XLA C++ adapter, and Bazel inputs.
* `tools/`: dependency preparation and offline build drivers.
* `test/`: OCaml integration tests and Python driver tests.
* `examples/`: runnable OCaml programs.

The adapter is compiled in Bazel's XLA graph; OCaml stubs use only its C
interface. Buffers and executables retain their client, and operations retain
their builder. Host transfers copy data. Execution waits for results and
disables input donation. Compilation and transfers release the OCaml runtime
lock. Builders must not be modified concurrently.

The preparation driver rewrites vendored absolute links and replaces disposable
Python bytecode-cache links so the bundle can move into a Dune sandbox.
The offline driver uses `--repository_disable_download` rather than `--nofetch`,
which would prevent even local initialization of Bazel's bundled tools. A private
`/tmp` hides preparation caches, while an explicit `/dev` bind supplies device
nodes required by code generators.

The bundle is a trusted, locally generated input. Host utilities and the kernel
remain build inputs; this is not a promise of bit-for-bit reproducibility across
machines. Portability beyond the tested Linux CPU configuration remains work
for future releases.
