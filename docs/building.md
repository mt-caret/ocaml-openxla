# Building ocaml-openxla

## OCaml toolchain

The tested switch uses OxCaml 5.4.0+ox and Dune 3.25.0. From the project
root, create a local switch using the checked-in `openxla.opam.locked` and
the same OxCaml repository snapshot as Fox.

```sh
opam switch create . 5.4.0+ox --deps-only --locked \
  --repos ox-b55228f98b66=git+https://github.com/oxcaml/opam-repository.git#b55228f98b66180813286ab3b6719436efb29529,default
eval "$(opam env)"
```

The snapshot matters because the `oxcaml` metapackage uses the version name
`latest`. In a compatible existing switch, run
`opam install --deps-only --locked .`. To update the lock intentionally, run
`dune build openxla.opam` followed by `opam lock ./openxla.opam`.

## Native build

Use Linux x86-64, Git, Python 3.9+, tar, curl, a C compiler and Bubblewrap.
The checkout, Dune build directory and optional Bazel cache must be outside
`/tmp`. Bubblewrap must be allowed to create a network namespace.

```sh
python3 tools/prepare.py
export OPENXLA_BAZEL_CACHE="$HOME/.cache/ocaml-openxla/bazel"  # optional
dune build
dune runtest
dune exec examples/vector_add.exe
```

Preparation is the only step here that needs network access. It initializes
the [OpenXLA submodule](../vendor/openxla) if needed. The submodule pins XLA
and specifies the Bazel version in `.bazelversion`. Preparation reuses an
installed `bazel` if it matches [the pinned checksum](../native/pins.json),
otherwise it downloads the corresponding Linux executable.

Bazel resolves and patches XLA's [dependencies](dependencies.md) in a
separate workspace. Preparation saves its vendor tree and generated module
lockfile in `prepared/bundle.tar` and copies Bazel to `prepared/bazel`.
The submodule remains a direct Dune dependency. Keep the preparation
workspace for retries, or set `--work-dir` to a dedicated path outside the
checkout. The default is `~/.cache/ocaml-openxla/<xla-commit>/cpu`.

Allow space for the workspace, the roughly 16 GB CPU bundle, sandbox
copies, compiler outputs, and any optional cache. The native action uses
fresh Bazel state and disables downloads. Bubblewrap blocks networking and
hides the host's `/tmp` during compilation. Host utilities and the kernel
remain inputs. Only use bundles you trust.

`dune build @check-driver` runs the fast Python tests. `dune build @native`
builds just the shared backend. Unchanged native inputs skip the build.
The optional Bazel disk cache reuses compiled objects across rebuilds.
Bazel uses up to 100 jobs as set in [build-flags.json](../native/build-flags.json),
independently of Dune's `-j`.

After changing the submodule revision, run `git submodule update --init`
and prepare again. Rerun preparation after changing pins, Bazel flags, or
`native/BUILD.bazel`. Use a fresh work directory when changing pins.
C++ adapter edits only require a rebuild.

## CUDA

The default build includes a CPU client and a loader for CUDA PJRT plugins.
For the optional source-built NVIDIA plugin, prepare the CPU dependencies
above, then use a separate CUDA workspace. The plugin is built from the
same OpenXLA revision. It needs about 25 GB for its bundle alone.

```sh
cuda_work="$HOME/.cache/ocaml-openxla/cuda-work"
python3 tools/prepare.py --cuda --work-dir "$cuda_work"
dune build --profile cuda @install
tools/with-cuda "$cuda_work" dune build --profile cuda @runtest-gpu --force
```

The CUDA profile installs the plugin next to `libopenxla.so`. To build just
the plugin, use `dune build --profile cuda @cuda`. The
[CUDA flags](../native/cuda-flags.json) select Clang, CUDA 12.9.1, cuDNN 9.8,
and targets `sm_80,compute_89`. Execution uses one GPU without NCCL collectives.

Use `tools/with-cuda "$cuda_work" COMMAND [ARGS...]` to run with the NVIDIA
libraries, `ptxas` and libdevice from preparation. The host supplies the
NVIDIA driver. You can omit the helper when a compatible toolkit is already
on the runtime search paths.

```ocaml
let client = Openxla.Client.gpu ~device:0 ~memory_fraction:0.1 ()
let () = print_endline (Openxla.Client.device_kind client)
```

Device ordinals follow `CUDA_VISIBLE_DEVICES`. Allocation grows on demand
unless `~preallocate:true` is set. The default memory fraction is 0.75.
GPU initialization errors raise `Openxla.Error`. Use an explicit client
per backend and reuse it across compilations.

To use an existing compatible CUDA PJRT plugin, pass its absolute path with
`~plugin` or set `OPENXLA_GPU_PLUGIN`. In that case only the default CPU build
is needed. Set the plugin path before the first GPU client is created.

## Installation

To install only the OCaml library and its C stubs in an OxCaml switch,
follow the [opam instructions](opam-release.md#try-an-installation).
For a complete installation including the native runtime, use Dune.

```sh
dune build @install
dune install --prefix /path/to/prefix
```

For a GPU installation add `--profile cuda` to both commands.
Use the same OCaml compiler for consumers. The native libraries go in
`lib/stublibs`. The loader searches beside the stub DLL, in the active opam
switch, through `CAML_LD_LIBRARY_PATH`, and relative to the executable.
For a custom layout, set `OPENXLA_LIBRARY=/path/to/libopenxla.so` or call
`Openxla.Backend.load` before the first native operation. The backend and
plugin stay loaded until process exit.

Build the OCaml library and the native adapter from the same revision.
After an ABI change, rebuild both and restart any processes that loaded the
old library. The loader rejects an incompatible adapter before running a
computation. See the [opam release plan](opam-release.md) for packaging.

## Buffer lifetimes

Use `Buffer.with_scope` inside the loop that processes each batch. Pass its
scope to `Buffer.of_bigarray_in` and `Executable.run_in` to register inputs
and all outputs for cleanup. The scope drops its references on normal return
and exceptions. OxCaml's locality checks prevent borrowed handles, including
individual elements of the immutable output array, from escaping the callback.
Scopes are explicit, so independent jobs can nest or overlap.

- Use `Buffer.release b` after the last use to release a large temporary
  early. A second release is harmless. A plain OCaml alias shares the same
  handle, so reading through it after release raises `Openxla.Error`.
- Use `Buffer.retain b` to obtain an independent handle without copying data.
  You can return it from the callback. Use `Buffer.retain_in scope b` to
  register another owner in a particular scope.
- `Buffer.of_bigarray`, `Executable.run` and `Executable.run_iarray` return
  independently owned handles even inside a scope. Release them explicitly
  for predictable cleanup. Finalizers cover owners that are left to the GC.

The last owner or in-flight operation to drop its reference destroys the
PJRT buffer. Device work can delay physical reuse. CUDA may reserve freed
pages in a pool, so process memory in `nvidia-smi` can stay high.
`Client.bytes_in_use` reports live device allocator bytes where supported.
`Buffer.reference_count` includes transient borrows and can change concurrently.
Neither value should be used for synchronization or to infer exclusive ownership.

## Binding design

[The OCaml interface](../lib/openxla.mli) exposes opaque handles. The
`ppx_c_bindings` generator emits C entry points from the OCaml bindings.
The private [C interface](../native/openxla.h) separates the OCaml stubs
from [the XLA C++ adapter](../native/openxla.cc).

Buffers and executables retain their client. Each operation retains its
builder. Use a fresh builder for each computation, and avoid concurrent
access to a builder. Transfers copy data. Execution waits for results and
preserves input buffers. Compilation, transfers and execution release the
OCaml runtime lock. An active transfer or execution holds a native reference
to each borrowed buffer until it finishes. Releasing a handle from another
domain before the borrow begins causes the call to fail safely.

Shapes store immutable dimensions. The `_iarray` operations can borrow
stack-allocated axes. The array APIs still snapshot mutable caller data.
In particular, use `Executable.run_iarray` to avoid copying an input array
while keeping its elements rooted across the blocking call.
