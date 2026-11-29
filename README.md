# ocaml-openxla

OCaml bindings to [OpenXLA](https://openxla.org/), with XLA built from source
through Dune and Bazel.

Build computations with parameters and constants, compile them for the CPU,
and run them on Bigarray data. The API includes arithmetic, matrix
multiplication, reshaping, broadcasting, transposition, and sum reductions.
It supports `float32`, `float64`, `int32`, and `int64` tensors.

This is an early library: Linux x86-64, one CPU device per computation, and
static shapes. GPU support and compatibility with the original `ocaml-xla` API
are not implemented.

## Build

Requires OCaml 4.14+, Dune 3.1+, Python 3.12+, a C compiler, curl, and Bubblewrap
with permission to create a network namespace. The first build is substantial;
allow plenty of disk space (the prepared dependencies alone occupy about 16 GB).

```sh
# Download pinned sources and build tools once.
python3 tools/prepare.py --work-dir /tmp/ocaml-openxla-deps

# Compile XLA and the OCaml library; compilation needs no network access.
dune build
dune runtest

dune exec examples/vector_add.exe
# [5; 7; 9]
```

Bazel currently uses up to 100 jobs. See [build instructions](docs/building.md)
for configuration, installation, and optional compilation caching.

## Use

Add `openxla` to your Dune library dependencies:

```lisp
(executable
 (name main)
 (libraries openxla))
```

A computation is compiled once and can be run with different input buffers:

```ocaml
open Openxla

let client = Client.cpu ()
let builder = Builder.create "add"
let shape = Shape.create Element_type.F32 [|3|]
let x = Op.parameter builder ~index:0 shape
let y = Op.parameter builder ~index:1 shape
let executable = Executable.compile client (Computation.build (Op.add x y))
```

Use `Buffer.of_bigarray`, `Executable.run`, and `Buffer.to_bigarray` to supply
inputs and read results. See the [complete example](examples/vector_add.ml)
and [API reference](lib/openxla.mli). Native resources are managed by the GC;
input buffers and compiled executables can be reused.

## License

MIT. This project grew out of a source-build experiment in
[ocaml-xla](https://github.com/mt-caret/ocaml-xla), originally developed by
[Laurent Mazare](https://github.com/LaurentMazare/ocaml-xla).
Downloaded dependencies retain their respective licenses.
