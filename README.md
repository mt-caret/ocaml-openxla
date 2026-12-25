# ocaml-openxla

Build [OpenXLA](https://openxla.org/) computations in OCaml, compile them
for a CPU or an NVIDIA GPU, and run them on Bigarray data. Dune builds XLA
from the source pinned in [vendor/openxla](vendor/openxla).

The [API](lib/openxla.mli) covers arithmetic, comparisons, masking, batched
matrix products, slicing, index selection, reshaping, broadcasting,
transposition, reductions, softmax, and conversions.
It supports predicates, signed and unsigned 8- and 16-bit integers, signed
32- and 64-bit integers, float16, bfloat16, float32, and float64.

## Build

This early release targets Linux x86-64, static shapes, and one device per
computation. Use a Git clone and the [locked OxCaml 5.4.0+ox setup](docs/building.md#ocaml-toolchain).
The native build needs Git, Python 3.9+, tar, curl, a C compiler, Bubblewrap with
network namespace support, and substantial disk space.

```sh
python3 tools/prepare.py   # One-time setup with network access
dune build                # Compiles offline
dune runtest
dune exec examples/vector_add.exe
# [5; 7; 9]
```

See the [build guide](docs/building.md) for installation, caching, and
[optional CUDA support](docs/building.md#cuda). If you already have the
matching native runtime, [install just the bindings with opam](docs/opam-release.md#try-an-installation).

## Use

Add `openxla` to your Dune library dependencies. Compile once and reuse the
executable with new input buffers.

```ocaml
open Openxla

let client = Client.cpu ()  (* or Client.gpu () with the CUDA plugin *)
let builder = Builder.create "add"
let shape = Shape.create Element_type.F32 [|3|]
let x = Op.parameter builder ~index:0 shape
let y = Op.parameter builder ~index:1 shape
let executable = Executable.compile client (Computation.build (Op.add x y))
```

Use `Buffer.of_bigarray`, `Executable.run`, and `Buffer.to_bigarray` to supply
inputs and read results. See the [complete example](examples/vector_add.ml).
Native resources are managed by the GC.

## License

MIT. This project grew out of a source-build experiment in
[ocaml-xla](https://github.com/mt-caret/ocaml-xla), originally developed by
[Laurent Mazare](https://github.com/LaurentMazare/ocaml-xla).
Dependencies retain their respective licenses.
