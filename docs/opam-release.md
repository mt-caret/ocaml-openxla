# Releasing openxla on opam

**Publish the OCaml bindings first.** Keep the [source build](building.md)
for the matching native adapter and optional CUDA plugin. Installing
`openxla` would give applications the OCaml API. Running a computation would
also require this project's `libopenxla.so`, located automatically or via
`OPENXLA_LIBRARY`. A generic XLA library lacks the adapter's versioned API.

## What blocks the current package

Two independent checks failed for [a3ab92b](https://github.com/mt-caret/ocaml-openxla/tree/a3ab92b284cbc50ab8c53c66ddeefedbd2dfb8ee)
in December 2026.

1. **Resolving dependencies.** `opam lint openxla.opam` passed, but
   `opam install --deps-only --show-actions ./openxla.opam` on a switch
   using only the default repository reported unknown package
   `ppx_c_bindings`. Our [generator](https://github.com/oxcaml/opam-repository/blob/b55228f98b66180813286ab3b6719436efb29529/packages/ppx_c_bindings/ppx_c_bindings.v0.18~preview.133.03%2B642/opam)
   comes from the OxCaml overlay and pins several Jane Street preview
   packages. The [public oxcaml entry](https://opam.ocaml.org/packages/oxcaml/)
   directs users to that overlay. The development lockfile cannot make
   those packages available in the default repository.
2. **Building from an archive.** `git archive` contains an empty
   `vendor/openxla/` and no `prepared/` inputs. [The native install rule](../native/dune)
   needs the source, Bazel and a dependency bundle. Including submodules
   alone leaves the other inputs missing. [Preparation](../tools/prepare.py)
   reads the Git index and downloads dependencies. The standard
   [Linux opam sandbox](https://opam.ocaml.org/doc/FAQ.html) blocks network
   access during builds. [The test alias](../test/dune) also requires the
   native library, so changing only the install rule leaves tests broken.

## Reproduce the bindings-only prototype

From the repository root in the [locked OxCaml switch](building.md#ocaml-toolchain),
run the [packaging tool](../tools/opam/package.py). It needs no prepared
bundle or submodule checkout. It writes a tarball under `_build`, lints
the package and prints its SHA-256.

```sh
opam exec -- python3 tools/opam/package.py 0.0.0~probe
archive="$PWD/_build/openxla-0.0.0~probe.tar.gz"
```

Test it in a disposable stock OCaml switch using the default opam repository.
Set `stock` to that switch's name.

```sh
opam pin add --switch="$stock" --no-action openxla.0.0.0~probe "file://$archive"
opam install --switch="$stock" --with-test openxla
opam remove --switch="$stock" openxla
opam pin remove --switch="$stock" openxla
```

The developer switch generates `raw_stubs.c` and **textual** `raw.ml` from
the same input using `ppx_c_bindings` and [our rewriter](../lib/ppx/ppx_openxla.ml).
Dune's `raw.pp.ml` contains a compiler-specific binary syntax tree.
The [package layout](../tools/opam/package) builds just these generated sources,
the public library and its small C shim. It sets the release version explicitly
and disables `dune subst`, which failed on a file pin without Git metadata
on Dune 3.17.2.

## Results

Two builds, including one without the submodule or prepared inputs, produced
identical archives. The archive passed `opam lint` and
`opam install --with-test openxla` from a local file pin. Two fresh
Linux x86-64 switches used only the default repository, with stock OCaml
5.2.1 and Dune 3.17.2, and stock OCaml 5.5.0 and Dune 3.25.0. The standard
opam sandbox ran shape and missing-backend tests without XLA, Bazel or
the PPX packages.

In both switches a separate consumer checked shapes without a backend,
then computed a sum in native and bytecode modes with the matching ABI 3
adapter built from source. All 15 CPU test groups, bytecode smoke and
loader checks passed against the installed package. The external 5.5.0
`ocaml-system` compiler needed `ocamlrun -I "$(opam var lib)/stublibs"`
to locate the bytecode stubs. Uninstalling removed the bindings and stubs.
The prototype was local only.

## Other options

- **Keep an overlay** for OxCaml users who want live PPX generation.
  For the default repository, first publish a compatible generator and
  its dependency chain, or replace the generator. Either path still needs
  a native packaging decision.
- **Package the runtime separately** once a distribution provides the
  adapter. A `conf-` package can check its ABI and declare system packages
  using [depexts](https://opam.ocaml.org/doc/Manual.html). Applications
  that require a runtime at install time could depend on both packages.
- **Build everything inside opam** using a self-contained source release
  and checksummed [extra sources](https://opam.ocaml.org/doc/Manual.html)
  fetched before the build. Replace Git lookups with release metadata,
  check redistribution terms, respect the job budget and verify sandbox
  compatibility. The CPU bundle alone takes about 16 GB unpacked.
  Disk space, compilation time and nested Bubblewrap are practical risks.

## Before the first release

1. Choose a version and tag the matching native sources. Link the adapter
   build instructions and ABI from the package description. Keep the initial
   Linux x86-64 restriction until other targets have been tested.
2. Automate the checks below. Regenerate the archive from the tag and
   compare hashes. Verify installation from the final download URL.
3. Publish a static versioned archive and open a pull request against
   opam-repository. Include the URL and SHA-256 in
   `packages/openxla/openxla.<version>/opam`, omit development pins,
   lint the submission and check [repository CI](https://github.com/ocurrent/opam-repo-ci).

| Environment | Check |
| --- | --- |
| Default repository, stock OCaml 5.2 and latest stable | Solve, install the archive with tests, compile a downstream consumer in native and bytecode modes, then uninstall. No overlay, Git checkout or native runtime. |
| Locked OxCaml 5.4.0+ox | Regenerate sources, run CPU integration tests and check a Fox consumer. |
| NVIDIA host | Run GPU integration tests separately with the matching PJRT plugin. |

See the [repository guidelines](https://github.com/ocaml/opam-repository/blob/master/CONTRIBUTING.md)
and [packaging guide](https://opam.ocaml.org/doc/Packaging.html).
