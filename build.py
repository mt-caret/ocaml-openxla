#!/usr/bin/env python3
"""Build from prepared inputs in a fresh workspace with networking disabled."""
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

from common import (ROOT, TARGET, bazel_command, digest, environment,
                    read_json, require_platform, run)


def main():
    require_platform()
    prepared = ROOT / "prepared"
    if not (prepared / "bundle.tar").is_file():
        raise SystemExit("Run prepare.py --work-dir <dedicated-directory> first.")
    if digest(prepared / "bazel") != read_json("pins.json")["bazel_sha256"]:
        raise SystemExit("Prepared Bazel checksum mismatch; run prepare.py again.")
    if not shutil.which("bwrap"):
        raise SystemExit("Install bubblewrap for the network-isolated build probe.")
    with tempfile.TemporaryDirectory(prefix="xla-work-", dir=ROOT) as temporary:
        work = Path(temporary)
        # This is a locally produced bundle, not an untrusted source download.
        # Vendor mode includes symlinks that data-filter extraction disallows.
        with tarfile.open(prepared / "bundle.tar") as tar:
            tar.extractall(work, filter="fully_trusted")
        manifest = json.loads((work / "manifest.json").read_text())
        expected = {"pins": read_json("pins.json"),
                    "flags": read_json("build-flags.json"),
                    "build_file_sha256": digest(ROOT / "adapter" / "BUILD.bazel")}
        if manifest != expected:
            raise SystemExit("Prepared configuration is stale; run prepare.py again.")
        source = work / "xla"
        shutil.copytree(ROOT / "adapter", source / "ocaml_probe", dirs_exist_ok=True)
        command = [*bazel_command(prepared / "bazel", work, "build"),
                   "--repository_disable_download", TARGET]
        # Batch mode prevents reuse of a Bazel server outside the network
        # namespace. Standalone spawn strategy avoids nested Linux sandboxes;
        # Dune stages files and this namespace blocks network for all subprocesses.
        run(["bwrap", "--die-with-parent", "--unshare-net", "--bind", "/", "/",
             "--dev-bind", "/dev", "/dev", "--tmpfs", "/tmp",
             *command], cwd=source, env=environment(work))
        output = source / "bazel-bin/ocaml_probe/libocaml_xla_probe.so"
        shutil.copy2(output, ROOT / "libocaml_xla_probe.so")
        (ROOT / "build-report.json").write_text(json.dumps({
            **manifest, "network": "disabled by bubblewrap", "fresh_bazel_state": True,
            "library_sha256": digest(ROOT / "libocaml_xla_probe.so"),
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
